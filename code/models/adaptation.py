"""Anchor-protected relocation and HyperFree-verified evidence for E1."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata
from sklearn.preprocessing import normalize

from models.experts import AlignedFeTrIL
from utils.cscil_features import FrozenSceneFeatures, candidate_indices
from utils.rng import RngGuard


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TeacherCache:
    def __init__(self, root):
        self.root = Path(root)
        self.cache = {}

    def clear(self):
        self.cache.clear()

    def get(self, scene, indices, shape):
        if scene not in self.cache:
            path = self.root / f"HyperFree_{scene}.npz"
            metadata = json.loads(
                path.with_suffix(".json").read_text(encoding="utf-8-sig")
            )
            if metadata["status"] != "complete" or metadata["feature_sha256"] != sha256(
                path
            ):
                raise ValueError(f"HyperFree cache checksum mismatch: {path}")
            with np.load(path, allow_pickle=False) as data:
                flat, features, cached_shape = (
                    data[k] for k in ("flat_indices", "features", "scene_shape")
                )
            if (
                flat.ndim != 1
                or not np.all(np.diff(flat) > 0)
                or len(flat) != len(features)
                or not np.isfinite(features).all()
            ):
                raise ValueError(f"Invalid HyperFree cache: {path}")
            self.cache[scene] = flat, features, cached_shape
        flat, features, cached_shape = self.cache[scene]
        np.testing.assert_array_equal(cached_shape, shape)
        rows = np.searchsorted(flat, indices)
        if np.any(rows >= len(flat)) or not np.array_equal(flat[rows], indices):
            raise ValueError("HyperFree and LSGA pixel positions differ.")
        return features[rows].astype(np.float64)


def squared_distances(features, means):
    return np.maximum(
        (features * features).sum(1)[:, None]
        + (means * means).sum(1)[None, :]
        - 2 * features @ means.T,
        0,
    )


def relocate(
    features,
    source_means,
    movable,
    variance,
    radii,
    prior,
    reject_fraction,
    iterations,
    min_mass,
):
    """Fit a shared-variance mixture with current-scene anchors held fixed."""
    x = np.asarray(features, np.float64)
    source = np.asarray(source_means, np.float64)
    means = source.copy()
    weights = np.full(len(source), 1 / len(source))
    for _ in range(iterations):
        distances = squared_distances(x, means)
        log_r = np.log(weights)[None, :] - distances / (2 * variance)
        responsibilities = np.exp(log_r - logsumexp(log_r, axis=1, keepdims=True))
        protected = (
            squared_distances(x, means[~movable]) <= np.square(radii)[None, :]
        ).any(1)
        responsibilities[np.ix_(protected, movable)] = 0.0
        total = responsibilities.sum(1)
        valid = total > 0
        responsibilities[valid] /= total[valid, None]
        sample_weights = np.ones(len(x), dtype=np.float64)
        sample_weights[~valid] = 0.0

        logs = (
            np.log(np.maximum(weights, 1e-300))[None, :]
            - x.shape[1] / 2 * np.log(2 * np.pi * variance)
            - distances / (2 * variance)
        )
        density = logsumexp(logs, axis=1)
        density_rank = (rankdata(density, method="average") - 1) / max(1, len(x) - 1)
        confidence = np.exp(logs - density[:, None]).max(1)
        reject = np.argsort(confidence * np.exp(density_rank), kind="stable")[
            : int(len(x) * reject_fraction)
        ]
        sample_weights[reject] = 0.0

        effective = sample_weights[:, None] * responsibilities
        counts = effective.sum(0)
        sums = effective.T @ x
        denominator = counts[movable] + prior
        means[movable] = (sums[movable] + prior * source[movable]) / denominator[
            :, None
        ]
        weights = (counts + 1) / (sample_weights.sum() + len(source))

    fallback = movable & (counts < min_mass)
    means[fallback] = source[fallback]
    return means, weights, counts, fallback


def teacher_predictions(features, means):
    predictions, ratios = [], []
    for start in range(0, len(features), 2048):
        batch = features[start : start + 2048]
        distances = squared_distances(batch, means)
        ranks = np.argsort(distances, axis=1, kind="stable")
        nearest = np.take_along_axis(distances, ranks[:, :2], axis=1)
        ratio = np.sqrt(
            np.divide(
                nearest[:, 0],
                nearest[:, 1],
                out=np.ones(len(batch)),
                where=nearest[:, 1] > 0,
            )
        )
        predictions.append(ranks[:, 0])
        ratios.append(ratio)
    return np.concatenate(predictions), np.concatenate(ratios)


class AdaptationExpert(AlignedFeTrIL):
    def __init__(self, args, feature_cache):
        super().__init__(args)
        config = args["cscil"]
        self.anchor = config["anchor"]
        self.protection_percentile = config["auto"]["protect"]
        self.reject_fraction = config["auto"]["evidence"]
        self.selection_cap = config["selector"]["k"]
        self.selection_ratio = config["selector"]["ratio"]
        self.feature_cache = FrozenSceneFeatures()
        self.teacher = TeacherCache(feature_cache)
        self.teacher_means = {}
        self.anchor_radii = {}
        self.arrival_moments = {}
        self.current_arrivals = {}
        self.selected_positions = np.empty(0, dtype=np.int64)
        self.relocation = None
        self.gate_training = None

    def native_features(self, features, scene):
        stats = self.align_statistics[scene]
        return np.asarray(features, np.float64) * (stats["sigma"] + 1e-6) + stats["mu"]

    def _update_current_task_stats(self, train_loader):
        super()._update_current_task_stats(train_loader)
        manager = self.data_manager
        scene = manager.stage_scene(self._cur_task)
        shape = manager._shapes[scene]
        self.current_arrivals = {}
        self.selected_positions = np.empty(0, dtype=np.int64)
        for c in range(self._known_classes, self._total_classes):
            if c in self.arrival_moments or manager.intro_scene(c) != scene:
                raise ValueError(
                    "First-arrival statistics require the introducing scene."
                )
            features = self._current_features_by_class[c]
            distances = np.linalg.norm(
                features.astype(np.float64) - self._class_means[c], axis=1
            )
            self.anchor_radii[c] = float(
                np.percentile(distances, self.protection_percentile)
            )
            coords = manager._coordinates[scene, "train"][manager._class_order[c]][:50]
            flat = (coords[:, 0] * shape[1] + coords[:, 1]).astype(np.int64)
            aligned = features[:50].copy()
            raw = self.native_features(aligned, scene)
            if not 0 < len(aligned) == len(flat):
                raise ValueError("The class features and labeled positions differ.")
            self.teacher_means[c] = self.teacher.get(scene, flat, shape).mean(0)
            self.current_arrivals[c] = (aligned, raw)
            self.arrival_moments[c] = tuple(
                (v.mean(0), v.astype(float).var(0)) for v in (aligned, raw)
            )
        self.teacher.clear()

    def _build_incremental_train_set(self):
        manager, task = self.data_manager, self._cur_task
        scene = manager.stage_scene(task)
        cross = [
            c for c in range(self._known_classes) if manager.intro_scene(c) != scene
        ]
        if not cross:
            return super()._build_incremental_train_set()

        old_means = self._class_means
        fixed = [
            c for c in range(self._total_classes) if manager.intro_scene(c) == scene
        ]
        components = cross + fixed
        source_means = np.stack([old_means[c] for c in components])
        movable = np.array([c in cross for c in components])
        variance = float(
            np.mean(
                [
                    np.var(
                        self._current_features_by_class[c].astype(np.float64),
                        axis=0,
                        ddof=0,
                    ).mean()
                    for c in range(self._known_classes, self._total_classes)
                ]
            )
        )
        if not np.isfinite(variance) or variance <= 0:
            raise ValueError("The current classes must have positive shared variance.")
        flat = candidate_indices(manager, task, "labeled_locations")
        with RngGuard(), self.scene_context(scene):
            features = self.feature_cache.get(
                self, manager, task, "labeled_locations", flat
            )
        radii = np.array([self.anchor_radii[c] for c in fixed])
        means, weights, counts, fallback = relocate(
            features,
            source_means,
            movable,
            variance,
            radii,
            self.anchor["prior"],
            self.reject_fraction,
            self.anchor["iterations"],
            self.anchor["min_mass"],
        )
        replacements = {
            c: means[i].astype(old_means[c].dtype)
            for i, c in enumerate(components)
            if movable[i]
        }
        self.relocation = {
            "components": components,
            "means": np.stack([replacements.get(c, old_means[c]) for c in components]),
            "weights": weights,
            "variance": variance,
            "fallback_classes": [
                c for c, use_source in zip(components, fallback) if use_source
            ],
            "effective_counts": counts,
        }
        self._class_means = {**old_means, **replacements}
        try:
            train, labels = super()._build_incremental_train_set()
        finally:
            self._class_means = old_means

        teacher_features = self.teacher.get(scene, flat, manager._shapes[scene])
        teacher_means = np.stack(
            [self.teacher_means[c] for c in range(self._total_classes)]
        )
        prediction, ratio = teacher_predictions(teacher_features, teacher_means)
        self.teacher.clear()
        with RngGuard():
            self._train_linear_classifier(train, labels)
        inputs = self.classifier_input(features)
        base = self._linear_clf.predict(inputs)
        scores = self._linear_clf.decision_function(inputs)
        if scores.ndim == 1:
            scores = np.stack([-scores, scores], axis=1)
        ordered_scores = np.sort(scores, axis=1)
        margin = ordered_scores[:, -1] - ordered_scores[:, -2]
        selected = {}
        for c in cross:
            candidates = np.flatnonzero(
                (base == c) & (prediction == c) & (ratio < self.selection_ratio)
            )
            if len(candidates) >= 5:
                order = np.lexsort((flat[candidates], -margin[candidates]))
                selected[c] = candidates[order[: self.selection_cap]]
        self.selected_positions = np.array(
            sorted({int(i) for ids in selected.values() for i in flat[ids]}),
            dtype=np.int64,
        )

        chunks, targets = [], []
        for c in range(self._total_classes):
            chunk = train[labels == c]
            if c in selected:
                chosen = features[selected[c]]
                chunk = np.concatenate(
                    [chosen, chunk[: max(0, len(chunk) - len(chosen))]]
                )
            chunks.append(chunk)
            targets.append(np.full(len(chunk), c, dtype=np.int64))
        train, labels = np.concatenate(chunks), np.concatenate(targets)
        self.gate_training = train, labels
        return train, labels

    def classifier_input(self, features):
        return normalize(features) if self.normalize_feats else features

    def after_task(self):
        self.current_arrivals = {}
        self.gate_training = None
        self.relocation = None
        self.feature_cache = FrozenSceneFeatures()
        super().after_task()

    def compact_memory_bytes(self):
        total = super().compact_memory_bytes()
        total += 8 * len(self.anchor_radii)
        total += sum(v.nbytes for v in self.teacher_means.values())
        total += sum(
            mu.nbytes + var.nbytes
            for pair in self.arrival_moments.values()
            for mu, var in pair
        )
        return total
