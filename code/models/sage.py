"""SAGE training and source-aware asymmetric routing."""
from contextlib import contextmanager
import random

import numpy as np
import torch
from scipy.special import expit, logit, logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from models.adaptation import AdaptationExpert, squared_distances
from models.experts import DSAL
from utils.cs_sequence_manager import dataset_scene
from utils.cscil_features import candidate_indices
from utils.rng import RngGuard, seed_all


def capture_rng():
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )


@contextmanager
def expert_stream(expert):
    with RngGuard():
        python_state, numpy_state, torch_state, cuda_state = expert.rng_state
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        try:
            yield
        finally:
            expert.rng_state = capture_rng()


def expert_features(scores1, scores2, inside):
    probabilities1, probabilities2 = softmax(scores1, axis=1), softmax(scores2, axis=1)
    ranked1, ranked2 = np.sort(probabilities1, axis=1), np.sort(probabilities2, axis=1)
    prediction1, prediction2 = scores1.argmax(1), scores2.argmax(1)
    return np.column_stack(
        (
            ranked1[:, -1],
            ranked1[:, -1] - ranked1[:, -2],
            ranked2[:, -1],
            ranked2[:, -1] - ranked2[:, -2],
            prediction1 == prediction2,
            inside[prediction1],
            inside[prediction2],
        )
    ).astype(float)


def neighbor_average(probabilities, flat, width, radius):
    """Average over query locations within the fixed square neighborhood."""
    lookup = {int(location): index for index, location in enumerate(flat)}
    out = np.empty(len(probabilities))
    for index, location in enumerate(flat):
        row, col = divmod(int(location), width)
        neighbors = [
            lookup[neighbor]
            for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)
            if 0 <= col + dx < width
            and row + dy >= 0
            and (neighbor := (row + dy) * width + col + dx) in lookup
        ]
        out[index] = np.mean(probabilities[neighbors])
    return out


class SourceRouter:
    def __init__(self, spec):
        self.radius = spec["neighbors"]
        self.negative_weight = spec["negative_weight"]
        self.prior_offset = spec["prior_offset"]
        self.model = None
        self.scaler = None

    def fit(self, positive, synthetic, selected):
        features = np.concatenate([positive, synthetic, selected])
        labels = np.r_[
            np.ones(len(positive)), np.zeros(len(synthetic) + len(selected))
        ].astype(int)
        self.scaler = StandardScaler().fit(features)
        standardized = self.scaler.transform(features)
        self.model = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=0,
        )
        self.model.fit(standardized, labels)
        weight = np.where(labels == 0, self.negative_weight, 1.0)
        self.model.fit(standardized, labels, sample_weight=weight)

    def predict(self, features, densities, flat, width):
        probabilities = self.model.predict_proba(self.scaler.transform(features))[:, 1]
        density_probability = expit(densities[:, 0] - densities[:, 1])
        probabilities = 0.75 * probabilities + 0.25 * density_probability
        probabilities = neighbor_average(probabilities, flat, width, self.radius)
        return expit(
            logit(np.clip(probabilities, 1e-12, 1 - 1e-12)) - self.prior_offset
        )


class SAGE:
    """Two frozen-backbone experts and the paper's fixed E+D source router."""

    def __init__(self, e1_args, e2_args, gate_spec, feature_cache):
        self.args = e1_args
        self._device = e1_args["device"][0]
        self.router = SourceRouter(gate_spec)
        self.export = []
        with RngGuard():
            seed_all(int(e1_args["seed"]))
            self.e1 = AdaptationExpert(e1_args, feature_cache)
            self.e1.rng_state = capture_rng()
            seed_all(int(e2_args["seed"]))
            self.e2 = DSAL(e2_args)
            self.e2.rng_state = capture_rng()

    def scores1(self, aligned):
        scores = self.e1._linear_clf.decision_function(
            self.e1.classifier_input(aligned)
        )
        return np.stack([-scores, scores], axis=1) if scores.ndim == 1 else scores

    def scores2(self, raw):
        with torch.no_grad():
            return np.concatenate(
                [
                    self.e2._analytic_scores(
                        torch.as_tensor(raw[i : i + 1024], device=self._device)
                    )
                    .cpu()
                    .numpy()
                    for i in range(0, len(raw), 1024)
                ]
            )

    def density_features(self, aligned):
        relocation = self.e1.relocation
        aligned = np.asarray(aligned, dtype=np.float64)
        means = np.asarray(relocation["means"], dtype=np.float64)
        d = np.sqrt(squared_distances(aligned, means))
        variance = relocation["variance"]
        logs = (
            np.log(np.maximum(relocation["weights"], 1e-300))[None, :]
            - aligned.shape[1] / 2 * np.log(2 * np.pi * variance)
            - d * d / (2 * variance)
        )
        component_inside = self.inside[relocation["components"]]
        return np.column_stack(
            (
                logsumexp(logs[:, component_inside], axis=1),
                logsumexp(logs[:, ~component_inside], axis=1),
            )
        )

    def router_features(self, aligned, raw):
        density = self.density_features(aligned)
        expert = expert_features(self.scores1(aligned), self.scores2(raw), self.inside)
        return np.concatenate([expert, density], axis=1)

    def _historical_sample(self, class_position, count, aligned=None):
        rng = np.random.RandomState(830000 + 1009 * self._cur_task + class_position)
        features, raw = [
            rng.normal(size=(count, len(mean))) * np.sqrt(np.maximum(variance, 0))
            + mean
            for mean, variance in self.e1.arrival_moments[class_position]
        ]
        return (features if aligned is None else aligned), raw

    def incremental_train(self, manager):
        self.data_manager = manager
        for expert in (self.e1, self.e2):
            with expert_stream(expert):
                expert.incremental_train(manager)
        self._cur_task = self.e1._cur_task
        self._total_classes = self.e1._total_classes
        self.train_loader = self.e1.train_loader
        self.loaded_backbone_md5 = self.e1.loaded_backbone_md5
        self.assert_backbone()
        scene = manager.stage_scene(self._cur_task)
        self.inside = np.array(
            [manager.intro_scene(c) == scene for c in range(self._total_classes)]
        )
        if self._cur_task == 0:
            return

        positive = []
        for c in np.flatnonzero(self.inside):
            coordinates = self.e1.current_arrivals.get(c)
            if coordinates is None:
                coordinates = self._historical_sample(int(c), 50)
            positive.append(self.router_features(*coordinates))

        if len(self.e1.selected_positions):
            selected = self.e1.selected_positions
            flat = candidate_indices(manager, self._cur_task, "labeled_locations")
            with RngGuard(), self.e1.scene_context(scene):
                pool = self.e1.feature_cache.get(
                    self.e1, manager, self._cur_task, "labeled_locations", flat
                )
            # Preserve the original candidate-pool scoring batch boundaries.
            features = self.router_features(pool, self.e1.native_features(pool, scene))
            indices = np.searchsorted(flat, selected)
            np.testing.assert_array_equal(flat[indices], selected)
            negative = [features[indices]]
        else:
            train, labels = self.e1.gate_training
            negative = [
                self.router_features(
                    *self._historical_sample(
                        int(c), int(np.sum(labels == c)), train[labels == c]
                    )
                )
                for c in np.unique(labels)
                if not self.inside[c]
            ]

        synthetic = []
        relocation = self.e1.relocation
        for index, c in enumerate(relocation["components"]):
            if self.inside[c]:
                continue
            mean = relocation["means"][index]
            variance = self.e1.arrival_moments[c][0][1]
            rng = np.random.RandomState(940000 + 1009 * self._cur_task + int(c))
            aligned = (
                rng.normal(size=(200, len(mean))) * np.sqrt(np.maximum(variance, 0))
                + mean
            )
            synthetic.append(
                self.router_features(aligned, self.e1.native_features(aligned, scene))
            )

        self.router.fit(
            np.concatenate(positive),
            np.concatenate(synthetic),
            np.concatenate(negative),
        )

    def _predict_with_linear_classifier(self, loader):
        scene = dataset_scene(loader.dataset)
        shape = self.data_manager._shapes[scene]
        coords = loader.dataset.images.coordinates
        flat = np.asarray(coords[:, 0] * shape[1] + coords[:, 1], dtype=np.int64)

        if scene != self.data_manager.stage_scene(self._cur_task):
            aligned, truth = self.e1._extract_features(loader)
            prediction = self.scores1(aligned).argmax(1)
            probabilities = np.zeros(len(prediction))
        elif self._cur_task == 0:
            raw, truth = self.e2._extract_features(loader)
            prediction = self.scores2(raw.cpu().numpy()).argmax(1)
            probabilities = np.ones(len(prediction))
        else:
            aligned, truth = self.e1._extract_features(loader)
            raw, _ = self.e2._extract_features(loader)
            scores1, scores2 = self.scores1(aligned), self.scores2(raw.cpu().numpy())
            density = self.density_features(aligned)
            evidence = np.concatenate(
                [expert_features(scores1, scores2, self.inside), density], axis=1
            )
            probabilities = self.router.predict(evidence, density, flat, shape[1])
            prediction = np.where(
                probabilities >= 0.5,
                np.where(self.inside[None, :], scores2, -np.inf).argmax(1),
                np.where(~self.inside[None, :], scores1, -np.inf).argmax(1),
            )
        self.export.append(
            {
                "task": self._cur_task,
                "scene": scene,
                "flat": flat,
                "g": probabilities,
                "decision": probabilities >= 0.5,
            }
        )
        return prediction.reshape(-1, 1), truth

    def assert_backbone(self):
        fingerprint = self.e1.assert_backbone()
        if fingerprint != self.e2.assert_backbone():
            raise ValueError("The experts loaded different backbones.")
        return fingerprint

    def after_task(self):
        for expert in (self.e1, self.e2):
            with expert_stream(expert):
                expert.after_task()

    def compact_memory_bytes(self):
        total = self.e1.compact_memory_bytes() + self.e2.compact_memory_bytes()
        if self.router.model is not None:
            total += sum(
                v.nbytes
                for v in (
                    self.router.model.coef_,
                    self.router.model.intercept_,
                    self.router.model.classes_,
                    self.router.scaler.mean_,
                    self.router.scaler.var_,
                    self.router.scaler.scale_,
                )
            )
        return total

    def close_align(self):
        self.e1.close_align()
