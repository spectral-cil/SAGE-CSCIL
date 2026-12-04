"""FeTrIL-style E1, DS-AL E2, and their shared frozen LSGA backbone."""
from abc import abstractmethod, ABCMeta
from contextlib import contextmanager
from time import perf_counter
from typing import Optional, Union, Callable
import hashlib
import logging
import weakref

import numpy as np
import torch
from sklearn.preprocessing import normalize as sk_normalize
from sklearn.svm import LinearSVC
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from utils.backbone import backbone_md5
from utils.cs_sequence_manager import dataset_scene, read_array
from utils.inc_net import IncrementalNet, CosineIncrementalNet
from utils.rng import RngGuard

EPSILON = 1e-6
activation_t = Union[Callable[[torch.Tensor], torch.Tensor], nn.Module]


class BaseLearner(object):
    def __init__(self, args):
        self._cur_task = -1
        self._known_classes = 0
        self._total_classes = 0
        self._network = None
        self._device = args["device"][0]
        self._multiple_gpus = args["device"]


class FeTrIL_HSI(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self.args = args

        # ===== backbone =====
        if self.args["cosine"]:
            self._network = CosineIncrementalNet(args, False)
        else:
            self._network = IncrementalNet(args, False)

        # FeTrIL classifier settings.
        self.normalize_feats = args.get("normalize_feats", True)
        self.svm_c = args.get("svm_c", 1.0)
        self.svm_tol = args.get("svm_tol", 1e-4)
        self.strict_exemplar_free = args.get("strict_exemplar_free", True)

        # Class statistics and task-local features.
        self._feature_extractor_frozen = False
        self._class_stats = {}
        self._class_means = {}
        self._current_features_by_class = {}
        self._linear_clf = None

    @staticmethod
    def _compact_payload_bytes(value, seen=None):
        """Count unique compact-statistic payload bytes, excluding containers."""
        if seen is None:
            seen = set()
        if isinstance(value, np.ndarray):
            object_id = id(value)
            if object_id in seen:
                return 0
            seen.add(object_id)
            return int(value.nbytes)
        if isinstance(value, np.generic):
            return int(value.dtype.itemsize)
        if isinstance(value, (int, float, bool)):
            return 8
        if isinstance(value, dict):
            return sum(
                self_item
                for self_item in (
                    FeTrIL_HSI._compact_payload_bytes(item, seen)
                    for item in value.values()
                )
            )
        if isinstance(value, (list, tuple)):
            return sum(FeTrIL_HSI._compact_payload_bytes(item, seen) for item in value)
        return 0

    def compact_memory_bytes(self):
        """Persistent class-statistics payload used beyond the current task."""
        seen = set()
        stats_bytes = self._compact_payload_bytes(self._class_stats, seen)
        means_bytes = self._compact_payload_bytes(self._class_means, seen)
        return int(stats_bytes + means_bytes)

    def after_task(self):
        self._known_classes = self._total_classes
        self._network.cpu()

    def incremental_train(self, data_manager):
        """Fit the classifier on the current task with the shared backbone."""
        self.data_manager = data_manager
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(
            self._cur_task
        )

        if self.args["cosine"]:
            self._network.update_fc(self._total_classes, self._cur_task)
        else:
            self._network.update_fc(self._total_classes)

        logging.info(
            "Learning on {}-{}".format(self._known_classes, self._total_classes)
        )

        # Labeled examples from the arriving classes.
        train_dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source="train",
        )
        self._log_strict_protocol_audit(
            "after_train_loader_build",
            getattr(train_dataset, "labels", None),
        )
        self.train_loader = DataLoader(
            train_dataset, batch_size=self.args["batch_size"], shuffle=True
        )

        # Current-scene evaluation set for all seen classes.
        test_dataset = data_manager.get_dataset(
            np.arange(0, self._total_classes), source="test"
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=self.args["batch_size"], shuffle=False
        )

        # Strict protocol: do not build a cumulative training loader.
        if len(self._multiple_gpus) > 1:
            self._network = nn.DataParallel(self._network, self._multiple_gpus)

        self._train(self.train_loader, self.test_loader)

        if len(self._multiple_gpus) > 1:
            self._network = self._network.module

    def _train(self, train_loader, test_loader):
        self._network.to(self._device)
        if self._cur_task == 0:
            self._init_train(train_loader, test_loader)
        else:
            self._freeze_backbone()
        self._update_current_task_stats(train_loader)
        if self._cur_task == 0:
            features, labels = self._build_task0_train_set()
        else:
            features, labels = self._build_incremental_train_set()
        self._train_linear_classifier(features, labels)
        self._clear_current_features()
        self._freeze_backbone()

    def _unpack_batch(self, batch):
        """
        Accept either batch layout:
        - (inputs, targets)
        - (_, inputs, targets)
        """
        if len(batch) == 2:
            inputs, targets = batch
        elif len(batch) == 3:
            _, inputs, targets = batch
        else:
            raise ValueError(f"Unexpected batch format with len={len(batch)}")
        return inputs, targets

    def _log_strict_protocol_audit(self, stage, labels=None):
        if labels is not None and self._cur_task > 0:
            if torch.as_tensor(labels).lt(self._known_classes).any():
                raise ValueError(
                    "An old-class label reached the current training loader."
                )

    def _freeze_backbone(self):
        for p in self._network.parameters():
            p.requires_grad = False

        if self._feature_extractor_frozen:
            return

        self._feature_extractor_frozen = True
        logging.info("[FeTrIL] Backbone frozen.")

    def _extract_features(self, loader):
        """Extract features with the frozen backbone."""
        self._network.eval()
        feats_all, labels_all = [], []

        with torch.no_grad():
            for batch in loader:
                inputs, labels = self._unpack_batch(batch)
                inputs = inputs.to(self._device)

                out = self._network(inputs)
                feats = out["features"]

                feats_all.append(feats.cpu().numpy())
                labels_all.append(labels.numpy())

        feats_all = np.concatenate(feats_all, axis=0)
        labels_all = np.concatenate(labels_all, axis=0)
        return feats_all, labels_all

    def _update_current_task_stats(self, train_loader):
        """
        Extract features only from the current task and persist compact stats.
        No raw old samples or full old-class feature banks are accessed here.
        """
        feats, labels = self._extract_features(train_loader)

        if self.strict_exemplar_free and self._cur_task > 0:
            old_mask = labels < self._known_classes
            if np.any(old_mask):
                leaked = sorted(np.unique(labels[old_mask]).astype(int).tolist())
                raise RuntimeError(
                    "[FeTrIL] strict_exemplar_free violation: current train_loader "
                    f"contains old classes {leaked}."
                )

        self._log_strict_protocol_audit("before_stats_update", labels)
        self._current_features_by_class = {}

        for c in sorted(np.unique(labels).astype(int).tolist()):
            idx = np.where(labels == c)[0]
            class_feats = feats[idx]
            mean = np.mean(class_feats, axis=0)

            self._current_features_by_class[c] = class_feats
            self._class_means[c] = mean
            self._class_stats[c] = {
                "mean": mean,
                "count": int(len(class_feats)),
            }

        logging.info(
            "[FeTrIL] current task stats updated: task={}, classes={}, feat_dim={}".format(
                self._cur_task,
                sorted(self._current_features_by_class.keys()),
                feats.shape[1],
            )
        )
        self._log_strict_protocol_audit("after_stats_update", labels)

    def _clear_current_features(self):
        self._current_features_by_class = {}
        self._log_strict_protocol_audit("after_clear_current_features")

    def _build_task0_train_set(self):
        """Build the first classifier's training set from labeled features."""
        X_list, y_list = [], []

        for c in range(self._total_classes):
            class_feats = self._current_features_by_class[c]
            X_list.append(class_feats)
            y_list.append(np.full(len(class_feats), c))

        X_train = np.concatenate(X_list, axis=0)
        y_train = np.concatenate(y_list, axis=0)

        return X_train, y_train

    def _find_ref_new_class(self, old_class_id, new_class_ids):
        """Find the closest arriving class to use as a translation reference."""
        old_mean = self._class_means[old_class_id]
        best_new = None
        best_dist = 1e30

        for nc in new_class_ids:
            dist = np.linalg.norm(old_mean - self._class_means[nc])
            if dist < best_dist:
                best_dist = dist
                best_new = nc

        return best_new

    def _translate_old_features(self, old_class_id, ref_new_class_id):
        """Translate features from the reference class to the old class mean."""
        X_ref = self._current_features_by_class[ref_new_class_id]
        mu_ref = self._class_means[ref_new_class_id]
        mu_old = self._class_means[old_class_id]

        X_old_pseudo = X_ref - np.expand_dims(mu_ref, 0) + np.expand_dims(mu_old, 0)
        return X_old_pseudo

    def _build_incremental_train_set(self):
        """Combine translated old-class features with labeled new-class features."""
        X_list, y_list = [], []

        new_class_ids = list(range(self._known_classes, self._total_classes))
        old_class_ids = list(range(self._known_classes))

        # Translated features for old classes.
        for oc in old_class_ids:
            ref_nc = self._find_ref_new_class(oc, new_class_ids)
            X_old_pseudo = self._translate_old_features(oc, ref_nc)

            X_list.append(X_old_pseudo)
            y_list.append(np.full(len(X_old_pseudo), oc))

            logging.info(
                "[FeTrIL] old class {} uses ref new class {}, pseudo shape={}".format(
                    oc, ref_nc, X_old_pseudo.shape
                )
            )

        # Labeled features for arriving classes.
        for nc in new_class_ids:
            X_new_real = self._current_features_by_class[nc]
            X_list.append(X_new_real)
            y_list.append(np.full(len(X_new_real), nc))

        X_train = np.concatenate(X_list, axis=0)
        y_train = np.concatenate(y_list, axis=0)

        logging.info(
            "[FeTrIL] incremental train set: X={}, y={}, total_classes={}".format(
                X_train.shape, y_train.shape, self._total_classes
            )
        )

        return X_train, y_train

    def _train_linear_classifier(self, X_train, y_train):
        """Fit the FeTrIL-style linear SVM."""
        if self.normalize_feats:
            X_train = sk_normalize(X_train, norm="l2")

        clf = LinearSVC(
            penalty="l2",
            dual=False,
            tol=float(self.svm_tol),
            C=float(self.svm_c),
            multi_class="ovr",
            fit_intercept=True,
            class_weight=None,
            verbose=0,
            max_iter=5000,
        )
        clf.fit(X_train, y_train)

        self._linear_clf = clf
        logging.info(
            "[FeTrIL] linear classifier trained: classes={}, feat_dim={}".format(
                len(np.unique(y_train)), X_train.shape[1]
            )
        )


class BaselineDSAL(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self.args = args

        if self.args["cosine"]:
            self._network = CosineIncrementalNet(args, False)
        else:
            self._network = IncrementalNet(args, False)

        # DS-AL hyperparameters. gamma / gamma_comp are the author's own
        # defaults (dimensionless ridge regularization, no HSI-scale
        # dependency); buffer_size=1024 is the user-confirmed HSI-scale
        # choice shared with baseline_acil.py; compensation_ratio (C) is
        # the author's own default weight of the compensation stream.
        self.buffer_size = int(args.get("buffer_size", 1024))
        self.gamma = float(args.get("gamma", 0.1))
        self.gamma_comp = float(args.get("gamma_comp", 0.1))
        self.compensation_ratio = float(args.get("compensation_ratio", 1.0))

        self._feature_extractor_frozen = False
        self.buffer = None
        self.main_stream = None
        self.comp_stream = None

    @staticmethod
    def _unpack_batch(batch):
        if len(batch) == 2:
            inputs, targets = batch
        elif len(batch) == 3:
            _, inputs, targets = batch
        else:
            raise ValueError(f"Unexpected batch format with len={len(batch)}")
        return inputs, targets

    def _freeze_backbone(self):
        for p in self._network.parameters():
            p.requires_grad = False
        if self._feature_extractor_frozen:
            return
        self._feature_extractor_frozen = True
        logging.info("[BaselineDSAL] Backbone frozen.")

    def _build_analytic_head(self):
        feature_dim = self._network.feature_dim
        # Buffer itself applies no activation for DS-AL: each stream
        # applies its own nonlinearity (relu / tanh) to the shared
        # random-expanded features, matching the original DSAL class.
        self.buffer = RandomBuffer(
            feature_dim,
            self.buffer_size,
            bias=False,
            device=self._device,
            dtype=torch.double,
            activation=torch.nn.Identity(),
        )
        self.main_stream = RecursiveLinear(
            self.buffer_size,
            gamma=self.gamma,
            bias=False,
            device=self._device,
            dtype=torch.double,
        )
        self.comp_stream = RecursiveLinear(
            self.buffer_size,
            gamma=self.gamma_comp,
            bias=False,
            device=self._device,
            dtype=torch.double,
        )

    def _extract_features(self, loader):
        self._network.eval()
        feats_all, labels_all = [], []
        with torch.no_grad():
            for batch in loader:
                inputs, targets = self._unpack_batch(batch)
                inputs = inputs.to(self._device)
                feats = self._network.extract_vector(inputs)
                feats_all.append(feats)
                labels_all.append(targets)
        return torch.cat(feats_all, dim=0), torch.cat(labels_all, dim=0)

    def _fit_analytic(self, loader, increase_size):
        """increase_size = number of NEW classes introduced this task; used
        by Previous Label Cleansing (PLC) to zero out the compensation
        stream's residual target on already-known classes."""
        X, y = self._extract_features(loader)
        y = y.to(self._device)
        X_expanded = self.buffer(X)

        num_classes = max(self.main_stream.out_features, self._total_classes)
        Y_main = F.one_hot(y, num_classes=num_classes).to(self.main_stream.weight)

        X_main = torch.relu(X_expanded)
        self.main_stream.fit(X_main, Y_main)
        self.main_stream.update()

        # Previous Label Cleansing: only the newly-introduced classes'
        # residual columns are kept; old-class residuals are zeroed so the
        # compensation stream never re-opens already-settled decisions.
        Y_comp = Y_main - self.main_stream(X_main)
        Y_comp[:, :-increase_size] = 0

        X_comp = torch.tanh(X_expanded)
        self.comp_stream.fit(X_comp, Y_comp)

    def _analytic_scores(self, feats):
        X = self.buffer(feats)
        X_main = torch.relu(X)
        X_comp = torch.tanh(X)
        return self.main_stream(X_main) + self.compensation_ratio * self.comp_stream(
            X_comp
        )

    def incremental_train(self, data_manager):
        self.data_manager = data_manager
        self._cur_task += 1
        new_class_count = data_manager.get_task_size(self._cur_task)
        self._total_classes = self._known_classes + new_class_count
        self._cur_task_new_classes = new_class_count

        if self.args["cosine"]:
            self._network.update_fc(self._total_classes, self._cur_task)
        else:
            self._network.update_fc(self._total_classes)

        logging.info(
            "Learning on {}-{}".format(self._known_classes, self._total_classes)
        )

        train_dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source="train",
        )
        self.train_loader = DataLoader(
            train_dataset, batch_size=self.args["batch_size"], shuffle=True
        )

        test_dataset = data_manager.get_dataset(
            np.arange(0, self._total_classes), source="test"
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=self.args["batch_size"], shuffle=False
        )

        if len(self._multiple_gpus) > 1:
            self._network = nn.DataParallel(self._network, self._multiple_gpus)

        self._train(self.train_loader, self.test_loader)

        if len(self._multiple_gpus) > 1:
            self._network = self._network.module

    def _train(self, train_loader, test_loader):
        self._network.to(self._device)
        if self._cur_task == 0:
            self._init_train(train_loader, test_loader)
            self._build_analytic_head()
        self._freeze_backbone()
        self._fit_analytic(train_loader, increase_size=self._cur_task_new_classes)

    def after_task(self):
        self._known_classes = self._total_classes
        self._network.cpu()

    @staticmethod
    def _compact_payload_bytes(value, seen=None):
        """Mirrors models/fetril_hsi.py's helper of the same name (extended
        with a torch.Tensor branch), so all baselines are audited under the
        same accounting rules."""
        if seen is None:
            seen = set()
        if isinstance(value, torch.Tensor):
            object_id = id(value)
            if object_id in seen:
                return 0
            seen.add(object_id)
            return int(value.element_size() * value.nelement())
        if isinstance(value, np.ndarray):
            object_id = id(value)
            if object_id in seen:
                return 0
            seen.add(object_id)
            return int(value.nbytes)
        if isinstance(value, np.generic):
            return int(value.dtype.itemsize)
        if isinstance(value, (int, float, bool)):
            return 8
        if isinstance(value, dict):
            return sum(
                BaselineDSAL._compact_payload_bytes(item, seen)
                for item in value.values()
            )
        if isinstance(value, (list, tuple)):
            return sum(
                BaselineDSAL._compact_payload_bytes(item, seen) for item in value
            )
        return 0

    def compact_memory_bytes(self):
        """Persistent analytic state kept beyond the current task: BOTH
        streams' R matrices and classifier weight matrices (DS-AL keeps
        two full analytic heads, so this is ~2x baseline_acil.py's
        footprint for the same buffer_size). The RandomBuffer's random
        projection weights are NOT counted, same rationale as ACIL."""
        if self.main_stream is None:
            return 0
        seen = set()
        total = 0
        for stream in (self.main_stream, self.comp_stream):
            total += self._compact_payload_bytes(stream.R, seen)
            total += self._compact_payload_bytes(stream.weight, seen)
        return int(total)


class RandomBuffer(torch.nn.Linear):
    """Fixed (never trained) random feature-expansion layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device: Optional[Union[torch.device, str, int]] = None,
        dtype=torch.double,
        activation: Optional[activation_t] = torch.relu_,
    ) -> None:
        super(torch.nn.Linear, self).__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.in_features = in_features
        self.out_features = out_features
        self.activation: activation_t = (
            torch.nn.Identity() if activation is None else activation
        )

        W = torch.empty((out_features, in_features), **factory_kwargs)
        b = torch.empty(out_features, **factory_kwargs) if bias else None

        # Buffers (not parameters): this layer is never trained.
        self.register_buffer("weight", W)
        self.register_buffer("bias", b)
        self.reset_parameters()

    @torch.no_grad()
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        X = X.to(self.weight)
        return self.activation(super().forward(X))


class AnalyticLinear(torch.nn.Linear, metaclass=ABCMeta):
    def __init__(
        self,
        in_features: int,
        gamma: float = 1e-1,
        bias: bool = False,
        device: Optional[Union[torch.device, str, int]] = None,
        dtype=torch.double,
    ) -> None:
        super(torch.nn.Linear, self).__init__()  # Skip the Linear class
        factory_kwargs = {"device": device, "dtype": dtype}
        self.gamma: float = gamma
        self.bias: bool = bias
        self.dtype = dtype

        if bias:
            in_features += 1
        weight = torch.zeros((in_features, 0), **factory_kwargs)
        self.register_buffer("weight", weight)

    @torch.inference_mode()
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        X = X.to(self.weight)
        if self.bias:
            X = torch.cat((X, torch.ones(X.shape[0], 1).to(X)), dim=-1)
        return X @ self.weight

    @property
    def in_features(self) -> int:
        if self.bias:
            return self.weight.shape[0] - 1
        return self.weight.shape[0]

    @property
    def out_features(self) -> int:
        return self.weight.shape[1]

    @abstractmethod
    def fit(self, X: torch.Tensor, Y: torch.Tensor) -> None:
        raise NotImplementedError()

    def update(self) -> None:
        assert torch.isfinite(self.weight).all(), (
            "Pay attention to the numerical stability! "
            "A possible solution is to increase the value of gamma. "
            "Setting dtype=torch.double also helps."
        )


class RecursiveLinear(AnalyticLinear):
    """Closed-form (ridge-regression) recursive classifier head.

    `self.R` (the Regularized Feature Autocorrelation Matrix) and
    `self.weight` are the only persistent state this method keeps beyond
    the current task -- no raw exemplars, no per-class prototype bank.
    Per the project's six fairness criteria, `R` counts as memory in the
    fairness/audit table exactly like any other persistent analytic
    matrix; see compact_memory_bytes() in the baseline model files.
    """

    def __init__(
        self,
        in_features: int,
        gamma: float = 1e-1,
        bias: bool = False,
        device: Optional[Union[torch.device, str, int]] = None,
        dtype=torch.double,
    ) -> None:
        super().__init__(in_features, gamma, bias, device, dtype)
        factory_kwargs = {"device": device, "dtype": dtype}
        R = torch.eye(self.weight.shape[0], **factory_kwargs) / self.gamma
        self.register_buffer("R", R)

    @torch.no_grad()
    def fit(self, X: torch.Tensor, Y: torch.Tensor) -> None:
        X, Y = X.to(self.weight), Y.to(self.weight)
        if self.bias:
            X = torch.cat((X, torch.ones(X.shape[0], 1).to(X)), dim=-1)

        num_targets = Y.shape[1]
        if num_targets > self.out_features:
            increment_size = num_targets - self.out_features
            tail = torch.zeros((self.weight.shape[0], increment_size)).to(self.weight)
            self.weight = torch.cat((self.weight, tail), dim=1)
        elif num_targets < self.out_features:
            increment_size = self.out_features - num_targets
            tail = torch.zeros((Y.shape[0], increment_size)).to(Y)
            Y = torch.cat((Y, tail), dim=1)

        K = torch.inverse(torch.eye(X.shape[0]).to(X) + X @ self.R @ X.T)
        self.R -= self.R @ X.T @ K @ X @ self.R
        self.weight += self.R @ X.T @ (Y - X @ self.weight)


class SharedBackboneMixin:
    def _init_train(self, train_loader, test_loader):
        payload = self.args["shared_backbone"]["payload"]
        self._network.convnet.load_state_dict(
            payload["backbone_state_dict"], strict=True
        )
        self._network.to(self._device)
        self._freeze_backbone()
        self._network.eval()
        self.expected_backbone_md5 = payload["backbone_md5"]
        self.loaded_backbone_md5 = self.assert_backbone()

    def assert_backbone(self):
        actual = backbone_md5(self._network)
        if actual != self.expected_backbone_md5:
            raise AssertionError(f"Frozen backbone changed: {actual} != {self.expected_backbone_md5}")
        if any(p.requires_grad for p in self._network.convnet.parameters()):
            raise AssertionError("The backbone is unfrozen")
        return actual

    def _train(self, train_loader, test_loader):
        if self._cur_task > 0:
            self.assert_backbone()
        super()._train(train_loader, test_loader)
        self.assert_backbone()

    def after_task(self):
        super().after_task()
        self.assert_backbone()


class FeatureHook:
    """Keep a weak reference to the owner of the scene statistics."""

    def __init__(self, owner):
        self.owner = weakref.ref(owner)

    def __call__(self, module, inputs, output):
        owner = self.owner()
        if owner is None:
            raise RuntimeError("The scene alignment owner has been released")
        return owner._align_output(module, inputs, output)

    def __deepcopy__(self, memo):
        return self


def standardization_statistics(raw):
    """Compute population statistics and check the standardized features."""
    raw = np.asarray(raw, dtype=np.float64)
    mu, sigma = raw.mean(axis=0), raw.std(axis=0)
    aligned = ((raw - mu) / (sigma + EPSILON)).astype(np.float32)
    return {
        "mu": mu,
        "sigma": sigma,
        "n_pixels": len(raw),
        "mean_max_abs": float(np.max(np.abs(aligned.mean(axis=0, dtype=np.float64)))),
        "std_max_abs_error": float(
            np.max(np.abs(aligned.std(axis=0, dtype=np.float64) - 1))
        ),
        "sigma_min": float(sigma.min()),
        "epsilon": EPSILON,
    }


class SceneStatisticsCache:
    def __init__(self):
        self.values = {}
        self.computations = 0

    def get(self, model, manager, task):
        scene = manager.stage_scene(task)
        key = (model.assert_backbone(), scene)
        if key in self.values:
            return self.values[key], True
        started = perf_counter()
        spec = next(s for s in manager.benchmark["scenes"] if s["id"] == scene)
        # Convert annotations to a location mask before extracting features.
        positions = np.flatnonzero(read_array(spec, "gt").reshape(-1) > 0)
        dataset = Subset(manager.get_unlabeled(task), positions)
        assert dataset_scene(dataset) == scene
        chunks = []
        with RngGuard(), model.raw_features(), torch.no_grad():
            model._network.eval()
            for images, _ in DataLoader(
                dataset,
                batch_size=model.args["batch_size"],
                shuffle=False,
                num_workers=0,
            ):
                chunks.append(
                    model._network.extract_vector(images.to(model._device))
                    .cpu()
                    .numpy()
                )
        stats = standardization_statistics(np.concatenate(chunks))
        stats["locations_sha256"] = hashlib.sha256(positions.tobytes()).hexdigest()
        stats["seconds"] = perf_counter() - started
        stats["backbone_md5"] = key[0]
        assert stats["mean_max_abs"] < 1e-4, stats
        assert stats["std_max_abs_error"] < 1e-4, stats
        self.values[key] = stats
        self.computations += 1
        return stats, False


class SceneAlignMixin:
    def __init__(self, args):
        super().__init__(args)
        config = args.get("cscil", {}).get("align", {})
        self.align_enabled = config.get("enabled", False)
        if config.get("method", "scene_standardize") != "scene_standardize":
            raise ValueError(config)
        self._align_scene = None
        self._align_raw = False
        self.align_statistics = {}
        self.align_statistics_cache = SceneStatisticsCache()
        self.align_events = []
        self._align_hook = self._network.convnet.register_forward_hook(
            FeatureHook(self)
        )

    def _align_output(self, module, inputs, output):
        if not self.align_enabled or self._align_raw:
            return output
        if self._align_scene not in self.align_statistics:
            raise AssertionError(f"Missing alignment statistics for scene {self._align_scene}")
        stats = self.align_statistics[self._align_scene]
        value = output["features"]
        # Standardize in float64, then restore the original feature dtype.
        mu = torch.as_tensor(stats["mu"], device=value.device)
        sigma = torch.as_tensor(stats["sigma"], device=value.device)
        return {
            **output,
            "features": ((value.double() - mu) / (sigma + EPSILON)).to(value.dtype),
        }

    @contextmanager
    def raw_features(self):
        previous = self._align_raw
        self._align_raw = True
        try:
            yield
        finally:
            self._align_raw = previous

    @contextmanager
    def scene_context(self, scene):
        if self.align_enabled and scene not in self.align_statistics:
            # For the initial target evaluation, compute target statistics after source fitting.
            task = 0 if scene == self.data_manager.stage_scene(0) else 1
            self._ensure_scene(self.data_manager, task)
        previous = self._align_scene
        self._align_scene = scene
        try:
            yield
        finally:
            self._align_scene = previous

    def _ensure_scene(self, manager, task):
        if not self.align_enabled:
            return
        scene = manager.stage_scene(task)
        if scene in self.align_statistics:
            return
        self._network.to(self._device)
        stats, reused = self.align_statistics_cache.get(self, manager, task)
        self.align_statistics[scene] = stats
        self.align_events.append(
            {
                "task": task,
                "first_used_task": self._cur_task,
                "scene": scene,
                "reused": reused,
                **{k: v for k, v in stats.items() if k not in ("mu", "sigma")},
            }
        )
        self.assert_backbone()

    def _init_train(self, *args):
        super()._init_train(*args)  # Load and freeze the shared backbone.
        self._ensure_scene(self.data_manager, 0)  # Fit source statistics before fitting the classifier and prototypes.

    def _train(self, train_loader, test_loader):
        dataset_scene(train_loader.dataset)
        dataset_scene(test_loader.dataset)
        if self._cur_task > 0:
            self._ensure_scene(self.data_manager, self._cur_task)
        return super()._train(train_loader, test_loader)

    def _extract_features(self, loader):
        scene = dataset_scene(loader.dataset)
        with self.scene_context(scene):
            return super()._extract_features(loader)

    def close_align(self):
        self._align_hook.remove()


class AlignedFeTrIL(SceneAlignMixin, SharedBackboneMixin, FeTrIL_HSI):
    pass


class DSAL(SharedBackboneMixin, BaselineDSAL):
    pass
