"""Extract and cache frozen backbone features in memory."""
import hashlib
import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import DataLoader, Subset

from utils.cs_sequence_manager import code_path, read_array


def candidate_indices(manager, task, pool="labeled_locations"):
    scene = manager.stage_scene(task)
    spec = next(s for s in manager.benchmark["scenes"] if s["id"] == scene)
    tr = loadmat(code_path(spec["split"]), variable_names=["TR"])["TR"]
    mask = tr.reshape(-1) == 0
    if pool == "labeled_locations":
        # Use the annotation mask only to identify candidate positions.
        mask &= read_array(spec, "gt").reshape(-1) > 0
    elif pool != "whole_scene":
        raise ValueError(f"Unknown candidate pool: {pool}")
    return np.flatnonzero(mask)


class FrozenSceneFeatures:
    def __init__(self):
        self.key = None
        self.features = None

    def get(self, model, manager, task, pool="whole_scene", indices=None):
        scene = manager.stage_scene(task)
        if pool not in ("labeled_locations", "whole_scene"):
            raise ValueError(f"Unknown candidate pool: {pool}")
        if pool == "labeled_locations" and indices is None:
            indices = candidate_indices(manager, task, pool)
        digest = (
            hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()
            if pool == "labeled_locations"
            else None
        )
        key = (model.assert_backbone(), scene, id(manager._cubes[scene]), pool, digest)
        if key == self.key:
            return self.features
        dataset = manager.get_unlabeled(task)
        if pool == "labeled_locations":
            dataset = Subset(dataset, indices)
        loader = DataLoader(
            dataset, batch_size=model.args["batch_size"], shuffle=False, num_workers=0
        )
        features = np.empty(
            (len(dataset), model._network.feature_dim), dtype=np.float32
        )
        model._network.eval()
        start = 0
        with torch.no_grad():
            for images, coordinates in loader:
                batch = (
                    model._network.extract_vector(images.to(model._device))
                    .cpu()
                    .numpy()
                )
                features[start : start + len(batch)] = batch
                start += len(batch)
        assert start == len(dataset)
        self.key, self.features = key, features
        return features
