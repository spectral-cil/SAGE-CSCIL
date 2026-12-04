"""Extract the frozen HyperFree-b feature used by cross-model verification."""
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

from models.adaptation import sha256
from utils.cs_sequence_manager import read_array
from utils.rng import RngGuard

VENDOR = Path(__file__).resolve().parent / "fm_probe" / "vendor"
CHECKPOINT_SHA256 = "bf207bf0d6a64e5a5e939cffbb850b0c72e29dda894ef9eda8950958688664c3"


def spectral_metadata(dataset, scene):
    ranges = {"pavia": (430.0, 860.0, 1.3), "hyrank": (400.0, 2500.0, 30.0)}
    if dataset == "houston":
        low, high, gsd = 380.0, 1050.0, 2.5 if scene["id"] == "13" else 1.0
    else:
        low, high, gsd = ranges[dataset]
    return np.linspace(low, high, scene["shape"][-1]).tolist(), gsd


def load_predictor(path, device):
    if sha256(path) != CHECKPOINT_SHA256:
        raise ValueError("Use the pinned HyperFree-b checkpoint listed in the README.")
    sys.path.insert(0, str(VENDOR))
    from HyperFree import HyperFree_Predictor, HyperFree_model_registry

    model = HyperFree_model_registry["vit_b"](
        checkpoint=str(path),
        encoder_global_attn_indexes=-1,
        merge_indexs=None,
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        key
        for key in model.image_encoder.state_dict()
        if not key.startswith("contras_modules.")
    }
    if any("image_encoder." + key not in state for key in required):
        raise ValueError("HyperFree-b is missing tensors used by its encoder.")
    del state
    gc.collect()
    model.eval().requires_grad_(False).to(device)
    return HyperFree_Predictor(model)


def extract_scene(predictor, cube, positions, wavelengths, gsd):
    height, width, _ = cube.shape
    if cube.max() > 500:
        image = cube.astype(np.float32)
    else:
        normalized = (cube.astype(np.float32) - cube.min()) / max(
            float(cube.max() - cube.min()), 1e-12
        )
        image = (255 * normalized).astype(np.uint8)
    side = max(height, width)
    encoded_gsd = torch.tensor([gsd / (1024 / side)])
    with torch.inference_mode():
        predictor.set_image(image, True, wavelengths, encoded_gsd)
        grid = predictor.model.image_encoder.multi_stage_features[1][0]
        y = (positions // width) * grid.shape[1] // side
        x = (positions % width) * grid.shape[2] // side
        features = grid[
            :,
            torch.as_tensor(y, device=grid.device),
            torch.as_tensor(x, device=grid.device),
        ].T
        return features.cpu().numpy()


def prepare_features(benchmark, directory, checkpoint, device):
    directory.mkdir(parents=True)
    with RngGuard():
        torch.manual_seed(0)
        np.random.seed(0)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        predictor = load_predictor(checkpoint, device)
        for scene in benchmark["scenes"]:
            cube = read_array(scene, "image")
            if tuple(cube.shape) != tuple(scene["shape"]):
                raise ValueError(
                    f"Unexpected image shape for {scene['id']}: {cube.shape}"
                )
            positions = np.flatnonzero(read_array(scene, "gt").reshape(-1) > 0)
            wavelengths, gsd = spectral_metadata(benchmark["benchmark"], scene)
            features = extract_scene(predictor, cube, positions, wavelengths, gsd)
            path = directory / f"HyperFree_{scene['id']}.npz"
            with path.open("xb") as stream:
                np.savez_compressed(
                    stream,
                    features=features.astype(np.float32),
                    flat_indices=positions,
                    scene_shape=np.asarray(scene["shape"][:2]),
                )
            metadata = {"status": "complete", "feature_sha256": sha256(path)}
            with path.with_suffix(".json").open("x", encoding="utf-8") as stream:
                json.dump(metadata, stream, indent=2)
            print(
                f"HyperFree-b scene {scene['id']} | {len(features)} features",
                flush=True,
            )
            predictor.reset_image()
            predictor.model.image_encoder.multi_stage_features = []
            del cube, features
