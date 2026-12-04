"""Build scene and task datasets with labels indexed by class order."""
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.io import loadmat
from sklearn.decomposition import PCA
from torch.utils.data import ConcatDataset, Dataset, Subset

from utils.preprocess import mirror_hsi

CODE_ROOT = Path(__file__).resolve().parents[1]


def code_path(path):
    path = Path(path)
    return path if path.is_absolute() else CODE_ROOT / path


def load_benchmark(path):
    with code_path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def read_array(scene, kind):
    """Read a MAT array and apply the requested transposition to images."""
    spec = scene[kind]
    path = code_path(spec["path"])
    if scene["format"] == "v7.3":
        with h5py.File(path, "r") as stream:
            value = np.asarray(stream[spec["key"]])
    elif scene["format"] == "v5":
        value = np.asarray(loadmat(path, variable_names=[spec["key"]])[spec["key"]])
    else:
        raise ValueError(f"Unsupported MAT format: {scene['format']}")
    if kind == "image" and spec.get("transpose"):
        value = value.transpose(*spec["transpose"])
    return value


def read_scene(scene, class_count):
    cube, gt = read_array(scene, "image"), read_array(scene, "gt")
    assert cube.ndim == 3 and list(cube.shape) == scene["shape"], (
        scene["id"],
        cube.shape,
    )
    assert gt.shape == cube.shape[:2], (scene["id"], gt.shape, cube.shape)
    assert np.array_equal(np.unique(gt[gt > 0]), np.arange(1, class_count + 1))
    assert np.isfinite(cube).all() and np.isfinite(gt).all()
    assert np.all(gt >= 0)
    return cube, gt


def normalize_scene(cube):
    x = np.asarray(cube, dtype=np.float32).copy()
    maximum = x.max()
    if maximum != 0:
        x /= maximum
    norms = np.linalg.norm(x, axis=2, keepdims=True)
    norms[norms == 0] = 1
    x /= norms
    return x


class SourceFittedPreprocessor:
    """Fit on all source pixels and apply the same scaling to both scenes."""

    def __init__(self, source, pca_num):
        flat = source.reshape(-1, source.shape[-1])
        self.pca = PCA(n_components=pca_num, whiten=True, svd_solver="full").fit(flat)
        projected = self.pca.transform(flat)
        self.min = projected.min(axis=0)
        self.max = projected.max(axis=0)
        self.scale = self.max - self.min
        self.scale[self.scale == 0] = 1
        self.pca_num = pca_num

    def apply(self, cube):
        projected = self.pca.transform(cube.reshape(-1, cube.shape[-1]))
        projected = (projected - self.min) / self.scale
        return projected.reshape(*cube.shape[:2], self.pca_num).astype(np.float32)


class PatchImages:
    """Extract patches lazily from scene cubes and center coordinates."""

    def __init__(self, cubes, coordinates, scene_indices, patch_size):
        self.cubes = tuple(cubes)
        self.coordinates = np.asarray(coordinates, dtype=np.int64).reshape(-1, 2)
        self.scene_indices = np.asarray(scene_indices, dtype=np.int64)
        self.patch_size = patch_size
        self.shape = (len(self.coordinates), cubes[0].shape[-1], patch_size, patch_size)
        self.dtype = torch.float32

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.cpu().numpy()
        if not np.isscalar(index) or isinstance(index, slice):
            chosen = np.arange(len(self))[index]
            chosen = np.asarray(chosen).reshape(-1)
            if len(chosen) == 0:
                return torch.empty((0, *self.shape[1:]), dtype=self.dtype)
            return torch.stack([self[int(i)] for i in chosen])
        row, col = self.coordinates[int(index)]
        cube = self.cubes[self.scene_indices[int(index)]]
        patch = cube[row : row + self.patch_size, col : col + self.patch_size]
        return torch.from_numpy(patch.transpose(2, 0, 1).copy())


class ScenePatchDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


class UnlabeledSceneDataset(Dataset):
    """Expose scene patches and coordinates for unlabeled inference."""

    labels = None

    def __init__(self, cube, shape, patch_size):
        self.coordinates = np.indices(shape).reshape(2, -1).T.copy()
        self.images = PatchImages(
            [cube],
            self.coordinates,
            np.zeros(len(self.coordinates), dtype=np.int64),
            patch_size,
        )

    def __len__(self):
        return len(self.coordinates)

    def __getitem__(self, index):
        return self.images[index], torch.from_numpy(self.coordinates[index].copy())


class SceneSequenceManager:
    def __init__(self, args):
        config = args.get("cscil") or {}
        if not config.get("enabled"):
            raise ValueError("Enable the cross-scene protocol with cscil.enabled=true")
        self.benchmark = config["benchmark"]
        benchmark = self.benchmark
        if (
            benchmark["fit_scope"] != "source_only"
            or config.get("fit_scope", "source_only") != "source_only"
        ):
            raise ValueError("fit_scope must be source_only")
        self.patch_size = int(benchmark["patch_size"])
        self.pca_num = int(benchmark["pca_num"])
        if self.patch_size != 7 or self.pca_num != 36:
            raise ValueError("The paper protocols use 36 PCA components and 7 × 7 patches")
        for key in ("patch_size", "pca_num"):
            if key in args and int(args[key]) != getattr(self, key):
                raise ValueError(f"{key} differs from the benchmark setting")
        self._class_order = [int(x) for x in args["class_order"]]
        self._increments = [int(x) for x in args["increments"]]
        count = len(benchmark["class_names"])
        if sorted(self._class_order) != list(range(count)):
            raise ValueError("class_order must be a permutation of the zero-based class IDs")
        if any(x <= 0 for x in self._increments) or sum(self._increments) != count:
            raise ValueError("increments must be positive and sum to the class count")
        self._current_task = 0
        self._scene_ids = [s["id"] for s in benchmark["scenes"]]
        if len(self._scene_ids) != 2 or len(set(self._scene_ids)) != 2:
            raise ValueError("Provide two distinct scenes in source-to-target order")
        self._cubes, self._coordinates, self._shapes = {}, {}, {}
        for scene_index, scene in enumerate(benchmark["scenes"]):
            cube, gt = read_scene(scene, count)
            normalized = normalize_scene(cube)
            del cube
            if scene_index == 0:
                self.preprocessor = SourceFittedPreprocessor(normalized, self.pca_num)
            transformed = self.preprocessor.apply(normalized)
            del normalized
            height, width, bands = transformed.shape
            padded = mirror_hsi(
                height, width, bands, transformed, self.patch_size
            ).astype(np.float32)
            del transformed
            scene_id = scene["id"]
            self._cubes[scene_id] = padded
            self._shapes[scene_id] = (height, width)
            split = loadmat(code_path(scene["split"]))
            tr, te = split["TR"], split["TE"]
            assert tr.shape == te.shape == gt.shape
            assert not np.any((tr > 0) & (te > 0)), "Training and test centers overlap"
            for name, mask in (("train", tr), ("test", te)):
                assert np.all((mask == 0) | (mask == gt)), "Split labels do not match the ground truth"
                self._coordinates[scene_id, name] = {
                    c: np.argwhere(mask == c + 1) for c in range(count)
                }
            del gt, tr, te, split

    @property
    def nb_tasks(self):
        return len(self._increments)

    def get_task_size(self, task):
        self.stage_scene(task)
        return self._increments[int(task)]

    def get_total_classnum(self):
        return len(self._class_order)

    def set_current_task(self, task_id):
        self.stage_scene(task_id)
        self._current_task = int(task_id)

    def stage_scene(self, task):
        task = int(task)
        if not 0 <= task < self.nb_tasks:
            raise IndexError(task)
        return self._scene_ids[0 if task == 0 else 1]

    def task_of_position(self, position):
        position = int(position)
        if not 0 <= position < self.get_total_classnum():
            raise IndexError(position)
        return int(np.searchsorted(np.cumsum(self._increments), position, side="right"))

    def intro_scene(self, position):
        return self.stage_scene(self.task_of_position(position))

    def get_dataset(self, indices, source):
        """Build a dataset for the given class positions and an optional explicit scene."""
        parts = str(source).split("@")
        if len(parts) > 2 or parts[0] not in ("train", "test"):
            raise ValueError(f"Unsupported split or scene selector: {source}")
        split = parts[0]
        explicit = parts[1] if len(parts) == 2 else None
        if explicit is not None and explicit not in self._scene_ids:
            raise ValueError(f"Unknown scene: {explicit}")
        positions = list(dict.fromkeys(int(i) for i in np.asarray(indices).reshape(-1)))
        selections = []
        for position in positions:
            self.task_of_position(position)
            scene = explicit or (
                self.intro_scene(position)
                if split == "train"
                else self.stage_scene(self._current_task)
            )
            selections.append((scene, position))
        coords, labels, scene_indices = [], [], []
        for scene, position in selections:
            points = self._coordinates[scene, split][self._class_order[position]]
            coords.extend(points)
            labels.extend([position] * len(points))
            scene_indices.extend([self._scene_ids.index(scene)] * len(points))
        images = PatchImages(
            [self._cubes[s] for s in self._scene_ids],
            coords,
            scene_indices,
            self.patch_size,
        )
        # Materialize the small labeled training set.
        if split == "train":
            images = images[:]
        return ScenePatchDataset(images, labels)

    def get_unlabeled(self, task):
        scene = self.stage_scene(task)
        return UnlabeledSceneDataset(
            self._cubes[scene], self._shapes[scene], self.patch_size
        )


def dataset_scene(dataset):
    if isinstance(dataset, Subset):
        return dataset_scene(dataset.dataset)
    if isinstance(dataset, ConcatDataset):
        scenes = {dataset_scene(d) for d in dataset.datasets}
    else:
        scenes = set(getattr(dataset, "cscil_scenes", ()))
    if len(scenes) != 1:
        raise AssertionError(f"Each loader must contain one scene: {sorted(scenes)}")
    return next(iter(scenes))


class SingleSceneManager(SceneSequenceManager):
    def __init__(self, args):
        if args["cscil"].get("protocol", "main") != "main":
            raise ValueError("This manager supports the main protocol")
        super().__init__(args)

    def get_dataset(self, indices, source):
        parts = source.split("@")
        if len(parts) == 2:
            scenes = {parts[1]}
        elif parts[0] == "train":
            scenes = {self.intro_scene(int(p)) for p in indices}
        else:
            scenes = {self.stage_scene(self._current_task)}
        if len(scenes) != 1:
            raise AssertionError(f"Each dataset must contain one scene: {sorted(scenes)}")
        dataset = super().get_dataset(indices, source)
        dataset.cscil_scenes = tuple(scenes)
        return dataset

    def get_unlabeled(self, task):
        dataset = super().get_unlabeled(task)
        dataset.cscil_scenes = (self.stage_scene(task),)
        return dataset
