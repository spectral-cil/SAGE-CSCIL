import numpy as np


def build_split(gt, class_count, seed=0, train_per_class=50, buffer=3):
    if buffer < 0:
        raise ValueError("overlap_buffer must be nonnegative")
    assert np.array_equal(np.unique(gt[gt > 0]), np.arange(1, class_count + 1))
    rng = np.random.default_rng(seed)
    tr = np.zeros(gt.shape, dtype=np.int32)
    te = np.zeros_like(tr)
    for label in range(1, class_count + 1):
        coords = np.argwhere(gt == label)
        n = len(coords)
        count = n // 2 if n < 100 else train_per_class
        chosen = coords[rng.choice(n, count, replace=False)]
        tr[chosen[:, 0], chosen[:, 1]] = label
    blocked = np.zeros(gt.shape, dtype=bool)
    for row, col in np.argwhere(tr > 0):
        blocked[
            max(0, row - buffer) : row + buffer + 1,
            max(0, col - buffer) : col + buffer + 1,
        ] = True
    exempt = []
    for label in range(1, class_count + 1):
        remaining = (gt == label) & (tr == 0)
        keep = remaining & ~blocked
        if buffer > 0 and np.count_nonzero(keep) < 10:
            exempt.append(label)
            keep = remaining
        te[keep] = label
    assert not np.any((tr > 0) & (te > 0))
    return {
        "TR": tr,
        "TE": te,
        "split_seed": seed,
        "train_per_class": train_per_class,
        "overlap_buffer": buffer,
        "patch_size_for_overlap_check": 2 * buffer + 1,
        "overlap_exempt_classes": np.asarray(exempt, dtype=np.int32),
    }
