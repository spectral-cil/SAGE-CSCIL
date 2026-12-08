"""Run the SAGE paper protocol for one benchmark."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, pstdev
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from scipy.io import savemat

from hyperfree_features import prepare_features
from models.sage import SAGE
from utils.backbone import (
    atomic_save_shared,
    backbone_md5,
    ce_recipe,
    load_shared,
    train_ce,
)
from utils.cscil_eval import post_task
from utils.cs_sequence_manager import SingleSceneManager, read_array
from utils.rng import seed_all
from utils.splits import build_split

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("pavia", "houston", "hyrank")
PAPER_SEEDS = (0, 99, 999, 1234, 4567)
ORDERS = (1, 2, 3)
METRICS = {
    "oa_cur": "OA",
    "aa_cur": "AA",
    "kappa_cur": "Kappa",
    "aia": "AIA",
    "af": "AF",
    "old_xscene": "Target old-class accuracy",
    "retain_src": "Source OA",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def prepare_benchmark(dataset, data_root, splits_dir):
    descriptor = read_json(ROOT / "configs" / "benchmarks" / f"{dataset}.json")
    splits_dir.mkdir(parents=True)
    for scene in descriptor["scenes"]:
        for kind in ("image", "gt"):
            file = Path(scene[kind]["path"])
            folder = file.parent.name
            locations = (
                data_root / folder.removesuffix("_cs") / file.name,
                data_root / folder / file.name,
                data_root / file.name,
            )
            path = next((p for p in locations if p.is_file()), None)
            if path is None:
                raise FileNotFoundError(
                    f"Missing {scene['id']} {kind}. Expected {locations[0]}"
                )
            scene[kind]["path"] = str(path)
        gt = read_array(scene, "gt")
        if list(gt.shape) != scene["shape"][:2]:
            raise ValueError(f"Incorrect map shape for {scene['id']}: {gt.shape}")
        result = build_split(
            gt,
            len(descriptor["class_names"]),
            seed=descriptor["split_seed"],
            train_per_class=descriptor["train_per_class"],
            buffer=descriptor["overlap_buffer"],
        )
        split = splits_dir / f"{dataset}_{scene['id']}.mat"
        with split.open("xb") as stream:
            savemat(stream, result, do_compression=True)
        scene["split"] = str(split)
    return descriptor


def prepare_args(config, benchmark, order, seed, device):
    dataset = benchmark["benchmark"]
    setting = config["setting"]
    experts = []
    for name in ("E1", "E2"):
        expert = config[name]
        experts.append(
            {
                **expert,
                "seed": seed,
                "device": [device],
                "exp_name": f"sage_{dataset}_o{order}_s{seed}",
                "class_order": benchmark["class_orders"][order - 1],
                "increments": benchmark["increments"][setting],
                "patch_size": benchmark["patch_size"],
                "pca_num": benchmark["pca_num"],
                "batch_size": ce_recipe()["batch_size"],
                "convnet_type": "lsga",
                "cosine": True,
                "shared_backbone": {},
                "cscil": {
                    **expert.get("cscil", {}),
                    "enabled": True,
                    "benchmark": benchmark,
                    "setting": setting,
                    "order": order,
                },
            }
        )
    return experts


def backbone_for_run(args, manager, path, accept_existing):
    dataset = manager.get_dataset(np.arange(manager.get_task_size(0)), "train")
    fingerprint = hashlib.sha256(
        dataset.images.numpy().tobytes() + dataset.labels.numpy().tobytes()
    ).hexdigest()
    signature = {
        "benchmark": manager.benchmark["benchmark"],
        "setting": args["cscil"]["setting"],
        "order": args["cscil"]["order"],
        "seed": args["seed"],
        "class_order": args["class_order"],
        "increments": args["increments"],
        "train_fingerprint": fingerprint,
        "pca_num": manager.pca_num,
        "patch_size": manager.patch_size,
        "convnet_type": args["convnet_type"],
        "recipe": ce_recipe(),
    }
    if accept_existing:
        payload = load_shared(path)
        if signature != payload["signature"]:
            raise ValueError(
                f"Backbone was trained with different settings or data: {path}"
            )
        return payload

    network, metadata = train_ce(
        args, dataset, manager.get_task_size(0), args["device"][0]
    )
    payload = {
        "backbone_state_dict": {
            key: value.detach().cpu()
            for key, value in network.convnet.state_dict().items()
        },
        "backbone_md5": backbone_md5(network),
        "linear_head_state_dict": {
            key: value.detach().cpu() for key, value in network.fc.state_dict().items()
        },
        "signature": signature,
        **metadata,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_save_shared(path, payload)
    return payload


def run_seed(config, manager, order, seed, device, feature_cache, target, backbone_dir):
    e1, e2 = prepare_args(config, manager.benchmark, order, seed, device)
    dataset = manager.benchmark["benchmark"]
    output = target / f"order_{order}" / f"seed_{seed}"
    output.mkdir(parents=True)
    manager.set_current_task(0)
    file_name = f"{dataset}_{config['setting']}_o{order}_s{seed}_ce.pkl"
    path = (backbone_dir or target / "backbones") / file_name
    shared = backbone_for_run(
        e1, manager, path, accept_existing=backbone_dir is not None
    )
    for args in (e1, e2):
        args["shared_backbone"]["payload"] = shared

    seed_all(seed)
    model = SAGE(e1, e2, config["gate_spec"], feature_cache)
    records = []
    try:
        for task in range(manager.nb_tasks):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            manager.set_current_task(task)
            started = perf_counter()
            model.incremental_train(manager)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            row = post_task(
                model, manager, e1, task, output, records, perf_counter() - started, 0
            )
            records.append(row)
            for trace in model.export:
                with (output / f"gate_task{task}_{trace['scene']}.npz").open(
                    "xb"
                ) as stream:
                    np.savez_compressed(
                        stream,
                        flat=trace["flat"],
                        g=trace["g"],
                        decision=trace["decision"],
                    )
            model.export.clear()
            model.after_task()
            print(
                f"{dataset} order {order} seed {seed} "
                f"task {task + 1}/{manager.nb_tasks} | OA {row['oa_cur']:.4f}",
                flush=True,
            )
    finally:
        model.close_align()
    return records


def write_summary(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    return {"mean": mean(values), "std": pstdev(values), "n": len(values)}


def summary(output, results):
    final = [
        {"metric": label, **stats([stages[-1][key] for stages in results])}
        for key, label in METRICS.items()
    ]
    task_oa = [
        {"task": task, "scene": rows[0]["scene"], **stats([row["oa_cur"] for row in rows])}
        for task, rows in enumerate(zip(*results), start=1)
    ]
    write_summary(output / "sage_summary.csv", final)
    write_summary(output / "sage_task_oa.csv", task_oa)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument(
        "--data-root",
        required=True,
        type=Path,
        help="Directory with the downloaded Data-CSHSI files",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="New directory for local run artifacts",
    )
    features = parser.add_mutually_exclusive_group(required=True)
    features.add_argument(
        "--hyperfree-checkpoint",
        type=Path,
        help="Pinned HyperFree-b checkpoint for local extraction",
    )
    features.add_argument(
        "--feature-cache",
        type=Path,
        help="Reuse a compatible, locally generated HyperFree cache",
    )
    parser.add_argument(
        "--backbone-dir",
        type=Path,
        help="Read existing matching CE checkpoints from this directory",
    )
    parser.add_argument(
        "--order",
        type=int,
        choices=ORDERS,
        help="Run one predefined class order. Default: all three orders",
    )
    parser.add_argument(
        "--seed",
        type=int,
        action="append",
        help="Repeat to select seeds. Default: the five paper seeds",
    )
    parser.add_argument(
        "--device", default="cuda:0", help="PyTorch device, default cuda:0"
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Generate data splits and HyperFree features without training",
    )
    args = parser.parse_args()
    config = read_json(ROOT / "configs" / "paper" / f"{args.dataset}.json")
    seeds = args.seed if args.seed is not None else PAPER_SEEDS
    if len(set(seeds)) != len(seeds) or set(seeds) - set(PAPER_SEEDS):
        parser.error("Use distinct seeds from the five paper seeds.")
    target = args.output_dir.resolve()
    data_root = args.data_root.resolve(strict=True)
    if target.is_relative_to(data_root):
        parser.error("Place generated output outside the dataset directory.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation.")
    backbone_dir = args.backbone_dir.resolve(strict=True) if args.backbone_dir else None
    target.mkdir(parents=True)
    benchmark = prepare_benchmark(args.dataset, data_root, target / "splits")
    cache = (
        args.feature_cache.resolve(strict=True)
        if args.feature_cache
        else target / "hyperfree"
    )
    if args.hyperfree_checkpoint:
        prepare_features(
            benchmark, cache, args.hyperfree_checkpoint.resolve(strict=True), device
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if args.prepare_only:
        return

    orders = (args.order,) if args.order is not None else ORDERS
    results = []
    for order in orders:
        prototype, _ = prepare_args(config, benchmark, order, seeds[0], device)
        manager = SingleSceneManager(prototype)
        for seed in seeds:
            results.append(
                run_seed(config, manager, order, seed, device, cache, target, backbone_dir)
            )
    summary(target, results)


if __name__ == "__main__":
    main()
