"""Evaluate each stage and scene. Accuracy and error rates are percentages."""
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from torch.utils.data import DataLoader

from utils.rng import RngGuard


def classification_metrics(y_true, y_pred):
    truth, prediction = np.asarray(y_true).reshape(-1), np.asarray(y_pred).reshape(-1)
    if truth.size == 0 or truth.shape != prediction.shape:
        raise ValueError("Predictions and labels must be nonempty and have the same shape")
    labels = np.unique(np.concatenate([truth, prediction]))
    matrix = confusion_matrix(truth, prediction, labels=labels)
    counts = matrix.sum(axis=1)
    present = counts > 0
    aa = np.mean(np.diag(matrix)[present] / counts[present])
    return {"oa_cur": float(np.mean(truth == prediction) * 100),
            "aa_cur": float(aa * 100),
            "kappa_cur": float(cohen_kappa_score(truth, prediction))}


def accuracy_for_positions(y_true, y_pred, positions):
    mask = np.isin(y_true, list(positions))
    return float(np.mean(y_true[mask] == y_pred[mask])*100) if mask.any() else None


def stage_metrics(y_true, y_pred, manager, task):
    y_true, y_pred = np.asarray(y_true).reshape(-1), np.asarray(y_pred).reshape(-1)
    old_count = sum(manager._increments[:task])
    total = old_count + manager.get_task_size(task)
    if np.any(y_true < 0) or np.any(y_true >= total) or np.any(y_pred < 0) or np.any(y_pred >= total):
        raise ValueError("Evaluation contains unseen classes or invalid predictions")
    scene = manager.stage_scene(task)
    cross = [p for p in range(old_count) if manager.intro_scene(p) != scene]
    same = [p for p in range(old_count) if manager.intro_scene(p) == scene]
    new = range(old_count, total)
    row = classification_metrics(y_true, y_pred)
    row.update(old_xscene=accuracy_for_positions(y_true, y_pred, cross),
               old_same=accuracy_for_positions(y_true, y_pred, same),
               new=accuracy_for_positions(y_true, y_pred, new))
    wrong = y_true != y_pred
    truth_old, prediction_old = y_true < old_count, y_pred < old_count
    for name, mask in {"err_old2new": truth_old & ~prediction_old,
                       "err_old2old": truth_old & prediction_old,
                       "err_new2old": ~truth_old & prediction_old,
                       "err_new2new": ~truth_old & ~prediction_old}.items():
        row[name] = float(np.mean(wrong & mask) * 100)
    return row


def compute_af(acc_matrix, cur_task):
    """Compute average forgetting from the lower-triangular accuracy matrix."""
    if cur_task == 0:
        return 0.0
    forget_list = []
    for j in range(cur_task):
        previous = [acc_matrix[l][j] for l in range(j, cur_task) if j < len(acc_matrix[l])]
        if previous:
            forget_list.append(max(previous) - acc_matrix[cur_task][j])
    return round(float(np.mean(forget_list)), 4) if forget_list else 0.0


def predict(model, dataset, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    for method in ("_predict_with_linear_classifier", "_predict_with_analytic_head", "_eval_cnn"):
        if hasattr(model, method):
            predictions, truth = getattr(model, method)(loader)
            predictions = np.asarray(predictions)
            return np.asarray(truth).reshape(-1), (predictions[:, 0] if predictions.ndim == 2 else predictions)
    raise AttributeError(f"No prediction method available for {type(model).__name__}")


def append_stage_csv(path, row):
    path = Path(path)
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(row):
                raise ValueError("Stage CSV columns do not match")
            if any(int(r["task"]) == int(row["task"]) and r["scene"] == str(row["scene"]) for r in reader):
                raise FileExistsError("This stage already has an evaluation row")
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_predictions(path, truth, prediction, **metadata):
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, y_true=truth, y_pred=prediction, **metadata)


def post_task(model, manager, args, task, output_dir, records, train_seconds, peak_cuda_mb):
    """Evaluate both scenes before advancing the model's known-class count."""
    started = perf_counter()
    total = sum(manager._increments[:task+1])
    seen = np.arange(total)
    exp = args["exp_name"]
    current = manager.stage_scene(task)
    predictions = {}
    scene_metrics = {}
    with RngGuard():
        # At task 0, evaluate the target scene to compute the zero-shot gap.
        for scene in manager._scene_ids:
            dataset = manager.get_dataset(seen, f"test@{scene}")
            truth, prediction = predict(model, dataset, args["batch_size"])
            predictions[scene] = (truth, prediction)
            scene_metrics[scene] = classification_metrics(truth, prediction)
            save_predictions(Path(output_dir)/f"{exp}_task{task}_{scene}.npz", truth, prediction,
                             scene=scene, task=task, class_order=args["class_order"])
    truth, prediction = predictions[current]
    row = {"seed": int(args["seed"]), "task": task, "scene": current,
           **stage_metrics(truth, prediction, manager, task)}
    source, target = manager._scene_ids
    row["retain_src"] = scene_metrics[source]["oa_cur"]
    row["zs_loss"] = scene_metrics[source]["oa_cur"] - scene_metrics[target]["oa_cur"] if task == 0 else None
    row["backbone_md5"] = model.assert_backbone()
    row["train_seconds"] = float(train_seconds)
    row["eval_seconds"] = perf_counter() - started
    row["peak_cuda_mb"] = float(max(peak_cuda_mb, torch.cuda.max_memory_allocated(model._device)/2**20)
                                if torch.device(model._device).type == "cuda" else peak_cuda_mb)
    row["compact_memory_bytes"] = int(model.compact_memory_bytes())
    row["loaded_backbone_md5"] = model.loaded_backbone_md5
    for key in ("pl_seconds","n_selected","pl_acc_on_gt","score_checked","score_mismatches",
                "pool","n_pool","n_excluded_cmr"):
        row[key] = getattr(model,"pl_last",{}).get(key,0 if key != "pl_acc_on_gt" else None)
    row["train_samples"] = len(model.train_loader.dataset)
    row["train_class_positions"] = json.dumps(model.train_loader.dataset.labels.unique().tolist())
    for scene in manager._scene_ids:
        for key, value in scene_metrics[scene].items():
            row[f"{scene}_{key}"] = value
    task_acc = []
    start = 0
    for size in manager._increments[:task+1]:
        task_acc.append(accuracy_for_positions(truth, prediction, range(start, start+size)))
        start += size
    row["group_accuracies"] = ";".join(str(x) for x in task_acc)
    matrix = [[float(v) for v in r["group_accuracies"].split(";")] for r in records] + [task_acc]
    row["aia"] = float(np.mean([r["oa_cur"] for r in records] + [row["oa_cur"]]))
    row["af"] = compute_af(matrix, task)
    append_stage_csv(Path(output_dir)/f"{exp}_cscil_stage.csv", row)
    return row
