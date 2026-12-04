"""Train or load a source-scene CE backbone shared by both experts."""
import hashlib
import os
import uuid
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from utils.inc_net import IncrementalNet
from utils.rng import seed_all


def ce_recipe():
    return {
        "epochs": 100,
        "lr": 0.05,
        "momentum": 0.9,
        "weight_decay": 0.0002,
        "milestones": [50, 100],
        "lr_decay": 0.1,
        "batch_size": 128,
        "head": "SimpleLinear",
    }


def state_md5(state):
    digest = hashlib.md5()
    for key in sorted(state):
        digest.update(state[key].detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def backbone_md5(network):
    network = network.module if isinstance(network, torch.nn.DataParallel) else network
    return state_md5(network.convnet.state_dict())


def load_shared(path):
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    md5 = state_md5(payload["backbone_state_dict"])
    if (
        md5 != payload["backbone_md5"]
        or md5 != path.with_suffix(".md5").read_text().strip()
    ):
        raise ValueError(f"Shared backbone checksum mismatch: {path}")
    return payload


def train_ce(args, dataset, class_count, device):
    """Train on source labels for the fixed number of epochs."""
    seed_all(int(args["seed"]))
    recipe = ce_recipe()
    network = IncrementalNet(args, False)
    network.update_fc(class_count)
    network.to(device)
    loader = DataLoader(
        dataset,
        batch_size=recipe["batch_size"],
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(int(args["seed"])),
    )
    optimizer = torch.optim.SGD(
        network.parameters(),
        lr=recipe["lr"],
        momentum=recipe["momentum"],
        weight_decay=recipe["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=recipe["milestones"], gamma=recipe["lr_decay"]
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    losses = []
    for epoch in range(recipe["epochs"]):
        network.train()
        loss_sum = 0.0
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            loss = F.cross_entropy(network(inputs)["logits"], targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(targets)
        scheduler.step()
        losses.append(loss_sum / len(dataset))
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(
                f"[CE] epoch {epoch+1}/{recipe['epochs']} loss={losses[-1]:.6f}",
                flush=True,
            )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    metadata = {
        "recipe": recipe,
        "train_seconds": perf_counter() - started,
        "peak_cuda_mb": torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda"
        else 0.0,
        "epoch_losses": losses,
        "train_samples": len(dataset),
    }
    network.eval()
    return network, metadata


def atomic_save_shared(path, payload):
    path = Path(path)
    token = uuid.uuid4().hex
    temporary = path.with_name(path.name + "." + token + ".part")
    checksum_tmp = path.with_name(path.name + "." + token + ".md5.part")
    if path.exists() or path.with_suffix(".md5").exists():
        raise FileExistsError("Shared backbone or checksum already exists")
    with temporary.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    checked = torch.load(temporary, map_location="cpu", weights_only=True)
    if state_md5(checked["backbone_state_dict"]) != payload["backbone_md5"]:
        raise ValueError("Temporary backbone checksum mismatch")
    with checksum_tmp.open("x", encoding="ascii") as stream:
        stream.write(payload["backbone_md5"] + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    # Publish the validated checkpoint and its checksum.
    temporary.rename(path)
    checksum_tmp.rename(path.with_suffix(".md5"))
