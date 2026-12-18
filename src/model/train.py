"""
Pipeline step 4: fine-tune a pretrained CNN on the crops (open / closed / not_visible).

Notebook usage:
    summary = train(TrainConfig(arch="resnet18", lr=3e-4, epochs=15, seed=0))

- Model: any timm architecture with ImageNet weights; the classifier head is
  replaced by a 3-class head. --freeze-backbone trains only that head.
- Loss: cross-entropy with inverse-frequency class weights (imbalance).
- Model selection: the epoch with the best **validation macro-F1** is kept;
  the loss is never used as a metric.
- Test data is not touched here (see the evaluation step).

Outputs per run (run_id = <timestamp>_<arch>_<crop_kind>):
    outputs/models/<run_id>/model.pt      state dict + config + classes
    outputs/runs/<run_id>/summary.json    RunSummary (history, train/val metrics)
    outputs/runs/<run_id>/history.csv
    experiments/log.csv                   one appended row
"""

import csv
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.model.dataset import CropDataset, build_transform, input_size, load_all_records, select_records
from src.model.metrics import frame_metrics
from src.shared import (
    CLASSES,
    CROPS_DIR,
    EXPERIMENT_LOG,
    MODEL_DIR,
    ROOT,
    RUN_DIR,
    EpochResult,
    FrameMetrics,
    RunSummary,
    TrainConfig,
)

LOG_COLUMNS = [
    "run_id", "timestamp", "git_commit", "arch", "pretrained", "freeze_backbone", "crop_kind",
    "img_size", "epochs", "best_epoch", "lr", "batch_size", "seed", "n_train", "n_val",
    "train_accuracy", "val_accuracy", "val_macro_f1", "val_precision_closed", "val_recall_closed",
    "notes",
]


# ── Helpers ───────────────────────────────────────────────────────────────────


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str) -> torch.device:
    if name == "mps" and not torch.backends.mps.is_available():
        name = "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        name = "cpu"
    return torch.device(name)


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"], cwd=ROOT) != 0
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def is_vit(arch: str) -> bool:
    """Vision Transformers get the input size at construction (position embeddings)."""
    return arch.startswith("vit_")


def build_model(arch: str, pretrained: bool, freeze_backbone: bool,
                img_size: tuple[int, int] | None = None) -> nn.Module:
    """timm model with a new 3-class head.

    For ViTs (e.g. DINOv2), img_size (h, w) sets the patch grid; it must be a
    multiple of the patch size (14 for DINOv2). CNNs take any size and ignore it.
    freeze_backbone: only the classifier head (get_classifier()) trains.
    """
    if is_vit(arch):
        if img_size is None:
            raise ValueError(f"{arch} needs img_size")
        model = timm.create_model(arch, pretrained=pretrained, num_classes=len(CLASSES), img_size=img_size)
        patch = model.patch_embed.patch_size
        if img_size[0] % patch[0] or img_size[1] % patch[1]:
            raise ValueError(f"img_size {img_size} must be a multiple of the patch size {patch}")
    else:
        model = timm.create_model(arch, pretrained=pretrained, num_classes=len(CLASSES))
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.get_classifier().parameters():
            p.requires_grad = True
    return model


def class_weights(targets: list[int]) -> torch.Tensor:
    """Inverse-frequency weights, mean 1 over present classes; absent classes get 0."""
    counts = np.bincount(targets, minlength=len(CLASSES)).astype(float)
    weights = np.where(counts > 0, counts.sum() / np.maximum(counts, 1), 0.0)
    present = weights > 0
    weights[present] /= weights[present].mean()
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[int], list[int]]:
    model.eval()
    y_true, y_pred = [], []
    for images, targets in loader:
        logits = model(images.to(device))
        y_pred += logits.argmax(1).cpu().tolist()
        y_true += targets.tolist()
    return y_true, y_pred


def _closed(m: FrameMetrics, field: str) -> float | None:
    return getattr(m.per_class["closed"], field)


def new_run_id(config: TrainConfig, *dirs: Path) -> str:
    """<timestamp>_<arch>_<crop_kind>, with a counter if that already exists (runs < 1 s apart)."""
    base = f"{datetime.now():%Y%m%d-%H%M%S}_{config.arch}_{config.crop_kind}"
    run_id, n = base, 1
    while any((d / run_id).exists() for d in dirs):
        n += 1
        run_id = f"{base}_{n}"
    return run_id


# ── Training ──────────────────────────────────────────────────────────────────


def train(config: TrainConfig, crops_dir: Path = CROPS_DIR, model_dir: Path = MODEL_DIR,
          run_dir: Path = RUN_DIR, log_path: Path = EXPERIMENT_LOG) -> RunSummary:
    set_seed(config.seed)
    device = pick_device(config.device)
    img_size = input_size(config)

    records = load_all_records(crops_dir)
    train_records = select_records(records, ["train"], config.min_eye_confidence)
    val_records = select_records(records, ["val"], config.min_eye_confidence)
    if not train_records or not val_records:
        raise RuntimeError(f"need train and val crops (got {len(train_records)}/{len(val_records)})")

    train_ds = CropDataset(train_records, config.crop_kind, build_transform(img_size, True), crops_dir)
    train_eval_ds = CropDataset(train_records, config.crop_kind, build_transform(img_size, False), crops_dir)
    val_ds = CropDataset(val_records, config.crop_kind, build_transform(img_size, False), crops_dir)
    gen = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, generator=gen)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=config.batch_size)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size)

    model = build_model(config.arch, config.pretrained, config.freeze_backbone, img_size).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_ds.targets).to(device))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    run_id = new_run_id(config, model_dir, run_dir)
    out_model = model_dir / run_id
    out_run = run_dir / run_id
    out_model.mkdir(parents=True, exist_ok=True)
    out_run.mkdir(parents=True, exist_ok=True)

    history: list[EpochResult] = []
    best_f1, best_epoch = -1.0, 0
    for epoch in range(1, config.epochs + 1):
        start = time.time()
        model.train()
        correct = seen = 0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            loss = loss_fn(logits, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            correct += int((logits.argmax(1) == targets).sum())
            seen += len(targets)
        scheduler.step()

        val = frame_metrics(*predict(model, val_loader, device))
        result = EpochResult(
            epoch=epoch,
            train_accuracy=correct / seen if seen else None,  # on augmented batches
            val_accuracy=val.accuracy,
            val_macro_f1=val.macro_f1,
            val_recall_closed=_closed(val, "recall"),
            seconds=round(time.time() - start, 1),
        )
        history.append(result)
        print(f"epoch {epoch:3d}  train_acc {result.train_accuracy:.3f}  "
              f"val_acc {val.accuracy:.3f}  val_macroF1 {val.macro_f1:.3f}  ({result.seconds:.0f} s)")
        if (val.macro_f1 or 0.0) > best_f1:
            best_f1, best_epoch = val.macro_f1 or 0.0, epoch
            torch.save({"state_dict": model.state_dict(), "config": config.model_dump(),
                        "classes": CLASSES, "epoch": epoch}, out_model / "model.pt")

    # Final metrics with the best epoch's weights, without augmentation.
    model.load_state_dict(torch.load(out_model / "model.pt", map_location=device)["state_dict"])
    train_metrics = frame_metrics(*predict(model, train_eval_loader, device))
    val_metrics = frame_metrics(*predict(model, val_loader, device))

    summary = RunSummary(
        run_id=run_id,
        git_commit=git_commit(),
        config=config.model_dump(),
        n_images={"train": train_ds.class_counts(), "val": val_ds.class_counts()},
        best_epoch=best_epoch,
        history=tuple(history),
        train_metrics=train_metrics,
        val_metrics=val_metrics,
    )
    (out_run / "summary.json").write_text(summary.model_dump_json(indent=2))
    with open(out_run / "history.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, list(EpochResult.model_fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(h.model_dump() for h in history)
    append_log(summary, log_path)
    return summary


def append_log(summary: RunSummary, log_path: Path) -> None:
    """One row per run in experiments/log.csv (header written if missing)."""
    c = summary.config
    row = {
        "run_id": summary.run_id, "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": summary.git_commit, "arch": c["arch"], "pretrained": c["pretrained"],
        "freeze_backbone": c["freeze_backbone"], "crop_kind": c["crop_kind"],
        "img_size": "x".join(map(str, c["img_size"])), "epochs": c["epochs"],
        "best_epoch": summary.best_epoch, "lr": c["lr"], "batch_size": c["batch_size"],
        "seed": c["seed"], "n_train": sum(summary.n_images["train"].values()),
        "n_val": sum(summary.n_images["val"].values()),
        "train_accuracy": summary.train_metrics.accuracy, "val_accuracy": summary.val_metrics.accuracy,
        "val_macro_f1": summary.val_metrics.macro_f1,
        "val_precision_closed": _closed(summary.val_metrics, "precision"),
        "val_recall_closed": _closed(summary.val_metrics, "recall"),
        "notes": c["notes"],
    }
    row = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
    new = not log_path.exists() or log_path.read_text().strip() == ""
    if not new and log_path.read_text().splitlines()[0].split(",") != LOG_COLUMNS:
        raise RuntimeError(f"{log_path} has a different header; refusing to mix formats")
    with open(log_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, LOG_COLUMNS, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)
