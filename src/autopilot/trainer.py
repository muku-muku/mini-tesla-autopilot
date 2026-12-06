"""Training and validation loop with combined CrossEntropy + Dice loss and IoU tracking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from autopilot.classes import IGNORE_INDEX, NUM_CLASSES
from autopilot.dataset import Comma10kDataset, SamplePair, split_train_val
from autopilot.metrics import EvaluationReport, SegmentationEvaluator, format_report
from autopilot.model import ModelConfig, build_segmentation_model, save_checkpoint, select_device


@dataclass
class TrainConfig:
    """Hyperparameters for training a Mini Tesla Autopilot segmentation model."""

    arch: str = "Unet"
    encoder_name: str = "mobilenet_v2"
    encoder_weights: Optional[str] = "imagenet"
    image_height: int = 288
    image_width: int = 384
    epochs: int = 10
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    val_fraction: float = 0.15
    num_workers: int = 0
    device: str = "auto"
    seed: int = 42


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, EvaluationReport]:
    """Evaluate a segmentation model on a DataLoader and return (val_loss, EvaluationReport)."""
    model.eval()
    ce_loss = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    evaluator = SegmentationEvaluator(num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX)
    total_loss = 0.0
    n_batches = 0

    with torch.inference_mode():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)
            loss = ce_loss(logits, masks)
            total_loss += float(loss.item())
            n_batches += 1

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            evaluator.update(preds, masks.cpu().numpy())

    avg_loss = total_loss / max(1, n_batches)
    return avg_loss, evaluator.compute()


def train_pipeline(
    pairs: List[SamplePair],
    output_dir: str | Path,
    cfg: TrainConfig,
) -> Dict[str, Any]:
    """Run full train + validation loop, saving the best checkpoint and history JSON."""
    torch.manual_seed(cfg.seed)
    device = select_device(cfg.device)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_pairs, val_pairs = split_train_val(pairs, val_fraction=cfg.val_fraction, seed=cfg.seed)
    hw = (cfg.image_height, cfg.image_width)
    train_ds = Comma10kDataset(train_pairs, image_size=hw, augment=True, seed=cfg.seed)
    val_ds = Comma10kDataset(val_pairs, image_size=hw, augment=False, seed=cfg.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=len(train_ds) > cfg.batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    model_cfg = ModelConfig(
        arch=cfg.arch,
        encoder_name=cfg.encoder_name,
        encoder_weights=cfg.encoder_weights,
        num_classes=NUM_CLASSES,
        image_height=cfg.image_height,
        image_width=cfg.image_width,
    )
    model = build_segmentation_model(model_cfg).to(device)

    ce_loss = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    dice_loss = smp.losses.DiceLoss(mode="multiclass", ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))

    best_miou = -1.0
    best_report: Optional[EvaluationReport] = None
    history: List[Dict[str, Any]] = []
    best_ckpt_path = out_path / "best_model.pt"

    print(
        f"Training {cfg.arch} ({cfg.encoder_name}) on {device} | "
        f"train={len(train_ds)}, val={len(val_ds)}, size={hw}, epochs={cfg.epochs}"
    )

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        n_steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False)
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = 0.6 * ce_loss(logits, masks) + 0.4 * dice_loss(logits, masks)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            n_steps += 1
            pbar.set_postfix(loss=f"{running_loss / n_steps:.4f}")

        scheduler.step()
        train_loss = running_loss / max(1, n_steps)
        val_loss, report = evaluate_model(model, val_loader, device)

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_mean_iou": round(report.mean_iou, 4),
            "val_pixel_accuracy": round(report.pixel_accuracy, 4),
            "per_class_iou": {
                k: (None if v != v else round(float(v), 4))
                for k, v in report.per_class_iou.items()
            },
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{cfg.epochs:02d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"mIoU={report.mean_iou * 100:.2f}% | pixel_acc={report.pixel_accuracy * 100:.2f}%"
        )

        if report.mean_iou > best_miou:
            best_miou = report.mean_iou
            best_report = report
            save_checkpoint(
                best_ckpt_path,
                model,
                model_cfg,
                metrics=record,
                epoch=epoch,
            )

    summary = {
        "train_config": asdict(cfg),
        "device": str(device),
        "num_train_samples": len(train_ds),
        "num_val_samples": len(val_ds),
        "best_epoch": max(history, key=lambda r: r["val_mean_iou"])["epoch"] if history else 0,
        "best_val_mean_iou": round(best_miou, 4),
        "best_per_class_iou": (
            {
                k: (None if v != v else round(float(v), 4))
                for k, v in best_report.per_class_iou.items()
            }
            if best_report
            else {}
        ),
        "best_checkpoint": str(best_ckpt_path),
        "history": history,
    }
    (out_path / "training_summary.json").write_text(json.dumps(summary, indent=2))
    if best_report:
        print("\n" + format_report(best_report, title="Best Validation Checkpoint"))
    return summary
