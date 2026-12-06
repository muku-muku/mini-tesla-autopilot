"""CLI to train a semantic road segmentation model on comma10k."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from autopilot.dataset import discover_local_pairs, download_comma10k_subset
from autopilot.trainer import TrainConfig, train_pipeline


def plot_training_curve(summary: dict, out_path: Path) -> None:
    history = summary.get("history", [])
    if not history:
        return
    epochs = [r["epoch"] for r in history]
    train_loss = [r["train_loss"] for r in history]
    val_loss = [r["val_loss"] for r in history]
    val_miou = [r["val_mean_iou"] * 100.0 for r in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, train_loss, marker="o", label="Train Loss")
    ax1.plot(epochs, val_loss, marker="s", label="Val Loss")
    ax1.set_title("Loss Curve (CE + Dice)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, val_miou, marker="o", color="#10b981", label="Val mIoU (%)")
    ax2.set_title("Validation Mean IoU (%)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("mIoU (%)")
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Mini Tesla Autopilot segmentation model.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/comma10k"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--arch", type=str, default="Unet", choices=["Unet", "FPN", "DeepLabV3Plus", "PSPNet"])
    parser.add_argument("--encoder", type=str, default="mobilenet_v2")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--auto-download", type=int, default=0, help="Download N samples if data-dir is empty.")
    parser.add_argument("--plot-path", type=Path, default=Path("assets/training_curve.png"))
    args = parser.parse_args()

    pairs = discover_local_pairs(args.data_dir)
    if not pairs and args.auto_download > 0:
        pairs = download_comma10k_subset(args.data_dir, max_samples=args.auto_download)
    if not pairs:
        raise SystemExit(f"No comma10k pairs found in {args.data_dir}. Run scripts/download_data.py first.")

    cfg = TrainConfig(
        arch=args.arch,
        encoder_name=args.encoder,
        image_height=args.height,
        image_width=args.width,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
    )
    summary = train_pipeline(pairs, args.output_dir, cfg)
    plot_training_curve(summary, args.plot_path)
    print(f"Saved training summary -> {args.output_dir / 'training_summary.json'}")
    print(f"Saved training curve   -> {args.plot_path}")


if __name__ == "__main__":
    main()
