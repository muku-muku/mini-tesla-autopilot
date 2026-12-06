"""CLI to evaluate per-class IoU, mIoU, pixel accuracy, and night/rain robustness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import cv2
import numpy as np

from autopilot.classes import NUM_CLASSES, rgb_mask_to_class_id
from autopilot.dataset import discover_local_pairs, split_train_val
from autopilot.inference import AutopilotPredictor
from autopilot.metrics import SegmentationEvaluator, format_report
from autopilot.weather_aug import apply_weather


def evaluate_condition(
    predictor: AutopilotPredictor,
    val_pairs,
    condition: str,
) -> Dict:
    evaluator = SegmentationEvaluator(num_classes=NUM_CLASSES)
    for pair in val_pairs:
        img_bgr = cv2.imread(str(pair.image_path), cv2.IMREAD_COLOR)
        mask_bgr = cv2.imread(str(pair.mask_path), cv2.IMREAD_COLOR)
        if img_bgr is None or mask_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
        gt = rgb_mask_to_class_id(mask_rgb, nearest_fallback=True)

        cond_rgb = apply_weather(img_rgb, condition)
        pred = predictor.predict_mask(cond_rgb)
        evaluator.update(pred, gt)

    report = evaluator.compute()
    print("\n" + format_report(report, title=f"Validation ({condition})"))
    return {
        "condition": condition,
        "mean_iou": round(report.mean_iou, 4),
        "pixel_accuracy": round(report.pixel_accuracy, 4),
        "per_class_iou": {
            k: (None if np.isnan(v) else round(float(v), 4))
            for k, v in report.per_class_iou.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate segmentation IoU across weather conditions.")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/autopilot_mobilenetv2.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/comma10k"))
    parser.add_argument("--conditions", nargs="+", default=["normal", "night", "rain"])
    parser.add_argument("--output-json", type=Path, default=Path("outputs/eval_report.json"))
    args = parser.parse_args()

    pairs = discover_local_pairs(args.data_dir)
    if not pairs:
        raise SystemExit(f"No data found in {args.data_dir}")
    _, val_pairs = split_train_val(pairs)

    predictor = AutopilotPredictor(args.checkpoint)
    results = {}
    for cond in args.conditions:
        results[cond] = evaluate_condition(predictor, val_pairs, cond)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved evaluation report -> {args.output_json}")


if __name__ == "__main__":
    main()
