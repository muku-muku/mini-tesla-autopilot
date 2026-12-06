"""Confusion-matrix based IoU and pixel accuracy evaluation for semantic segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from autopilot.classes import CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES


@dataclass
class EvaluationReport:
    """Per-class and aggregate segmentation metrics."""

    mean_iou: float
    pixel_accuracy: float
    per_class_iou: Dict[str, float]
    per_class_pixels: Dict[str, int]


class SegmentationEvaluator:
    """Accumulates global confusion matrix across batches for exact dataset-wide IoU."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        ignore_index: int = IGNORE_INDEX,
        class_names: Optional[tuple[str, ...]] = None,
    ) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = class_names or CLASS_NAMES
        self.confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self) -> None:
        self.confusion_matrix.fill(0)

    def update(self, preds: np.ndarray, targets: np.ndarray) -> None:
        """Update confusion matrix with integer prediction and target masks."""
        pred_flat = preds.reshape(-1)
        targ_flat = targets.reshape(-1)

        valid = (targ_flat != self.ignore_index) & (targ_flat >= 0) & (targ_flat < self.num_classes)
        pred_v = pred_flat[valid]
        targ_v = targ_flat[valid]
        if pred_v.size == 0:
            return

        indices = targ_v.astype(np.int64) * self.num_classes + pred_v.astype(np.int64)
        counts = np.bincount(indices, minlength=self.num_classes * self.num_classes)
        self.confusion_matrix += counts.reshape(self.num_classes, self.num_classes)

    def compute(self) -> EvaluationReport:
        """Compute per-class IoU, mean IoU, and pixel accuracy from confusion matrix."""
        cm = self.confusion_matrix.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        denom = tp + fp + fn

        per_class_iou: Dict[str, float] = {}
        valid_ious = []
        per_class_pixels: Dict[str, int] = {}

        for idx, name in enumerate(self.class_names):
            gt_count = int(cm.sum(axis=1)[idx])
            per_class_pixels[name] = gt_count
            if denom[idx] > 0:
                iou = float(tp[idx] / denom[idx])
                per_class_iou[name] = iou
                if gt_count > 0:
                    valid_ious.append(iou)
            else:
                per_class_iou[name] = float("nan")

        total = cm.sum()
        pixel_acc = float(tp.sum() / total) if total > 0 else 0.0
        mean_iou = float(np.mean(valid_ious)) if valid_ious else 0.0

        return EvaluationReport(
            mean_iou=mean_iou,
            pixel_accuracy=pixel_acc,
            per_class_iou=per_class_iou,
            per_class_pixels=per_class_pixels,
        )


def format_report(report: EvaluationReport, title: str = "Segmentation Evaluation") -> str:
    """Format an EvaluationReport as a readable multi-line summary."""
    lines = [
        f"=== {title} ===",
        f"Mean IoU (mIoU): {report.mean_iou * 100:.2f}% | Pixel Accuracy: {report.pixel_accuracy * 100:.2f}%",
        "-" * 52,
    ]
    for name, iou in report.per_class_iou.items():
        px = report.per_class_pixels.get(name, 0)
        iou_str = f"{iou * 100:6.2f}%" if not np.isnan(iou) else "   N/A"
        lines.append(f"  {name:<16s} IoU: {iou_str}   (gt pixels: {px:,})")
    return "\n".join(lines)
