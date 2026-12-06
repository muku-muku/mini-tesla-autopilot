"""Mini Tesla Autopilot — Road-scene semantic segmentation & perception pipeline."""

from autopilot.classes import (
    CLASS_NAMES,
    IGNORE_INDEX,
    NUM_CLASSES,
    COMMA10K_PALETTE,
    OVERLAY_PALETTE,
    class_id_to_overlay_rgb,
    overlay_mask_on_frame,
    rgb_mask_to_class_id,
)

__all__ = [
    "CLASS_NAMES",
    "IGNORE_INDEX",
    "NUM_CLASSES",
    "COMMA10K_PALETTE",
    "OVERLAY_PALETTE",
    "class_id_to_overlay_rgb",
    "overlay_mask_on_frame",
    "rgb_mask_to_class_id",
]
