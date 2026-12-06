"""Semantic class definitions and fast vectorized RGB <-> class ID conversions for comma10k."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class SemanticClass:
    """Metadata for a single comma10k semantic segmentation class."""

    id: int
    name: str
    label: str
    comma_rgb: Tuple[int, int, int]
    overlay_rgb: Tuple[int, int, int]


SEMANTIC_CLASSES: Tuple[SemanticClass, ...] = (
    SemanticClass(
        id=0,
        name="road",
        label="Road",
        comma_rgb=(64, 32, 32),       # #402020
        overlay_rgb=(16, 185, 129),   # Emerald green
    ),
    SemanticClass(
        id=1,
        name="lane_markings",
        label="Lane Markings",
        comma_rgb=(255, 0, 0),        # #ff0000
        overlay_rgb=(250, 204, 21),   # Bright amber/yellow
    ),
    SemanticClass(
        id=2,
        name="undrivable",
        label="Undrivable",
        comma_rgb=(128, 128, 96),     # #808060
        overlay_rgb=(51, 65, 85),     # Slate background
    ),
    SemanticClass(
        id=3,
        name="movable",
        label="Cars / Movable",
        comma_rgb=(0, 255, 102),      # #00ff66
        overlay_rgb=(56, 189, 248),   # Sky cyan for vehicles/pedestrians
    ),
    SemanticClass(
        id=4,
        name="my_car",
        label="Ego Vehicle",
        comma_rgb=(204, 0, 255),      # #cc00ff
        overlay_rgb=(244, 63, 94),    # Rose/magenta hood & dash
    ),
)

IGNORE_INDEX = 255
NUM_CLASSES = len(SEMANTIC_CLASSES)
CLASS_NAMES: Tuple[str, ...] = tuple(c.name for c in SEMANTIC_CLASSES)
CLASS_LABELS: Tuple[str, ...] = tuple(c.label for c in SEMANTIC_CLASSES)

COMMA10K_PALETTE = np.array([c.comma_rgb for c in SEMANTIC_CLASSES], dtype=np.uint8)
OVERLAY_PALETTE = np.array([c.overlay_rgb for c in SEMANTIC_CLASSES], dtype=np.uint8)

# Optional 6th comma10k interior label (#00ccff -> movable in my car) mapped to my_car
_EXTRA_RGB_TO_ID: Dict[int, int] = {
    (0 << 16) | (204 << 8) | 255: 4,
}


def _pack_rgb(rgb: np.ndarray) -> np.ndarray:
    """Pack (..., 3) uint8 RGB array into 24-bit integer codes."""
    arr = rgb.astype(np.int32)
    return (arr[..., 0] << 16) | (arr[..., 1] << 8) | arr[..., 2]


_EXACT_CODE_TO_ID: Dict[int, int] = {
    int((c.comma_rgb[0] << 16) | (c.comma_rgb[1] << 8) | c.comma_rgb[2]): c.id
    for c in SEMANTIC_CLASSES
}
_EXACT_CODE_TO_ID.update(_EXTRA_RGB_TO_ID)


def rgb_mask_to_class_id(
    mask_rgb: np.ndarray,
    nearest_fallback: bool = True,
) -> np.ndarray:
    """Convert an HxWx3 RGB comma10k mask into an HxW uint8 class-ID tensor.

    Exact comma10k PNG hex codes are mapped in O(H*W) via packed 24-bit codes.
    Any unrecognized pixels are either snapped to the nearest class color
    (when ``nearest_fallback=True``) or assigned ``IGNORE_INDEX`` (255).
    """
    if mask_rgb.ndim != 3 or mask_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB mask, got shape {mask_rgb.shape}")

    packed = _pack_rgb(mask_rgb)
    class_mask = np.full(packed.shape, IGNORE_INDEX, dtype=np.uint8)
    matched = np.zeros(packed.shape, dtype=bool)

    for code, cls_id in _EXACT_CODE_TO_ID.items():
        hits = packed == code
        if np.any(hits):
            class_mask[hits] = cls_id
            matched |= hits

    if nearest_fallback and not np.all(matched):
        unmatched_rgb = mask_rgb[~matched].astype(np.int32)
        palette = COMMA10K_PALETTE.astype(np.int32)
        # Compute squared Euclidean distance to the 5 class RGB colors
        diffs = unmatched_rgb[:, None, :] - palette[None, :, :]
        dists = np.sum(diffs * diffs, axis=-1)
        class_mask[~matched] = np.argmin(dists, axis=-1).astype(np.uint8)

    return class_mask


def class_id_to_overlay_rgb(class_mask: np.ndarray) -> np.ndarray:
    """Convert an HxW integer class-ID mask into a vivid HxWx3 RGB visualization."""
    if class_mask.ndim != 2:
        raise ValueError(f"Expected 2D HxW mask, got shape {class_mask.shape}")
    out = np.zeros((*class_mask.shape, 3), dtype=np.uint8)
    valid = class_mask < NUM_CLASSES
    out[valid] = OVERLAY_PALETTE[class_mask[valid]]
    return out


def overlay_mask_on_frame(
    frame_rgb: np.ndarray,
    class_mask: np.ndarray,
    alpha: float = 0.48,
    dim_undrivable: bool = True,
) -> np.ndarray:
    """Blend semantic segmentation colors onto an RGB frame.

    Road, lane markings, and movable vehicles receive vivid translucent overlays;
    undrivable background can stay subtle so the original scene stays crisp.
    """
    if frame_rgb.shape[:2] != class_mask.shape:
        class_mask = cv2.resize(
            class_mask.astype(np.uint8),
            (frame_rgb.shape[1], frame_rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    color_mask = class_id_to_overlay_rgb(class_mask)
    blended = frame_rgb.copy()

    if dim_undrivable:
        active = (class_mask != 2) & (class_mask < NUM_CLASSES)
        undrivable = class_mask == 2
        if np.any(active):
            blended[active] = (
                (1.0 - alpha) * frame_rgb[active] + alpha * color_mask[active]
            ).astype(np.uint8)
        if np.any(undrivable):
            blended[undrivable] = (
                0.85 * frame_rgb[undrivable] + 0.15 * color_mask[undrivable]
            ).astype(np.uint8)
    else:
        valid = class_mask < NUM_CLASSES
        blended[valid] = (
            (1.0 - alpha) * frame_rgb[valid] + alpha * color_mask[valid]
        ).astype(np.uint8)

    return blended
