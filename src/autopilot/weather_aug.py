"""Adverse weather & lighting stress-test transforms (night and rain) for robustness testing."""

from __future__ import annotations

import cv2
import numpy as np


def apply_night_condition(frame_rgb: np.ndarray, darkness: float = 0.38) -> np.ndarray:
    """Simulate nighttime driving: gamma darkening, cool ambient tint, and sensor noise."""
    img = frame_rgb.astype(np.float32) / 255.0
    # Non-linear gamma darkening preserves bright headlights/taillights better than linear scaling
    dark = np.power(np.clip(img, 0.0, 1.0), 1.85) * darkness + img * 0.14
    # Cool moonlight / streetlamp shift (slightly higher blue, lower red)
    tint = np.array([0.85, 0.92, 1.15], dtype=np.float32)
    dark = dark * tint

    # Subtle headlight illumination cone in lower-center road area
    h, w = frame_rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cone_x = (xx - w * 0.5) / (w * 0.38)
    cone_y = (yy - h * 0.88) / (h * 0.45)
    cone = np.exp(-(cone_x * cone_x + cone_y * cone_y * 1.4)) * (yy > h * 0.42)
    dark += cone[..., None] * 0.24

    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.015, size=dark.shape).astype(np.float32)
    out = np.clip((dark + noise) * 255.0, 0, 255).astype(np.uint8)
    return out


def apply_rain_condition(
    frame_rgb: np.ndarray,
    intensity: float = 0.65,
    seed: int = 13,
) -> np.ndarray:
    """Simulate rainy dashcam visibility: atmospheric haze + directional rain streaks."""
    img = frame_rgb.astype(np.float32)
    # Slight windshield haze & contrast compression
    haze_color = np.array([155.0, 165.0, 178.0], dtype=np.float32)
    img = img * (1.0 - 0.22 * intensity) + haze_color * (0.22 * intensity)
    img = cv2.GaussianBlur(img.astype(np.uint8), (3, 3), 0).astype(np.float32)

    # Render angled rain streaks
    h, w = frame_rgb.shape[:2]
    rain_layer = np.zeros((h, w, 3), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    n_drops = int(320 * intensity * (w * h) / (384 * 288))
    n_drops = max(80, min(n_drops, 1200))

    xs = rng.integers(0, w, size=n_drops)
    ys = rng.integers(0, h, size=n_drops)
    lengths = rng.integers(10, 24, size=n_drops)
    slant = rng.integers(-4, -1, size=n_drops)

    for x0, y0, length, dx in zip(xs, ys, lengths, slant):
        cv2.line(
            rain_layer,
            (int(x0), int(y0)),
            (int(x0 + dx), int(y0 + length)),
            (215, 225, 235),
            1,
            cv2.LINE_AA,
        )

    rain_layer = cv2.GaussianBlur(rain_layer, (3, 3), 0)
    out = np.clip(img + rain_layer.astype(np.float32) * (0.38 * intensity), 0, 255).astype(np.uint8)
    return out


def apply_weather(frame_rgb: np.ndarray, condition: str) -> np.ndarray:
    """Dispatch weather stress-test ('normal', 'night', 'rain')."""
    cond = condition.lower().strip()
    if cond in ("normal", "clear", "none", ""):
        return frame_rgb
    if cond == "night":
        return apply_night_condition(frame_rgb)
    if cond == "rain":
        return apply_rain_condition(frame_rgb)
    raise ValueError(f"Unknown weather condition '{condition}'. Use 'normal', 'night', or 'rain'.")
