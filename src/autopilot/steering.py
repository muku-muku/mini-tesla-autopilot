"""Derive a smoothed steering signal and HUD trajectory overlay from road segmentation masks."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class SteeringEstimate:
    """Steering output computed from predicted drivable road geometry."""

    normalized_steer: float   # -1.0 (hard left) to +1.0 (hard right)
    angle_degrees: float      # -30.0 to +30.0 virtual steering angle
    confidence: float         # 0.0 to 1.0 based on road pixel coverage in ROI
    waypoints_xy: List[Tuple[int, int]]


class SteeringEstimator:
    """Estimates lane-centering steering command from semantic segmentation masks."""

    def __init__(
        self,
        max_angle_deg: float = 30.0,
        ema_alpha: float = 0.35,
    ) -> None:
        self.max_angle_deg = max_angle_deg
        self.ema_alpha = ema_alpha
        self._smoothed_steer: float = 0.0
        self._has_state: bool = False

    def reset(self) -> None:
        self._smoothed_steer = 0.0
        self._has_state = False

    def estimate(self, class_mask: np.ndarray, smooth: bool = True) -> SteeringEstimate:
        """Compute steering command from an HxW class-ID segmentation mask.

        Uses multi-horizon centroids of drivable pixels (`road=0` + `lane_markings=1`)
        across near, mid, and far lookahead bands below the horizon.
        """
        h, w = class_mask.shape
        drivable = (class_mask == 0) | (class_mask == 1)

        # Lookahead horizontal bands (fraction of image height) with weights
        bands = (
            (0.74, 0.86, 0.25),  # near
            (0.62, 0.74, 0.45),  # mid (primary control horizon)
            (0.50, 0.62, 0.30),  # far
        )

        weighted_offset = 0.0
        total_weight = 0.0
        waypoints: List[Tuple[int, int]] = [(w // 2, int(h * 0.92))]
        road_pixels_total = 0
        roi_pixels_total = 0

        for y0_frac, y1_frac, weight in bands:
            y0, y1 = int(h * y0_frac), int(h * y1_frac)
            band = drivable[y0:y1, :]
            roi_pixels_total += band.size
            ys, xs = np.where(band)
            if xs.size < max(50, int(band.size * 0.04)):
                continue
            road_pixels_total += xs.size
            cx = float(np.mean(xs))
            cy = (y0 + y1) // 2
            waypoints.append((int(round(cx)), cy))

            # Normalize lateral offset relative to camera center
            offset = (cx - (w * 0.5)) / (w * 0.5)
            weighted_offset += weight * offset
            total_weight += weight

        confidence = float(np.clip(road_pixels_total / max(1, roi_pixels_total * 0.35), 0.0, 1.0))

        if total_weight > 0:
            raw_steer = float(np.clip(weighted_offset / total_weight * 1.6, -1.0, 1.0))
        else:
            raw_steer = 0.0

        if smooth and self._has_state:
            steer = self.ema_alpha * raw_steer + (1.0 - self.ema_alpha) * self._smoothed_steer
        else:
            steer = raw_steer

        if smooth:
            self._smoothed_steer = steer
            self._has_state = True

        angle_deg = steer * self.max_angle_deg
        return SteeringEstimate(
            normalized_steer=float(steer),
            angle_degrees=float(angle_deg),
            confidence=confidence,
            waypoints_xy=waypoints,
        )


def draw_autopilot_hud(
    frame_rgb: np.ndarray,
    steer: SteeringEstimate,
    fps: float | None = None,
    weather_tag: str | None = None,
) -> np.ndarray:
    """Render path trajectory arc, steering dial, and telemetry HUD onto an RGB frame."""
    out = frame_rgb.copy()
    h, w = out.shape[:2]

    # 1. Draw predicted driving trajectory waypoints & smooth polyline
    if len(steer.waypoints_xy) >= 2:
        pts = np.array(steer.waypoints_xy, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts], isClosed=False, color=(56, 189, 248), thickness=3, lineType=cv2.LINE_AA)
        for pt in steer.waypoints_xy[1:]:
            cv2.circle(out, pt, 5, (250, 204, 21), -1, lineType=cv2.LINE_AA)

    # 2. Semi-transparent top telemetry bar
    overlay = out.copy()
    bar_h = max(44, int(h * 0.11))
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)

    direction = "STRAIGHT"
    if steer.angle_degrees < -2.5:
        direction = "LEFT"
    elif steer.angle_degrees > 2.5:
        direction = "RIGHT"

    steer_text = f"STEER: {steer.angle_degrees:+.1f} deg ({direction})  |  CONF: {steer.confidence * 100:.0f}%"
    if fps is not None:
        steer_text += f"  |  {fps:.1f} FPS"
    if weather_tag:
        steer_text += f"  |  {weather_tag.upper()}"

    font_scale = max(0.45, min(0.75, w / 900.0))
    cv2.putText(
        out,
        steer_text,
        (14, int(bar_h * 0.62)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )

    # 3. Steering wheel dial indicator in top-right
    radius = max(14, int(bar_h * 0.34))
    cx = w - radius - 16
    cy = bar_h // 2
    cv2.circle(out, (cx, cy), radius, (148, 163, 184), 2, lineType=cv2.LINE_AA)
    rad = math.radians(steer.angle_degrees * 2.2 - 90.0)
    px = int(cx + radius * 0.85 * math.cos(rad))
    py = int(cy + radius * 0.85 * math.sin(rad))
    cv2.line(out, (cx, cy), (px, py), (16, 185, 129), 3, lineType=cv2.LINE_AA)
    cv2.circle(out, (cx, cy), 3, (248, 250, 252), -1, lineType=cv2.LINE_AA)

    return out
