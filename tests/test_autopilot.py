"""Unit tests for comma10k class mapping, IoU metrics, steering, weather, and model export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from autopilot.classes import (
    COMMA10K_PALETTE,
    NUM_CLASSES,
    class_id_to_overlay_rgb,
    overlay_mask_on_frame,
    rgb_mask_to_class_id,
)
from autopilot.metrics import SegmentationEvaluator
from autopilot.model import ModelConfig, build_segmentation_model, export_to_onnx, load_checkpoint, save_checkpoint
from autopilot.steering import SteeringEstimator, draw_autopilot_hud
from autopilot.weather_aug import apply_weather


def test_rgb_mask_exact_roundtrip() -> None:
    mask_rgb = np.zeros((5, 6, 3), dtype=np.uint8)
    for cls_id in range(NUM_CLASSES):
        mask_rgb[cls_id, :, :] = COMMA10K_PALETTE[cls_id]

    class_ids = rgb_mask_to_class_id(mask_rgb, nearest_fallback=False)
    for cls_id in range(NUM_CLASSES):
        assert np.all(class_ids[cls_id, :] == cls_id)

    overlay = class_id_to_overlay_rgb(class_ids)
    assert overlay.shape == (5, 6, 3)


def test_overlay_preserves_frame_shape() -> None:
    frame = np.full((64, 96, 3), 120, dtype=np.uint8)
    mask = np.zeros((64, 96), dtype=np.uint8)
    mask[:20, :] = 2  # undrivable
    out = overlay_mask_on_frame(frame, mask)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8


def test_iou_evaluator_exact_math() -> None:
    ev = SegmentationEvaluator(num_classes=5)
    gt = np.array([[0, 0, 1], [2, 3, 4]], dtype=np.uint8)
    pred = np.array([[0, 1, 1], [2, 3, 4]], dtype=np.uint8)
    ev.update(pred, gt)
    rep = ev.compute()

    # Class 0: TP=1, FP=0, FN=1 => IoU=0.5
    # Class 1: TP=1, FP=1, FN=0 => IoU=0.5
    # Classes 2,3,4: IoU=1.0
    assert abs(rep.per_class_iou["road"] - 0.5) < 1e-6
    assert abs(rep.per_class_iou["lane_markings"] - 0.5) < 1e-6
    assert abs(rep.per_class_iou["undrivable"] - 1.0) < 1e-6
    assert abs(rep.mean_iou - 0.8) < 1e-6
    assert abs(rep.pixel_accuracy - (5.0 / 6.0)) < 1e-6


def test_steering_estimator_turns_toward_road_center() -> None:
    est = SteeringEstimator()
    # Road shifted strongly to the right half of frame -> positive steering angle
    mask_right = np.full((100, 100), 2, dtype=np.uint8)
    mask_right[50:90, 60:95] = 0
    right_cmd = est.estimate(mask_right, smooth=False)
    assert right_cmd.angle_degrees > 2.0
    assert right_cmd.confidence > 0.2

    # Road shifted to the left half -> negative steering angle
    mask_left = np.full((100, 100), 2, dtype=np.uint8)
    mask_left[50:90, 5:40] = 0
    left_cmd = est.estimate(mask_left, smooth=False)
    assert left_cmd.angle_degrees < -2.0

    hud = draw_autopilot_hud(np.zeros((100, 100, 3), dtype=np.uint8), left_cmd, fps=30.0)
    assert hud.shape == (100, 100, 3)


def test_weather_transforms() -> None:
    frame = np.full((120, 160, 3), 180, dtype=np.uint8)
    night = apply_weather(frame, "night")
    rain = apply_weather(frame, "rain")
    assert night.shape == frame.shape and float(night.mean()) < float(frame.mean())
    assert rain.shape == frame.shape and rain.dtype == np.uint8


def test_model_save_load_and_onnx_export(tmp_path: Path) -> None:
    cfg = ModelConfig(
        arch="Unet",
        encoder_name="mobilenet_v2",
        encoder_weights=None,
        image_height=64,
        image_width=64,
    )
    model = build_segmentation_model(cfg)
    x = torch.randn(1, 3, 64, 64)
    y = model(x)
    assert y.shape == (1, NUM_CLASSES, 64, 64)

    ckpt_path = save_checkpoint(tmp_path / "test.pt", model, cfg, metrics={"val_mean_iou": 0.5})
    reloaded, rcfg, metrics = load_checkpoint(ckpt_path, torch.device("cpu"))
    assert rcfg.encoder_name == "mobilenet_v2"
    assert metrics["val_mean_iou"] == 0.5
    assert reloaded(x).shape == (1, NUM_CLASSES, 64, 64)

    onnx_path = export_to_onnx(reloaded, rcfg, tmp_path / "test.onnx")
    assert onnx_path.exists() and onnx_path.stat().st_size > 0
