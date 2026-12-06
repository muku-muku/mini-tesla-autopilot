"""Single-frame and dashcam video inference pipeline with overlay and steering HUD."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from autopilot.classes import CLASS_LABELS, NUM_CLASSES, overlay_mask_on_frame
from autopilot.dataset import IMAGENET_MEAN, IMAGENET_STD, preprocess_image
from autopilot.model import ModelConfig, load_checkpoint, select_device
from autopilot.steering import SteeringEstimate, SteeringEstimator, draw_autopilot_hud
from autopilot.weather_aug import apply_weather


@dataclass
class VideoInferenceStats:
    """Telemetry summary returned after processing a dashcam video."""

    input_path: str
    output_path: str
    frames_processed: int
    total_seconds: float
    avg_fps: float
    inference_only_fps: float
    mean_confidence: float
    min_steer_deg: float
    max_steer_deg: float


class AutopilotPredictor:
    """Runs road-scene segmentation and steering estimation on frames or videos."""

    def __init__(
        self,
        model_path: str | Path,
        device: Optional[str] = "auto",
        input_size_hw: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.is_onnx = self.model_path.suffix.lower() == ".onnx"
        self.steering = SteeringEstimator()

        if self.is_onnx:
            import onnxruntime as ort

            providers = ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(str(self.model_path), providers=providers)
            in_shape = self.session.get_inputs()[0].shape
            h = input_size_hw[0] if input_size_hw else (int(in_shape[2]) if isinstance(in_shape[2], int) else 288)
            w = input_size_hw[1] if input_size_hw else (int(in_shape[3]) if isinstance(in_shape[3], int) else 384)
            self.input_hw = (h, w)
            self.device = torch.device("cpu")
            self.model = None
            self.cfg = ModelConfig(image_height=h, image_width=w)
            self.ckpt_metrics: Dict = {}
        else:
            self.device = select_device(device)
            self.model, self.cfg, self.ckpt_metrics = load_checkpoint(self.model_path, self.device)
            self.input_hw = input_size_hw or (self.cfg.image_height, self.cfg.image_width)
            self.session = None

    def predict_mask(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Predict an HxW uint8 semantic class mask matching `frame_rgb` dimensions."""
        orig_h, orig_w = frame_rgb.shape[:2]

        if self.is_onnx:
            h, w = self.input_hw
            resized = cv2.resize(frame_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
            norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            inp = np.transpose(norm, (2, 0, 1))[None, ...]
            logits = self.session.run(None, {self.session.get_inputs()[0].name: inp})[0]
            pred_small = np.argmax(logits[0], axis=0).astype(np.uint8)
        else:
            tensor = preprocess_image(frame_rgb, self.input_hw).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                logits = self.model(tensor)
                pred_small = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)

        if pred_small.shape != (orig_h, orig_w):
            return cv2.resize(pred_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        return pred_small

    def predict_frame(
        self,
        frame_rgb: np.ndarray,
        weather: str = "normal",
        alpha: float = 0.48,
        draw_hud: bool = True,
        smooth_steering: bool = False,
        fps: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, SteeringEstimate]:
        """Run weather transform (optional) -> segmentation -> overlay -> steering HUD."""
        conditioned = apply_weather(frame_rgb, weather)
        class_mask = self.predict_mask(conditioned)
        annotated = overlay_mask_on_frame(conditioned, class_mask, alpha=alpha)
        steer = self.steering.estimate(class_mask, smooth=smooth_steering)

        if draw_hud:
            tag = weather if weather not in ("normal", "clear", "") else None
            annotated = draw_autopilot_hud(annotated, steer, fps=fps, weather_tag=tag)

        return annotated, class_mask, steer

    def class_coverage(self, class_mask: np.ndarray) -> Dict[str, float]:
        """Compute percentage of frame pixels assigned to each semantic class."""
        total = max(1, class_mask.size)
        return {
            CLASS_LABELS[idx]: round(float(np.sum(class_mask == idx) / total * 100.0), 2)
            for idx in range(NUM_CLASSES)
        }

    def process_video(
        self,
        input_video: str | Path,
        output_video: str | Path,
        weather: str = "normal",
        alpha: float = 0.48,
        max_frames: Optional[int] = None,
    ) -> VideoInferenceStats:
        """Process a dashcam/phone video frame-by-frame and write an annotated MP4."""
        in_path = Path(input_video)
        out_path = Path(output_video)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open input video: {in_path}")

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or src_fps <= 1.0 or src_fps > 120.0:
            src_fps = 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = None
        for fourcc_str in ("avc1", "mp4v"):
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            candidate = cv2.VideoWriter(str(out_path), fourcc, src_fps, (width, height))
            if candidate.isOpened():
                writer = candidate
                break
        if writer is None:
            cap.release()
            raise RuntimeError(f"Could not initialize VideoWriter for: {out_path}")

        self.steering.reset()
        frames_done = 0
        infer_time_acc = 0.0
        confidences: List[float] = []
        angles: List[float] = []

        t_start = time.perf_counter()
        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if max_frames is not None and frames_done >= max_frames:
                    break

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                t0 = time.perf_counter()
                conditioned = apply_weather(frame_rgb, weather)
                class_mask = self.predict_mask(conditioned)
                t1 = time.perf_counter()

                infer_time_acc += (t1 - t0)
                inst_fps = 1.0 / max(1e-5, t1 - t0)

                annotated = overlay_mask_on_frame(conditioned, class_mask, alpha=alpha)
                steer = self.steering.estimate(class_mask, smooth=True)
                tag = weather if weather not in ("normal", "clear", "") else None
                annotated = draw_autopilot_hud(annotated, steer, fps=inst_fps, weather_tag=tag)

                writer.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
                frames_done += 1
                confidences.append(steer.confidence)
                angles.append(steer.angle_degrees)
        finally:
            cap.release()
            writer.release()

        total_sec = max(1e-5, time.perf_counter() - t_start)
        return VideoInferenceStats(
            input_path=str(in_path),
            output_path=str(out_path),
            frames_processed=frames_done,
            total_seconds=round(total_sec, 3),
            avg_fps=round(frames_done / total_sec, 2),
            inference_only_fps=round(frames_done / max(1e-5, infer_time_acc), 2),
            mean_confidence=round(float(np.mean(confidences)) if confidences else 0.0, 3),
            min_steer_deg=round(float(np.min(angles)) if angles else 0.0, 2),
            max_steer_deg=round(float(np.max(angles)) if angles else 0.0, 2),
        )


def build_sample_dashcam_video(
    image_paths: List[Path],
    output_path: str | Path,
    fps: int = 12,
    frames_per_clip: int = 18,
    size_wh: Tuple[int, int] = (576, 432),
) -> Path:
    """Synthesize a smooth forward-zooming dashcam test MP4 from real comma10k frames."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w_out, h_out = size_wh

    writer = None
    for fourcc_str in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        cand = cv2.VideoWriter(str(out), fourcc, float(fps), (w_out, h_out))
        if cand.isOpened():
            writer = cand
            break
    if writer is None:
        raise RuntimeError(f"Failed to create sample video writer at {out}")

    try:
        for img_path in image_paths:
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            # Smooth progressive forward zoom mimicking car motion along the road
            for i in range(frames_per_clip):
                t = i / max(1, frames_per_clip - 1)
                zoom = 1.0 + 0.14 * t
                cw, ch = int(w / zoom), int(h / zoom)
                x0 = (w - cw) // 2
                y0 = int((h - ch) * 0.55)
                crop = img[y0 : y0 + ch, x0 : x0 + cw]
                frame = cv2.resize(crop, (w_out, h_out), interpolation=cv2.INTER_LINEAR)
                writer.write(frame)
    finally:
        writer.release()

    return out
