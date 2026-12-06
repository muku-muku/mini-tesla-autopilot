"""Interactive Gradio web app for Mini Tesla Autopilot (local & Hugging Face Spaces ready)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from autopilot.inference import AutopilotPredictor  # noqa: E402
from autopilot.model import ModelConfig, build_segmentation_model, save_checkpoint  # noqa: E402


def _resolve_checkpoint() -> Path:
    candidates = [
        ROOT / "models" / "autopilot_mobilenetv2.pt",
        ROOT / "outputs" / "best_model.pt",
        ROOT / "models" / "autopilot_mobilenetv2.onnx",
    ]
    for path in candidates:
        if path.exists():
            return path
    # Fallback safeguard so UI boots even before training
    fallback = ROOT / "outputs" / "untrained_fallback.pt"
    cfg = ModelConfig()
    model = build_segmentation_model(cfg)
    save_checkpoint(fallback, model, cfg, metrics={"note": "untrained fallback"})
    return fallback


CKPT_PATH = _resolve_checkpoint()
PREDICTOR = AutopilotPredictor(CKPT_PATH)


def _load_metrics_markdown() -> str:
    eval_candidates = [ROOT / "assets" / "eval_report.json", ROOT / "outputs" / "eval_report.json"]
    bench_candidates = [ROOT / "assets" / "benchmark_results.json", ROOT / "outputs" / "benchmark_results.json"]

    sections: List[str] = []
    for p in eval_candidates:
        if p.exists():
            data = json.loads(p.read_text())
            lines = [
                "### Validation IoU Across Conditions",
                "| Condition | Mean IoU | Pixel Acc | Road IoU | Lane IoU | Cars/Movable IoU |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for cond, vals in data.items():
                pci = vals.get("per_class_iou", {})
                def fmt(x):
                    return f"{x * 100:.1f}%" if isinstance(x, (int, float)) else "N/A"
                lines.append(
                    f"| {cond.title()} | {fmt(vals.get('mean_iou'))} | {fmt(vals.get('pixel_accuracy'))} | "
                    f"{fmt(pci.get('road'))} | {fmt(pci.get('lane_markings'))} | {fmt(pci.get('movable'))} |"
                )
            sections.append("\n".join(lines))
            break

    for p in bench_candidates:
        if p.exists():
            rows = json.loads(p.read_text())
            lines = [
                "### Inference FPS Optimization Benchmark",
                "| Runtime Configuration | Input Size | Latency (ms) | Throughput (FPS) | Speedup |",
                "|---|---|---:|---:|---:|",
            ]
            for r in rows:
                lines.append(
                    f"| {r['variant']} | {r['input_size']} | {r['mean_latency_ms']:.2f} | "
                    f"{r['fps']:.1f} | {r['speedup_vs_baseline']:.2f}x |"
                )
            sections.append("\n".join(lines))
            break

    if not sections:
        return "Run `scripts/evaluate.py` and `scripts/benchmark_fps.py` to populate live metrics."
    return "\n\n".join(sections)


def infer_image(
    image_rgb: Optional[np.ndarray],
    weather: str,
    overlay_alpha: float,
    show_hud: bool,
) -> Tuple[Optional[np.ndarray], str]:
    if image_rgb is None:
        return None, "Upload a dashcam photo or select a sample frame below."

    t0 = time.perf_counter()
    annotated, class_mask, steer = PREDICTOR.predict_frame(
        image_rgb,
        weather=weather,
        alpha=overlay_alpha,
        draw_hud=show_hud,
        smooth_steering=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    fps = 1000.0 / max(1e-3, elapsed_ms)

    if show_hud:
        # Refresh HUD with single-frame FPS
        annotated, _, _ = PREDICTOR.predict_frame(
            image_rgb,
            weather=weather,
            alpha=overlay_alpha,
            draw_hud=True,
            smooth_steering=False,
            fps=fps,
        )

    cov = PREDICTOR.class_coverage(class_mask)
    direction = "Straight"
    if steer.angle_degrees < -2.5:
        direction = "Turn Left"
    elif steer.angle_degrees > 2.5:
        direction = "Turn Right"

    summary = (
        f"**Steering Estimate:** `{steer.angle_degrees:+.1f}°` ({direction}) · "
        f"**Confidence:** `{steer.confidence * 100:.0f}%` · "
        f"**Inference:** `{elapsed_ms:.1f} ms` (`{fps:.1f} FPS`)\n\n"
        f"**Pixel Coverage:** Road `{cov['Road']}%` · Lane Markings `{cov['Lane Markings']}%` · "
        f"Cars/Movable `{cov['Cars / Movable']}%` · Undrivable `{cov['Undrivable']}%` · "
        f"Ego Vehicle `{cov['Ego Vehicle']}%`"
    )
    return annotated, summary


def infer_video(
    video_path: Optional[str],
    weather: str,
    overlay_alpha: float,
    max_frames: int,
) -> Tuple[Optional[str], str]:
    if not video_path:
        return None, "Upload an MP4/MOV dashcam video or click the sample video below."

    tmp_out = Path(tempfile.mkdtemp()) / "autopilot_output.mp4"
    stats = PREDICTOR.process_video(
        input_video=video_path,
        output_video=tmp_out,
        weather=weather,
        alpha=overlay_alpha,
        max_frames=int(max_frames) if max_frames > 0 else None,
    )
    summary = (
        f"**Frames Processed:** `{stats.frames_processed}` · "
        f"**End-to-End FPS:** `{stats.avg_fps}` · "
        f"**Model-Only FPS:** `{stats.inference_only_fps}`\n\n"
        f"**Steering Range:** `{stats.min_steer_deg:+.1f}°` to `{stats.max_steer_deg:+.1f}°` · "
        f"**Mean Road Confidence:** `{stats.mean_confidence * 100:.0f}%`"
    )
    return str(tmp_out), summary


SAMPLE_IMAGES = sorted([str(p) for p in (ROOT / "assets" / "samples").glob("*.png")])
SAMPLE_VIDEO = ROOT / "assets" / "sample_dashcam_input.mp4"

with gr.Blocks(title="Mini Tesla Autopilot — Road Segmentation & Steering", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # Mini Tesla Autopilot — Semantic Road Segmentation & Steering HUD
        Trained on **comma.ai's `comma10k`** dashcam dataset using **`segmentation_models.pytorch`** (MobileNetV2 U-Net).
        Upload any driving photo or dashcam video to segment **Road**, **Lane Markings**, **Cars/Movable**, **Undrivable**, and **Ego Vehicle**,
        estimate a **lane-centering steering signal**, and stress-test under **Night** and **Rain** conditions.
        """
    )

    with gr.Tab("Image Segmentation & Steering"):
        with gr.Row():
            with gr.Column(scale=1):
                in_img = gr.Image(type="numpy", label="Upload Dashcam / Road Photo")
                weather_img = gr.Radio(
                    ["normal", "night", "rain"],
                    value="normal",
                    label="Adverse Weather Stress Test",
                )
                alpha_img = gr.Slider(0.15, 0.85, value=0.48, step=0.05, label="Mask Overlay Opacity")
                hud_chk = gr.Checkbox(value=True, label="Render Autopilot Steering HUD")
                run_img_btn = gr.Button("Segment Frame", variant="primary")
            with gr.Column(scale=1):
                out_img = gr.Image(type="numpy", label="Segmented Output + Steering HUD")
                out_img_md = gr.Markdown()

        run_img_btn.click(
            fn=infer_image,
            inputs=[in_img, weather_img, alpha_img, hud_chk],
            outputs=[out_img, out_img_md],
        )
        if SAMPLE_IMAGES:
            gr.Examples(
                examples=[[p, "normal", 0.48, True] for p in SAMPLE_IMAGES[:4]],
                inputs=[in_img, weather_img, alpha_img, hud_chk],
            )

    with gr.Tab("Dashcam Video Upload"):
        with gr.Row():
            with gr.Column(scale=1):
                in_vid = gr.Video(label="Upload Dashcam or Phone Video (.mp4 / .mov)")
                weather_vid = gr.Radio(
                    ["normal", "night", "rain"],
                    value="normal",
                    label="Weather Condition",
                )
                alpha_vid = gr.Slider(0.15, 0.85, value=0.48, step=0.05, label="Overlay Opacity")
                max_frames_vid = gr.Slider(30, 300, value=120, step=10, label="Max Frames to Process")
                run_vid_btn = gr.Button("Run Autopilot on Video", variant="primary")
            with gr.Column(scale=1):
                out_vid = gr.Video(label="Annotated Autopilot Output Video")
                out_vid_md = gr.Markdown()

        run_vid_btn.click(
            fn=infer_video,
            inputs=[in_vid, weather_vid, alpha_vid, max_frames_vid],
            outputs=[out_vid, out_vid_md],
        )
        if SAMPLE_VIDEO.exists():
            gr.Examples(
                examples=[[str(SAMPLE_VIDEO), "normal", 0.48, 90]],
                inputs=[in_vid, weather_vid, alpha_vid, max_frames_vid],
            )

    with gr.Tab("IoU & FPS Benchmarks"):
        gr.Markdown(_load_metrics_markdown())

if __name__ == "__main__":
    demo.launch()
