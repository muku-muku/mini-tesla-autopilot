"""CLI to run frame-by-frame dashcam video segmentation, steering HUD, and FPS logging."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from autopilot.dataset import discover_local_pairs, split_train_val
from autopilot.inference import AutopilotPredictor, build_sample_dashcam_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Mini Tesla Autopilot on a dashcam video.")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/autopilot_mobilenetv2.pt"))
    parser.add_argument("--input", type=Path, default=None, help="Input .mp4/.mov video. If omitted, creates a sample clip from val frames.")
    parser.add_argument("--output", type=Path, default=Path("assets/sample_output.mp4"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/comma10k"))
    parser.add_argument("--weather", type=str, default="normal", choices=["normal", "night", "rain"])
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    input_video = args.input
    if input_video is None:
        pairs = discover_local_pairs(args.data_dir)
        if not pairs:
            raise SystemExit("Provide --input video or download comma10k data first.")
        _, val_pairs = split_train_val(pairs)
        sample_imgs = [p.image_path for p in val_pairs[:5]]
        input_video = args.output.parent / "sample_dashcam_input.mp4"
        build_sample_dashcam_video(sample_imgs, input_video, fps=12, frames_per_clip=18)
        print(f"Created sample dashcam clip -> {input_video}")

    predictor = AutopilotPredictor(args.checkpoint)
    stats = predictor.process_video(
        input_video=input_video,
        output_video=args.output,
        weather=args.weather,
        max_frames=args.max_frames,
    )
    print(json.dumps(asdict(stats), indent=2))


if __name__ == "__main__":
    main()
