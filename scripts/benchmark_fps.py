"""CLI to measure inference FPS and benchmark PyTorch vs ONNX / FP16 / Resolution optimizations."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from autopilot.benchmark import run_fps_benchmarks


def plot_benchmark(results, out_path: Path) -> None:
    labels = [r.variant for r in results]
    fps_vals = [r.fps for r in results]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    bars = ax.barh(labels, fps_vals, color="#0ea5e9")
    ax.invert_yaxis()
    ax.set_xlabel("Throughput (FPS)")
    ax.set_title("Inference Throughput Optimization (Higher is Better)")
    ax.grid(axis="x", alpha=0.3)
    for bar, r in zip(bars, results):
        ax.text(
            bar.get_width() + max(fps_vals) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{r.fps:.1f} FPS ({r.speedup_vs_baseline:.2f}x)",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, max(fps_vals) * 1.28)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark segmentation FPS across optimizations.")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/autopilot_mobilenetv2.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--plot-path", type=Path, default=Path("assets/fps_benchmark.png"))
    parser.add_argument("--iters", type=int, default=40)
    args = parser.parse_args()

    results = run_fps_benchmarks(args.checkpoint, args.output_dir, iters=args.iters)
    print("\n=== Inference FPS Benchmark ===")
    for r in results:
        print(
            f"{r.variant:<38s} | {r.input_size:<9s} | "
            f"{r.mean_latency_ms:6.2f} ms | {r.fps:6.1f} FPS ({r.speedup_vs_baseline:.2f}x)"
        )
    plot_benchmark(results, args.plot_path)
    print(f"\nSaved plot -> {args.plot_path}")


if __name__ == "__main__":
    main()
