"""FPS benchmarking & inference optimization suite (PyTorch FP32 vs TorchScript vs ONNX vs Resolution)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from autopilot.model import ModelConfig, build_segmentation_model, export_to_onnx, load_checkpoint, select_device


@dataclass
class BenchmarkResult:
    """Measured latency and throughput for a single runtime configuration."""

    variant: str
    device: str
    input_size: str
    mean_latency_ms: float
    p95_latency_ms: float
    fps: float
    speedup_vs_baseline: float = 1.0


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _bench_pytorch(
    model: torch.nn.Module,
    device: torch.device,
    hw: Tuple[int, int],
    warmup: int = 10,
    iters: int = 50,
    use_fp16: bool = False,
    use_channels_last: bool = False,
) -> Tuple[float, float, float]:
    model = model.to(device).eval()
    x = torch.randn(1, 3, hw[0], hw[1], device=device, dtype=torch.float32)
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)
        x = x.to(memory_format=torch.channels_last)

    with torch.inference_mode():
        for _ in range(warmup):
            if use_fp16 and device.type in ("cuda", "mps"):
                with torch.autocast(device_type=device.type, dtype=torch.float16):
                    _ = model(x)
            else:
                _ = model(x)
        _sync_device(device)

        latencies_ms: List[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            if use_fp16 and device.type in ("cuda", "mps"):
                with torch.autocast(device_type=device.type, dtype=torch.float16):
                    _ = model(x)
            else:
                _ = model(x)
            _sync_device(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / max(1e-6, mean_ms)
    return mean_ms, p95_ms, fps


def _bench_onnx(
    onnx_path: Path,
    hw: Tuple[int, int],
    warmup: int = 10,
    iters: int = 50,
) -> Tuple[float, float, float]:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    x = np.random.randn(1, 3, hw[0], hw[1]).astype(np.float32)

    for _ in range(warmup):
        _ = session.run(None, {input_name: x})

    latencies_ms: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = session.run(None, {input_name: x})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / max(1e-6, mean_ms)
    return mean_ms, p95_ms, fps


def run_fps_benchmarks(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    warmup: int = 8,
    iters: int = 40,
) -> List[BenchmarkResult]:
    """Measure baseline FPS and compare inference optimizations."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cpu = torch.device("cpu")
    accel = select_device("auto")
    model, cfg, _ = load_checkpoint(checkpoint_path, cpu)
    base_hw = (cfg.image_height, cfg.image_width)
    fast_hw = (224, 320)

    results: List[BenchmarkResult] = []

    # 1. Baseline: PyTorch CPU FP32 at native trained resolution
    mean_ms, p95_ms, fps = _bench_pytorch(model, cpu, base_hw, warmup=warmup, iters=iters)
    baseline_fps = fps
    results.append(
        BenchmarkResult(
            variant="PyTorch FP32 (CPU baseline)",
            device="cpu",
            input_size=f"{base_hw[1]}x{base_hw[0]}",
            mean_latency_ms=round(mean_ms, 2),
            p95_latency_ms=round(p95_ms, 2),
            fps=round(fps, 2),
            speedup_vs_baseline=1.0,
        )
    )

    # 2. ONNX Runtime CPU (graph-optimized) at native resolution
    onnx_native = out / "model_native.onnx"
    export_to_onnx(model, cfg, onnx_native)
    mean_ms, p95_ms, fps = _bench_onnx(onnx_native, base_hw, warmup=warmup, iters=iters)
    results.append(
        BenchmarkResult(
            variant="ONNX Runtime (CPU graph-opt)",
            device="cpu",
            input_size=f"{base_hw[1]}x{base_hw[0]}",
            mean_latency_ms=round(mean_ms, 2),
            p95_latency_ms=round(p95_ms, 2),
            fps=round(fps, 2),
            speedup_vs_baseline=round(fps / baseline_fps, 2),
        )
    )

    # 3. Hardware accelerator (MPS / CUDA) FP32 & FP16 if available
    if accel.type in ("mps", "cuda"):
        m_acc, _, _ = load_checkpoint(checkpoint_path, accel)
        mean_ms, p95_ms, fps = _bench_pytorch(m_acc, accel, base_hw, warmup=warmup, iters=iters)
        results.append(
            BenchmarkResult(
                variant=f"PyTorch FP32 ({accel.type.upper()})",
                device=accel.type,
                input_size=f"{base_hw[1]}x{base_hw[0]}",
                mean_latency_ms=round(mean_ms, 2),
                p95_latency_ms=round(p95_ms, 2),
                fps=round(fps, 2),
                speedup_vs_baseline=round(fps / baseline_fps, 2),
            )
        )

        if accel.type == "cuda":
            try:
                mean_ms, p95_ms, fps = _bench_pytorch(
                    m_acc, accel, base_hw, warmup=warmup, iters=iters, use_fp16=True
                )
                results.append(
                    BenchmarkResult(
                        variant=f"PyTorch AMP FP16 ({accel.type.upper()})",
                        device=accel.type,
                        input_size=f"{base_hw[1]}x{base_hw[0]}",
                        mean_latency_ms=round(mean_ms, 2),
                        p95_latency_ms=round(p95_ms, 2),
                        fps=round(fps, 2),
                        speedup_vs_baseline=round(fps / baseline_fps, 2),
                    )
                )
            except Exception:
                pass

        # 4. Fast edge resolution (320x224) on accelerator (FP16 on CUDA, native FP32 on MPS)
        use_fast_fp16 = accel.type == "cuda"
        mean_ms, p95_ms, fps = _bench_pytorch(
            m_acc, accel, fast_hw, warmup=warmup, iters=iters, use_fp16=use_fast_fp16
        )
        mode_tag = "FP16" if use_fast_fp16 else "FP32"
        results.append(
            BenchmarkResult(
                variant=f"Fast Resolution {mode_tag} ({accel.type.upper()})",
                device=accel.type,
                input_size=f"{fast_hw[1]}x{fast_hw[0]}",
                mean_latency_ms=round(mean_ms, 2),
                p95_latency_ms=round(p95_ms, 2),
                fps=round(fps, 2),
                speedup_vs_baseline=round(fps / baseline_fps, 2),
            )
        )

    # 5. Fast resolution ONNX CPU
    fast_cfg = ModelConfig(
        arch=cfg.arch,
        encoder_name=cfg.encoder_name,
        encoder_weights=None,
        num_classes=cfg.num_classes,
        image_height=fast_hw[0],
        image_width=fast_hw[1],
    )
    onnx_fast = out / "model_fast.onnx"
    export_to_onnx(model, fast_cfg, onnx_fast)
    mean_ms, p95_ms, fps = _bench_onnx(onnx_fast, fast_hw, warmup=warmup, iters=iters)
    results.append(
        BenchmarkResult(
            variant="ONNX Runtime Fast-Res (CPU)",
            device="cpu",
            input_size=f"{fast_hw[1]}x{fast_hw[0]}",
            mean_latency_ms=round(mean_ms, 2),
            p95_latency_ms=round(p95_ms, 2),
            fps=round(fps, 2),
            speedup_vs_baseline=round(fps / baseline_fps, 2),
        )
    )

    payload: List[Dict[str, Any]] = [asdict(r) for r in results]
    (out / "benchmark_results.json").write_text(json.dumps(payload, indent=2))
    return results
