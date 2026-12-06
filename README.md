---
title: Mini Tesla Autopilot
emoji: 🚗
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "4.44.1"
app_file: app.py
pinned: false
---

# Mini Tesla Autopilot — Road-Scene Semantic Segmentation & Steering HUD

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muku-muku/mini-tesla-autopilot/blob/main/notebooks/mini_tesla_autopilot_colab.ipynb)

![Demo Showcase](assets/demo_showcase.png)

A real-time autonomous-driving perception pipeline trained on comma.ai's **`comma10k`** dashcam dataset using **`segmentation_models.pytorch`** (MobileNetV2 U-Net). It segments every pixel into 5 driving semantics (**Road**, **Lane Markings**, **Undrivable**, **Cars / Movable**, **Ego Vehicle**), computes per-class **Intersection over Union (IoU)**, derives a smoothed **lane-centering steering signal**, stress-tests robustness under **Night & Rain** conditions, and optimizes inference throughput up to **43.8 FPS** (`3.96x` speedup over CPU baseline).

> **Interactive Demo & Training:**
> - **Live Web UI:** Run `python app.py` locally or deploy directly to **Hugging Face Spaces** (Gradio SDK configured in frontmatter above).
> - **Full `comma10k` GPU Training:** Open [`notebooks/mini_tesla_autopilot_colab.ipynb`](notebooks/mini_tesla_autopilot_colab.ipynb) in Google Colab (T4 GPU) for one-click training across all 10,000 frames.

---

## How It Works

```
Dashcam Frame (RGB)
   │
   ├──► [Optional] Weather Stress Test (Night / Rain)
   │
   ├──► MobileNetV2 U-Net (segmentation_models.pytorch)
   │         └─► 5-Class Pixel Mask: Road, Lane Markings, Undrivable, Movable, Ego Vehicle
   │
   ├──► Multi-Horizon Steering Estimator (Near / Mid / Far lookahead + EMA smoothing)
   │         └─► Steering Angle (deg) + Trajectory Overlay + HUD
   │
   └──► Runtime Optimization: PyTorch FP32 (CPU) -> ONNX Runtime -> Apple Silicon MPS
```

1. **RGB Mask Parsing (`src/autopilot/classes.py`)**: Maps `comma10k`'s PNG hex colors (`#402020` road, `#ff0000` lane markings, `#808060` undrivable, `#00ff66` cars/movable, `#cc00ff` ego vehicle) to integer class IDs in vectorized O(H×W) NumPy.
2. **Pretrained U-Net Training (`src/autopilot/trainer.py`)**: Trains a `MobileNetV2` encoder + `U-Net` decoder with a combined **60% Cross-Entropy + 40% Multiclass Dice Loss**, AdamW optimizer, and Cosine Annealing LR schedule.
3. **Why IoU Over Plain Accuracy (`src/autopilot/metrics.py`)**: Computes an exact global confusion matrix across the validation set. Plain pixel accuracy reads **95.53%** even when small safety-critical classes (lane markings and cars) still need improvement, whereas **per-class IoU** exposes thin-class performance clearly.
4. **Video Inference & Steering Signal (`src/autopilot/inference.py`, `src/autopilot/steering.py`)**: Processes dashcam or phone videos frame-by-frame, blends semantic overlays, computes road-centroid lookahead waypoints to output a smoothed steering angle (`-30°` to `+30°`), and renders an Autopilot HUD.
5. **FPS Benchmarking & Optimization (`src/autopilot/benchmark.py`)**: Exports to ONNX (`opset 17`) with graph optimizations and benchmarks CPU FP32, ONNX Runtime, Apple Silicon MPS, and fast-resolution (`320×224`) inference.

---

## Verified Results (Apple MacBook Air M-series, 300-Image `comma10k` Split)

### 1. Per-Class IoU & Adverse Weather Stress Test (Native `1164×874` Evaluation)

| Condition | Mean IoU (mIoU) | Pixel Accuracy | Road IoU | Lane Markings IoU | Undrivable IoU | Cars / Movable IoU | Ego Vehicle IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Normal (Clear)** | **75.68%** | 95.53% | 86.17% | 43.89% | 94.51% | 58.27% | 95.57% |
| **Rain Stress Test** | **69.66%** | 93.19% | 77.57% | 37.62% | 93.01% | 48.89% | 91.20% |
| **Night Stress Test** | **52.30%** | 79.83% | 49.93% | 33.95% | 92.47% | 44.58% | 40.59% |

*Training-resolution (`288×384`) best checkpoint validation mIoU: **76.66%** (`95.72%` pixel accuracy).*

![Training Curve](assets/training_curve.png)

### 2. Inference Latency & Throughput Optimization

| Runtime Configuration | Input Resolution | Mean Latency | Throughput | Speedup vs Baseline |
|---|---|---:|---:|---:|
| PyTorch FP32 (CPU baseline) | `384×288` | 90.39 ms | 11.1 FPS | 1.00× |
| ONNX Runtime (CPU graph-opt) | `384×288` | 55.85 ms | 17.9 FPS | 1.62× |
| ONNX Runtime Fast-Res (CPU) | `320×224` | 50.63 ms | 19.8 FPS | 1.79× |
| PyTorch FP32 (Apple MPS) | `384×288` | 23.32 ms | 42.9 FPS | 3.88× |
| **Fast Resolution FP32 (Apple MPS)** | **`320×224`** | **22.85 ms** | **43.8 FPS** | **3.96×** |

![FPS Benchmark](assets/fps_benchmark.png)

---

## Quickstart

```bash
# 1. Clone and create virtual environment
git clone https://github.com/muku-muku/mini-tesla-autopilot.git
cd mini-tesla-autopilot
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Launch the interactive Gradio demo (upload your own photos or dashcam videos!)
python app.py
```

### Run CLI Pipeline Steps Individually

```bash
# Download a comma10k subset (use --max-samples -1 for all ~10,000 images)
PYTHONPATH=src python scripts/download_data.py --data-dir data/comma10k --max-samples 300

# Train MobileNetV2 U-Net
PYTHONPATH=src python scripts/train.py --data-dir data/comma10k --epochs 12

# Evaluate normal, night, and rain IoU
PYTHONPATH=src python scripts/evaluate.py --checkpoint models/autopilot_mobilenetv2.pt --data-dir data/comma10k

# Run frame-by-frame video segmentation + steering HUD
PYTHONPATH=src python scripts/infer_video.py --checkpoint models/autopilot_mobilenetv2.pt --input path/to/dashcam.mp4 --output outputs/annotated.mp4

# Benchmark FPS & ONNX export
PYTHONPATH=src python scripts/benchmark_fps.py --checkpoint models/autopilot_mobilenetv2.pt

# Run unit tests
pytest -v
```

---

## Resume Bullet Points (Ready to Copy)

- **Mini Tesla Autopilot — Road-Scene Semantic Segmentation & Real-Time Steering HUD** (`PyTorch`, `segmentation_models.pytorch`, `ONNX Runtime`, `OpenCV`, `Gradio`)
  - Trained a 5-class `MobileNetV2` U-Net semantic segmentation model on `comma.ai`'s `comma10k` dashcam dataset using combined Cross-Entropy + Dice loss, achieving **75.68% mean IoU** (**86.17%** road IoU, **95.53%** pixel accuracy) on held-out validation frames.
  - Built a multi-horizon road-centroid steering angle estimator with EMA temporal smoothing and synthetic **Night/Rain** stress-testing, quantifying domain shift (**69.66%** rain / **52.30%** night mIoU).
  - Optimized inference throughput from **11.1 FPS** (PyTorch CPU) to **17.9 FPS** via ONNX Runtime graph optimization (**1.62×**) and **43.8 FPS** via Apple Silicon MPS + resolution scaling (**3.96×**), deployed with an interactive Gradio video-upload web app.
