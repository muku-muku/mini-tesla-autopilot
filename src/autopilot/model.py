"""Model factory, checkpoint persistence, and device/export helpers using segmentation_models.pytorch."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from autopilot.classes import NUM_CLASSES


@dataclass
class ModelConfig:
    """Serializable configuration stored alongside trained checkpoints."""

    arch: str = "Unet"
    encoder_name: str = "mobilenet_v2"
    encoder_weights: Optional[str] = "imagenet"
    num_classes: int = NUM_CLASSES
    image_height: int = 288
    image_width: int = 384


SUPPORTED_ARCHS = {
    "Unet": smp.Unet,
    "FPN": smp.FPN,
    "DeepLabV3Plus": smp.DeepLabV3Plus,
    "PSPNet": smp.PSPNet,
}


def select_device(preferred: Optional[str] = None) -> torch.device:
    """Pick the best available compute device (CUDA -> Apple MPS -> CPU)."""
    if preferred and preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_segmentation_model(cfg: ModelConfig) -> nn.Module:
    """Construct a pretrained segmentation_models.pytorch architecture."""
    if cfg.arch not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported arch '{cfg.arch}'. Choose from {list(SUPPORTED_ARCHS)}")
    cls = SUPPORTED_ARCHS[cfg.arch]
    return cls(
        encoder_name=cfg.encoder_name,
        encoder_weights=cfg.encoder_weights,
        in_channels=3,
        classes=cfg.num_classes,
    )


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    cfg: ModelConfig,
    metrics: Optional[Dict[str, Any]] = None,
    epoch: int = 0,
) -> Path:
    """Save model weights, architecture config, and validation metrics."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Save clean inference-ready config (encoder_weights=None so reloads work offline)
    cfg_dict = asdict(cfg)
    payload = {
        "model_state_dict": model.state_dict(),
        "config": cfg_dict,
        "metrics": metrics or {},
        "epoch": epoch,
    }
    torch.save(payload, out)
    return out


def load_checkpoint(
    path: str | Path,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, ModelConfig, Dict[str, Any]]:
    """Load a saved checkpoint back onto the target device."""
    dev = device or select_device()
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    cfg_dict["encoder_weights"] = None
    cfg = ModelConfig(**cfg_dict)
    model = build_segmentation_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(dev)
    model.eval()
    return model, cfg, ckpt.get("metrics", {})


def export_to_onnx(
    model: nn.Module,
    cfg: ModelConfig,
    onnx_path: str | Path,
    opset_version: int = 17,
) -> Path:
    """Export trained PyTorch model to ONNX for accelerated CPU/edge inference."""
    out = Path(onnx_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = model.to("cpu").eval()
    dummy = torch.randn(1, 3, cfg.image_height, cfg.image_width, dtype=torch.float32)
    torch.onnx.export(
        cpu_model,
        dummy,
        str(out),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    return out
