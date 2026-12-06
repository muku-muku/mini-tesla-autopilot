"""Dataset downloader and PyTorch Dataset for comma.ai's comma10k segmentation dataset."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import hashlib
import random

import cv2
import numpy as np
import requests
from PIL import Image
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from autopilot.classes import rgb_mask_to_class_id

COMMA10K_RAW_BASE = "https://raw.githubusercontent.com/commaai/comma10k/master"
FILES_TRAINABLE_URL = f"{COMMA10K_RAW_BASE}/files_trainable"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class SamplePair:
    """Path pair for an RGB dashcam frame and its segmentation mask."""

    image_path: Path
    mask_path: Path
    sample_id: str


def _parse_trainable_line(line: str) -> Optional[Tuple[str, str]]:
    """Normalize a line from comma10k's files_trainable into (img_rel, mask_rel)."""
    rel = line.strip().lstrip("./")
    if not rel or rel.startswith("#"):
        return None
    # Skip interior driver-facing camera frames
    if rel.startswith("imgsd/") or rel.startswith("masksd/"):
        return None
    if rel.startswith("masks2/"):
        return rel.replace("masks2/", "imgs2/", 1), rel
    if rel.startswith("masks/"):
        return rel.replace("masks/", "imgs/", 1), rel
    if rel.startswith("imgs2/"):
        return rel, rel.replace("imgs2/", "masks2/", 1)
    if rel.startswith("imgs/"):
        return rel, rel.replace("imgs/", "masks/", 1)
    return None


def fetch_trainable_manifest(timeout: int = 30) -> List[Tuple[str, str]]:
    """Fetch and parse comma10k's official `files_trainable` index."""
    resp = requests.get(FILES_TRAINABLE_URL, timeout=timeout)
    resp.raise_for_status()
    pairs: List[Tuple[str, str]] = []
    for line in resp.text.splitlines():
        parsed = _parse_trainable_line(line)
        if parsed is not None:
            pairs.append(parsed)
    return pairs


def _download_one(
    session: requests.Session,
    img_rel: str,
    mask_rel: str,
    data_dir: Path,
    timeout: int = 30,
) -> Optional[Tuple[Path, Path]]:
    """Download a single (image, mask) pair if not already cached locally."""
    img_out = data_dir / img_rel
    mask_out = data_dir / mask_rel
    img_out.parent.mkdir(parents=True, exist_ok=True)
    mask_out.parent.mkdir(parents=True, exist_ok=True)

    if img_out.exists() and mask_out.exists() and img_out.stat().st_size > 0 and mask_out.stat().st_size > 0:
        return img_out, mask_out

    for rel, out_path in ((img_rel, img_out), (mask_rel, mask_out)):
        url = f"{COMMA10K_RAW_BASE}/{rel}"
        r = session.get(url, timeout=timeout)
        if r.status_code != 200 or len(r.content) == 0:
            return None
        out_path.write_bytes(r.content)

    # Validate both PNGs decode cleanly and match spatially
    try:
        with Image.open(img_out) as im, Image.open(mask_out) as mk:
            if im.size != mk.size:
                return None
    except Exception:
        img_out.unlink(missing_ok=True)
        mask_out.unlink(missing_ok=True)
        return None

    return img_out, mask_out


def download_comma10k_subset(
    data_dir: str | Path,
    max_samples: Optional[int] = 200,
    num_workers: int = 8,
    seed: int = 42,
) -> List[SamplePair]:
    """Download comma10k images & masks concurrently into `data_dir`.

    Uses `files_trainable` from `commaai/comma10k`. When `max_samples` is set,
    samples a deterministic mix across the dataset so both train and val splits
    are well-represented. Pass `max_samples=None` for the full dataset.
    """
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)

    manifest = fetch_trainable_manifest()
    if max_samples is not None and max_samples < len(manifest):
        rng = random.Random(seed)
        manifest = rng.sample(manifest, max_samples)

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=num_workers, pool_maxsize=num_workers)
    session.mount("https://", adapter)

    downloaded: List[SamplePair] = []
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = [
            pool.submit(_download_one, session, img_rel, mask_rel, root)
            for img_rel, mask_rel in manifest
        ]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading comma10k"):
            res = fut.result()
            if res is not None:
                img_p, mask_p = res
                downloaded.append(SamplePair(img_p, mask_p, img_p.stem))

    downloaded.sort(key=lambda p: p.sample_id)
    return downloaded


def discover_local_pairs(data_dir: str | Path) -> List[SamplePair]:
    """Discover all valid (image, mask) pairs inside a local comma10k directory."""
    root = Path(data_dir)
    pairs: List[SamplePair] = []
    for img_folder, mask_folder in (("imgs", "masks"), ("imgs2", "masks2")):
        img_dir = root / img_folder
        mask_dir = root / mask_folder
        if not img_dir.exists() or not mask_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*.png")):
            mask_path = mask_dir / img_path.name
            if mask_path.exists():
                pairs.append(SamplePair(img_path, mask_path, f"{img_folder}/{img_path.name}"))
    return pairs


def split_train_val(
    pairs: Sequence[SamplePair],
    val_fraction: float = 0.15,
    seed: int = 42,
) -> Tuple[List[SamplePair], List[SamplePair]]:
    """Split pairs into deterministic train and validation sets.

    Follows comma10k's filename convention (files ending in `9.png` or `9_` prefix)
    when it yields a reasonable validation fraction; otherwise uses a deterministic
    hash-based split so subsets always get a balanced val set.
    """
    if len(pairs) < 2:
        raise ValueError(f"Need at least 2 samples to split, found {len(pairs)}")

    # Official comma10k convention uses filenames ending with 9 before .png
    official_val = [p for p in pairs if Path(p.image_path).stem.endswith("9")]
    if 0.05 <= len(official_val) / len(pairs) <= 0.25 and len(official_val) >= 5:
        val_set = set(p.sample_id for p in official_val)
        train = [p for p in pairs if p.sample_id not in val_set]
        val = list(official_val)
        return train, val

    # Deterministic seeded shuffle fallback for subsets
    indexed = sorted(
        pairs,
        key=lambda p: hashlib.md5(f"{seed}:{p.sample_id}".encode()).hexdigest(),
    )
    n_val = max(1, int(round(len(indexed) * val_fraction)))
    val = indexed[:n_val]
    train = indexed[n_val:]
    return train, val


def preprocess_image(image_rgb: np.ndarray, size_hw: Tuple[int, int]) -> torch.Tensor:
    """Resize an RGB uint8 image to (H, W) and normalize for ImageNet-pretrained encoders."""
    h, w = size_hw
    resized = cv2.resize(image_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).contiguous()
    return tensor


class Comma10kDataset(Dataset):
    """PyTorch Dataset returning (image_tensor [3, H, W], mask_tensor [H, W])."""

    def __init__(
        self,
        pairs: Sequence[SamplePair],
        image_size: Tuple[int, int] = (288, 384),
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.pairs = list(pairs)
        self.image_size = image_size
        self.augment = augment
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.pairs)

    def _augment(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Horizontal flip (valid for symmetric road scenes)
        if self.rng.random() < 0.5:
            image = np.ascontiguousarray(image[:, ::-1, :])
            mask = np.ascontiguousarray(mask[:, ::-1])

        # Mild brightness / contrast jitter
        if self.rng.random() < 0.6:
            alpha = self.rng.uniform(0.85, 1.15)
            beta = self.rng.uniform(-16.0, 16.0)
            image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # Mild random zoom-crop (preserving bottom horizon)
        if self.rng.random() < 0.4:
            h, w = image.shape[:2]
            scale = self.rng.uniform(0.85, 0.96)
            ch, cw = int(h * scale), int(w * scale)
            top = self.rng.randint(0, max(0, h - ch))
            left = self.rng.randint(0, max(0, w - cw))
            image = image[top : top + ch, left : left + cw]
            mask = mask[top : top + ch, left : left + cw]

        return image, mask

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pair = self.pairs[idx]
        image_bgr = cv2.imread(str(pair.image_path), cv2.IMREAD_COLOR)
        mask_bgr = cv2.imread(str(pair.mask_path), cv2.IMREAD_COLOR)
        if image_bgr is None or mask_bgr is None:
            raise RuntimeError(f"Failed to read pair: {pair.image_path}, {pair.mask_path}")

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
        class_mask = rgb_mask_to_class_id(mask_rgb, nearest_fallback=True)

        if self.augment:
            image_rgb, class_mask = self._augment(image_rgb, class_mask)

        h, w = self.image_size
        image_tensor = preprocess_image(image_rgb, (h, w))
        mask_resized = cv2.resize(class_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        mask_tensor = torch.from_numpy(mask_resized.astype(np.int64))
        return image_tensor, mask_tensor
