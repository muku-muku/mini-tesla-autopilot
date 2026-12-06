"""CLI to download comma.ai's comma10k dashcam images and segmentation masks."""

from __future__ import annotations

import argparse
from pathlib import Path

from autopilot.dataset import download_comma10k_subset


def main() -> None:
    parser = argparse.ArgumentParser(description="Download comma10k images and masks.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/comma10k"))
    parser.add_argument(
        "--max-samples",
        type=int,
        default=250,
        help="Number of (image, mask) pairs to download. Use -1 for the full ~10k dataset.",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    max_samples = None if args.max_samples < 0 else args.max_samples
    pairs = download_comma10k_subset(
        data_dir=args.data_dir,
        max_samples=max_samples,
        num_workers=args.workers,
        seed=args.seed,
    )
    print(f"Ready: {len(pairs)} verified (image, mask) pairs in {args.data_dir}")


if __name__ == "__main__":
    main()
