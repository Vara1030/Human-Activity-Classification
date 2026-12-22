"""
Download real, labeled Standing and Walking person images from the public
POLAR (Posture-Level Action Recognition) dataset on Hugging Face:
    Ma, Wentao; Liang, Shuang (2021), Mendeley Data, doi:10.17632/hvnsh7rwz7.1
    Mirror: sayantan47/POLAR-Posture-Level-Action-Recognition-Dataset (cropped.zip)

Uses HTTP Range requests to inspect the zip central directory and fetch ONLY the
requested Standing and Walking images—no need to download the entire 406 MB archive.
Filters for sharp, well-sized images and deduplicates by MD5 hash.

Usage:
    python download_dataset.py
    python download_dataset.py --per-class 100 --seed 42
    python download_dataset.py --per-class 150 --overwrite
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from utils import DATASET_DIR, RESULTS_DIR, ensure_project_dirs

POLAR_CROPPED_ZIP_URL = (
    "https://huggingface.co/datasets/"
    "sayantan47/POLAR-Posture-Level-Action-Recognition-Dataset/"
    "resolve/main/cropped.zip"
)


class HTTPRangeFile(io.RawIOBase):
    """Minimal seekable read-only file wrapper over HTTP Range requests."""

    def __init__(self, url: str, timeout: int = 30) -> None:
        self.url = url
        self.timeout = timeout
        req = urllib.request.Request(
            url, method="HEAD", headers={"User-Agent": "HumanActivityClassification/1.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            # Follow CDN redirect once so subsequent Range requests go straight to storage
            self.url = resp.geturl()
            content_length = resp.headers.get("Content-Length")
            if not content_length:
                raise RuntimeError("Server did not return Content-Length; cannot use HTTP Range requests.")
            self.size = int(content_length)
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size or size == 0:
            return b""
        end = self.size - 1 if size < 0 else min(self.size - 1, self.pos + size - 1)
        req = urllib.request.Request(
            self.url,
            headers={
                "Range": f"bytes={self.pos}-{end}",
                "User-Agent": "HumanActivityClassification/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


def _is_good_image(
    raw_bytes: bytes,
    min_width: int,
    min_height: int,
    min_sharpness: float,
) -> bool:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return False
    h, w = img.shape[:2]
    if w < min_width or h < min_height:
        return False
    # Reject extreme aspect ratios (heavily occluded/cut-off crops)
    aspect = h / max(1.0, float(w))
    if aspect < 1.0 or aspect > 4.2:
        return False
    # Basic Laplacian variance sharpness filter
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return sharpness >= min_sharpness


def download_polar_subset(
    per_class: int = 100,
    seed: int = 42,
    min_width: int = 110,
    min_height: int = 190,
    min_sharpness: float = 40.0,
    min_zip_bytes: int = 12000,
    overwrite: bool = False,
) -> Dict:
    ensure_project_dirs()
    rng = random.Random(seed)

    # Clear existing images only when overwrite is requested
    for cls in ("standing", "walking"):
        cls_dir = DATASET_DIR / cls
        if overwrite:
            for existing in cls_dir.glob("*"):
                if existing.is_file():
                    existing.unlink()

    print(f"[INFO] Connecting to POLAR dataset archive via HTTP Range...")
    hf = HTTPRangeFile(POLAR_CROPPED_ZIP_URL)
    print(f"[INFO] Remote archive size: {hf.size / (1024 * 1024):.1f} MB")

    metadata: Dict[str, List[Dict]] = {"standing": [], "walking": []}
    seen_hashes = set()

    with zipfile.ZipFile(hf) as zf:
        infos = zf.infolist()
        for cls in ("standing", "walking"):
            cls_dir = DATASET_DIR / cls
            existing_count = len([p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
            needed = max(0, per_class - existing_count)
            if needed == 0:
                print(f"[INFO] Class '{cls}' already has {existing_count} image(s). Skipping.")
                continue

            # Candidate entries from train/val/test matching size filter before downloading bytes
            candidates = [
                info
                for info in infos
                if f"/{cls}/" in info.filename
                and info.filename.lower().endswith(".jpg")
                and info.file_size >= min_zip_bytes
            ]
            # Sort deterministically, then prefer larger high-res crops from shuffled pool
            candidates.sort(key=lambda info: info.filename)
            rng.shuffle(candidates)
            # Lightly prioritize higher-resolution images in the first half while keeping diversity
            print(f"[INFO] Found {len(candidates)} candidate '{cls}' crops (>= {min_zip_bytes} B). Downloading {needed} quality images...")

            saved = 0
            checked = 0
            for info in candidates:
                if saved >= needed:
                    break
                checked += 1
                try:
                    raw = zf.read(info)
                except Exception as exc:
                    print(f"  [WARN] Failed to read {info.filename}: {exc}")
                    continue

                digest = hashlib.md5(raw).hexdigest()
                if digest in seen_hashes:
                    continue

                if not _is_good_image(raw, min_width=min_width, min_height=min_height, min_sharpness=min_sharpness):
                    continue

                seen_hashes.add(digest)
                stem = Path(info.filename).name
                out_path = cls_dir / f"{cls}_{existing_count + saved + 1:03d}_{stem}"
                with open(out_path, "wb") as f:
                    f.write(raw)

                metadata[cls].append(
                    {
                        "file": out_path.name,
                        "source_entry": info.filename,
                        "md5": digest,
                        "bytes": len(raw),
                    }
                )
                saved += 1
                if saved % 25 == 0 or saved == needed:
                    print(f"  [{cls}] Saved {saved}/{needed} (inspected {checked} candidates)")

            if saved < needed:
                print(
                    f"[WARNING] Only saved {saved}/{needed} images for '{cls}'. "
                    "Try lowering --min-height / --min-sharpness."
                )

    summary_path = RESULTS_DIR / "dataset_provenance.json"
    provenance = {
        "source_dataset": "POLAR (Posture-Level Action Recognition Dataset)",
        "citation": "Ma, W., & Liang, S. (2021). Mendeley Data, V1, doi:10.17632/hvnsh7rwz7.1",
        "mirror_url": POLAR_CROPPED_ZIP_URL,
        "seed": seed,
        "filters": {
            "min_width": min_width,
            "min_height": min_height,
            "min_sharpness": min_sharpness,
            "min_zip_bytes": min_zip_bytes,
        },
        "downloaded": metadata,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)

    standing_total = len(list((DATASET_DIR / "standing").glob("*.jpg"))) + len(list((DATASET_DIR / "standing").glob("*.png")))
    walking_total = len(list((DATASET_DIR / "walking").glob("*.jpg"))) + len(list((DATASET_DIR / "walking").glob("*.png")))
    print("\n" + "=" * 60)
    print(f"Dataset ready at: {DATASET_DIR}")
    print(f"  Standing images: {standing_total}")
    print(f"  Walking images : {walking_total}")
    print(f"  Total images   : {standing_total + walking_total}")
    print(f"  Provenance log : {summary_path}")
    print("=" * 60)
    return provenance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download real Standing vs Walking images from POLAR.")
    parser.add_argument("--per-class", type=int, default=100, help="Target images per class (default: 100).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling.")
    parser.add_argument("--min-width", type=int, default=110, help="Minimum crop width in pixels.")
    parser.add_argument("--min-height", type=int, default=190, help="Minimum crop height in pixels.")
    parser.add_argument("--min-sharpness", type=float, default=40.0, help="Minimum Laplacian sharpness variance.")
    parser.add_argument("--min-zip-bytes", type=int, default=12000, help="Minimum compressed JPEG size filter.")
    parser.add_argument("--overwrite", action="store_true", help="Clear existing dataset folder images first.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_polar_subset(
        per_class=args.per_class,
        seed=args.seed,
        min_width=args.min_width,
        min_height=args.min_height,
        min_sharpness=args.min_sharpness,
        min_zip_bytes=args.min_zip_bytes,
        overwrite=args.overwrite,
    )
