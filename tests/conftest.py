"""Shared offline synthetic dataset and binary fixtures for pytest."""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import pytest
import torch
import torchvision

from dataset_contract import (
    CANONICAL_SPLIT_RELPATHS,
    DATASET_ROOT_ENV_VAR,
    IMAGE_SUBDIR,
    LEGACY_DATASET_ROOT_ENV_VAR,
    MASK_SUBDIR,
    SPLIT_ORDER,
    VALUE_MAP,
)
from verify_dataset import MANIFEST_ENV_VAR

ALL_RAW_VALUES: Tuple[int, ...] = tuple(sorted(VALUE_MAP.keys()))


@pytest.fixture(autouse=True)
def offline_isolation_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent ambient env leakage and block external backbone downloads in all tests."""
    monkeypatch.delenv(DATASET_ROOT_ENV_VAR, raising=False)
    monkeypatch.delenv(LEGACY_DATASET_ROOT_ENV_VAR, raising=False)
    monkeypatch.delenv(MANIFEST_ENV_VAR, raising=False)

    def _forbidden_hub_load(*args: object, **kwargs: object) -> None:
        raise AssertionError(
            f"Offline guard triggered: torch.hub.load called unexpectedly with {args}, {kwargs}"
        )

    def _forbidden_deeplab(*args: object, **kwargs: object) -> None:
        raise AssertionError(
            f"Offline guard triggered: deeplabv3_resnet50 called unexpectedly with {args}, {kwargs}"
        )

    monkeypatch.setattr(torch.hub, "load", _forbidden_hub_load)
    monkeypatch.setattr(
        torchvision.models.segmentation,
        "deeplabv3_resnet50",
        _forbidden_deeplab,
    )


def write_synthetic_pair(
    split_dir: Path,
    filename: str,
    seed_idx: int,
    width: int = 64,
    height: int = 48,
    raw_values: Sequence[int] = ALL_RAW_VALUES,
    mask_size: Optional[Tuple[int, int]] = None,
) -> Tuple[Path, Path]:
    """Create a deterministic, unique RGB image and 16-bit raw segmentation mask."""
    img_dir = split_dir / IMAGE_SUBDIR
    mask_dir = split_dir / MASK_SUBDIR
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    xs = np.arange(width, dtype=np.int64)[None, :]
    ys = np.arange(height, dtype=np.int64)[:, None]
    r = ((xs * 3 + seed_idx * 17) % 256).astype(np.uint8)
    g = ((ys * 5 + seed_idx * 31) % 256).astype(np.uint8)
    b = (((xs + ys) * 7 + seed_idx * 47) % 256).astype(np.uint8)
    rgb = np.stack(
        [
            np.broadcast_to(r, (height, width)),
            np.broadcast_to(g, (height, width)),
            np.broadcast_to(b, (height, width)),
        ],
        axis=-1,
    ).copy()
    # Stamp exact seed_idx bytes so every seed_idx produces a unique SHA-256 even on tiny sizes.
    rgb[0, 0, 0] = seed_idx & 0xFF
    rgb[0, 0, 1] = (seed_idx >> 8) & 0xFF
    rgb[0, 0, 2] = (seed_idx >> 16) & 0xFF

    img_path = img_dir / filename
    Image.fromarray(rgb, mode="RGB").save(img_path)

    mw, mh = mask_size if mask_size is not None else (width, height)
    palette_vals = np.array(list(raw_values), dtype=np.uint16)
    grid_indices = (
        np.arange(mh)[:, None] * mw + np.arange(mw)[None, :] + seed_idx
    ) % len(palette_vals)
    mask_arr = palette_vals[grid_indices].astype(np.uint16)

    mask_path = mask_dir / filename
    Image.fromarray(mask_arr).save(mask_path)

    return img_path, mask_path


def build_synthetic_dataset(
    root_dir: Path,
    counts: Optional[Mapping[str, int]] = None,
    width: int = 64,
    height: int = 48,
) -> Dict[str, Path]:
    """Create canonical train/val/test splits populated with unique valid pairs."""
    split_counts = {"train": 3, "val": 2, "test": 2} if counts is None else dict(counts)
    paths: Dict[str, Path] = {"root": root_dir}
    seed_counter = 1

    for split in SPLIT_ORDER:
        if split not in split_counts:
            continue
        split_dir = root_dir.joinpath(*CANONICAL_SPLIT_RELPATHS[split])
        (split_dir / IMAGE_SUBDIR).mkdir(parents=True, exist_ok=True)
        (split_dir / MASK_SUBDIR).mkdir(parents=True, exist_ok=True)
        for idx in range(split_counts[split]):
            write_synthetic_pair(
                split_dir=split_dir,
                filename=f"{idx:04d}.png",
                seed_idx=seed_counter,
                width=width,
                height=height,
            )
            seed_counter += 1
        paths[split] = split_dir

    return paths


def build_valid_pdf_bytes(text: str = "ORTPS Terrain Documentation") -> bytes:
    """Construct a minimal valid PDF 1.4 file with a /FlateDecode stream."""
    content_stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET\n".encode("ascii")
    compressed = zlib.compress(content_stream)
    parts = [
        b"%PDF-1.4\n",
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>\nendobj\n",
        f"4 0 obj\n<< /Filter /FlateDecode /Length {len(compressed)} >>\nstream\n".encode("ascii")
        + compressed
        + b"\nendstream\nendobj\n",
        b"%%EOF\n",
    ]
    return b"".join(parts)


def build_corrupted_pdf_bytes() -> bytes:
    """Construct a PDF 1.4 file with UTF-8-mangled /FlateDecode stream bytes."""
    bad_stream = b"\xef\xbf\xbdcorrupted-zlib-payload\xef\xbf\xbd\x00\xff"
    parts = [
        b"%PDF-1.4\n",
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        f"2 0 obj\n<< /Filter /FlateDecode /Length {len(bad_stream)} >>\nstream\n".encode("ascii")
        + bad_stream
        + b"\nendstream\nendobj\n",
        b"%%EOF\n",
    ]
    return b"".join(parts)
