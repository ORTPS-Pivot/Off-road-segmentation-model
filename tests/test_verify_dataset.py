"""Offline synthetic tests for standalone verifier CLI and manifest determinism."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest

from dataset_contract import IMAGE_SUBDIR, MASK_SUBDIR
from tests.conftest import build_synthetic_dataset, write_synthetic_pair
import verify_dataset
from verify_dataset import DatasetVerificationError


def test_cli_valid_dataset_exits_zero_and_writes_deterministic_manifest(
    tmp_path: Path,
) -> None:
    ds_a = tmp_path / "location_alpha"
    ds_b = tmp_path / "nested" / "location_beta"
    build_synthetic_dataset(ds_a, counts={"train": 3, "val": 2, "test": 2})
    build_synthetic_dataset(ds_b, counts={"train": 3, "val": 2, "test": 2})

    manifest_a1 = tmp_path / "manifest_a1.json"
    manifest_a2 = tmp_path / "manifest_a2.json"
    manifest_b = tmp_path / "manifest_b.json"

    rc_a1 = verify_dataset.main(
        [
            "--dataset-root",
            str(ds_a),
            "--allow-custom-counts",
            "--manifest-path",
            str(manifest_a1),
        ]
    )
    rc_a2 = verify_dataset.main(
        [
            "--dataset-root",
            str(ds_a),
            "--allow-custom-counts",
            "--manifest-path",
            str(manifest_a2),
        ]
    )
    rc_b = verify_dataset.main(
        [
            "--dataset-root",
            str(ds_b),
            "--allow-custom-counts",
            "--manifest-path",
            str(manifest_b),
        ]
    )

    assert rc_a1 == 0
    assert rc_a2 == 0
    assert rc_b == 0

    bytes_a1 = manifest_a1.read_bytes()
    bytes_a2 = manifest_a2.read_bytes()
    bytes_b = manifest_b.read_bytes()

    # Byte-for-byte deterministic across runs AND independent of parent temp directory path.
    assert bytes_a1 == bytes_a2
    assert bytes_a1 == bytes_b

    parsed = json.loads(bytes_a1.decode("utf-8"))
    assert parsed["status"] == "passed"
    assert parsed["split_counts"] == {"train": 3, "val": 2, "test": 2}
    assert parsed["summary"]["unique_image_hashes"] == 7
    assert parsed["summary"]["cross_split_leak_count"] == 0
    assert parsed["summary"]["duplicate_image_count"] == 0
    assert parsed["class_map"]["600"] == {"class_id": 6, "name": "Flowers"}


def test_cli_canonical_2857_317_1002_counts_pass_without_custom_flag(
    tmp_path: Path,
) -> None:
    ds_root = tmp_path / "canonical_ds"
    build_synthetic_dataset(
        ds_root,
        counts={"train": 2857, "val": 317, "test": 1002},
        width=16,
        height=16,
    )
    manifest_out = tmp_path / "canonical_manifest.json"

    rc = verify_dataset.main(
        [
            "--dataset-root",
            str(ds_root),
            "--manifest-path",
            str(manifest_out),
        ]
    )
    assert rc == 0
    parsed = json.loads(manifest_out.read_text(encoding="utf-8"))
    assert parsed["allow_custom_counts"] is False
    assert parsed["status"] == "passed"
    assert parsed["split_counts"] == {"train": 2857, "val": 317, "test": 1002}
    assert parsed["summary"]["total_pairs"] == 4176
    assert parsed["summary"]["unique_image_hashes"] == 4176


def test_enforces_canonical_split_counts_by_default_and_blocks_empty_splits(
    tmp_path: Path,
) -> None:
    ds_root = tmp_path / "ds"
    paths = build_synthetic_dataset(ds_root, counts={"train": 3, "val": 2, "test": 2})

    # Without --allow-custom-counts, non-canonical counts (3, 2, 2 vs 2857, 317, 1002) fail.
    with pytest.raises(DatasetVerificationError) as exc_info:
        verify_dataset.verify_dataset(dataset_root=ds_root, allow_custom_counts=False)
    categories = {e["category"] for e in exc_info.value.report["errors"]}
    assert "split_count_mismatch" in categories
    assert "2857" in str(exc_info.value)
    assert "--allow-custom-counts" in str(exc_info.value)

    # Even with --allow-custom-counts, a 0-pair split is blocked.
    for p in (paths["val"] / IMAGE_SUBDIR).iterdir():
        p.unlink()
    for p in (paths["val"] / MASK_SUBDIR).iterdir():
        p.unlink()

    rc = verify_dataset.main(
        ["--dataset-root", str(ds_root), "--allow-custom-counts"]
    )
    assert rc == 1


def test_blocks_missing_and_orphan_masks(tmp_path: Path) -> None:
    ds_root = tmp_path / "ds"
    paths = build_synthetic_dataset(ds_root)

    # Delete a mask in train -> missing mask.
    (paths["train"] / MASK_SUBDIR / "0001.png").unlink()
    # Add an extra mask in test -> orphan mask.
    shutil.copyfile(
        paths["test"] / MASK_SUBDIR / "0000.png",
        paths["test"] / MASK_SUBDIR / "9999_orphan.png",
    )

    with pytest.raises(DatasetVerificationError) as exc_info:
        verify_dataset.verify_dataset(dataset_root=ds_root, allow_custom_counts=True)

    errors = exc_info.value.report["errors"]
    pairing_msgs = [e["message"] for e in errors if e["category"] == "pairing_mismatch"]
    assert len(pairing_msgs) == 2
    assert any("0001.png" in m for m in pairing_msgs)
    assert any("9999_orphan.png" in m for m in pairing_msgs)


def test_blocks_corrupted_truncated_image_and_mask_streams(tmp_path: Path) -> None:
    ds_root = tmp_path / "ds"
    paths = build_synthetic_dataset(ds_root)

    (paths["train"] / IMAGE_SUBDIR / "0000.png").write_bytes(b"\x89PNG\r\n\x1a\ntrunc")
    (paths["val"] / MASK_SUBDIR / "0000.png").write_bytes(b"not-a-valid-png-mask")

    with pytest.raises(DatasetVerificationError) as exc_info:
        verify_dataset.verify_dataset(dataset_root=ds_root, allow_custom_counts=True)

    unreadable = [
        e for e in exc_info.value.report["errors"] if e["category"] == "unreadable_file"
    ]
    assert len(unreadable) == 2


def test_blocks_image_mask_dimension_mismatch_and_rgb_masks(tmp_path: Path) -> None:
    ds_root = tmp_path / "ds"
    paths = build_synthetic_dataset(ds_root, width=64, height=48)

    # Overwrite one pair in val with mismatched mask dimensions (32x24 vs 64x48).
    write_synthetic_pair(
        paths["val"],
        "0000.png",
        seed_idx=500,
        width=64,
        height=48,
        mask_size=(32, 24),
    )

    # Overwrite one mask in test with a 3-channel RGB array of matching WxH.
    rgb_mask = np.zeros((48, 64, 3), dtype=np.uint8)
    Image.fromarray(rgb_mask, mode="RGB").save(paths["test"] / MASK_SUBDIR / "0000.png")

    with pytest.raises(DatasetVerificationError) as exc_info:
        verify_dataset.verify_dataset(dataset_root=ds_root, allow_custom_counts=True)

    cats = {e["category"] for e in exc_info.value.report["errors"]}
    assert "dimension_mismatch" in cats
    assert "invalid_mask_shape" in cats


def test_blocks_unmapped_mask_pixel_values(tmp_path: Path) -> None:
    ds_root = tmp_path / "ds"
    paths = build_synthetic_dataset(ds_root)

    # Inject raw pixel values 42 and 9999 (outside the 11-class map) into a train mask.
    write_synthetic_pair(
        paths["train"],
        "0002.png",
        seed_idx=777,
        raw_values=(0, 42, 600, 9999),
    )

    with pytest.raises(DatasetVerificationError) as exc_info:
        verify_dataset.verify_dataset(dataset_root=ds_root, allow_custom_counts=True)

    unmapped_errs = [
        e
        for e in exc_info.value.report["errors"]
        if e["category"] == "unmapped_pixel_values"
    ]
    assert len(unmapped_errs) == 1
    assert "42" in unmapped_errs[0]["message"]
    assert "9999" in unmapped_errs[0]["message"]


def test_blocks_intra_split_duplicates_and_cross_split_sha256_leakage(
    tmp_path: Path,
) -> None:
    ds_root = tmp_path / "ds"
    paths = build_synthetic_dataset(ds_root)

    # 1. Intra-split duplicate inside train (0000.png bytes copied onto 0001.png).
    shutil.copyfile(
        paths["train"] / IMAGE_SUBDIR / "0000.png",
        paths["train"] / IMAGE_SUBDIR / "0001.png",
    )

    # 2. Cross-split leak from val into test (val/0000.png copied onto test/0001.png).
    shutil.copyfile(
        paths["val"] / IMAGE_SUBDIR / "0000.png",
        paths["test"] / IMAGE_SUBDIR / "0001.png",
    )

    with pytest.raises(DatasetVerificationError) as exc_info:
        verify_dataset.verify_dataset(dataset_root=ds_root, allow_custom_counts=True)

    report = exc_info.value.report
    assert report["summary"]["duplicate_image_count"] == 1
    assert report["summary"]["cross_split_leak_count"] == 1
    cats = {e["category"] for e in report["errors"]}
    assert "duplicate_image_in_split" in cats
    assert "cross_split_image_leakage" in cats
