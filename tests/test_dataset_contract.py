"""Unit tests for the shared 11-class dataset contract and script imports."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

import dataset_contract
from dataset_contract import (
    CLASS_NAMES,
    COLOR_PALETTE,
    DATASET_ROOT_ENV_VAR,
    EXPECTED_SPLIT_COUNTS,
    IMAGE_SUBDIR,
    LEGACY_DATASET_ROOT_ENV_VAR,
    MASK_SUBDIR,
    N_CLASSES,
    REPO_ROOT,
    VALUE_MAP,
    convert_mask,
    discover_paired_files,
    mask_to_color,
    resolve_dataset_paths,
)
from tests.conftest import ALL_RAW_VALUES, write_synthetic_pair


def _load_module_from_path(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_canonical_eleven_class_taxonomy() -> None:
    expected = {
        0: 0,
        100: 1,
        200: 2,
        300: 3,
        500: 4,
        550: 5,
        600: 6,
        700: 7,
        800: 8,
        7100: 9,
        10000: 10,
    }
    assert VALUE_MAP == expected
    assert N_CLASSES == 11
    assert len(CLASS_NAMES) == 11
    assert CLASS_NAMES[6] == "Flowers"
    assert COLOR_PALETTE.shape == (11, 3)
    assert EXPECTED_SPLIT_COUNTS == {"train": 2857, "val": 317, "test": 1002}


def test_convert_mask_maps_all_eleven_raw_values_and_rejects_unmapped() -> None:
    raw_row = np.array([list(ALL_RAW_VALUES)], dtype=np.uint16)
    converted = np.asarray(convert_mask(Image.fromarray(raw_row)))
    assert converted.dtype == np.uint8
    assert converted.tolist() == [list(range(11))]

    colored = mask_to_color(converted)
    assert colored.shape == (1, 11, 3)
    assert colored[0, 6].tolist() == [255, 0, 255]  # Flowers

    bad_mask = np.array([[0, 100, 999]], dtype=np.uint16)
    with pytest.raises(ValueError, match="Unmapped raw mask pixel values"):
        convert_mask(bad_mask)

    rgb_mask = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="2D single-channel"):
        convert_mask(rgb_mask)


def test_discover_paired_files_sorts_and_enforces_exact_pairing(tmp_path: Path) -> None:
    split_dir = tmp_path / "train"
    # Create files in reverse order to verify deterministic sorting.
    for idx, name in enumerate(["0010.png", "0002.png", "0001.png"], start=1):
        write_synthetic_pair(split_dir, name, seed_idx=idx)

    assert discover_paired_files(split_dir) == ["0001.png", "0002.png", "0010.png"]

    # Remove one mask -> missing mask detected.
    (split_dir / MASK_SUBDIR / "0002.png").unlink()
    with pytest.raises(ValueError, match="missing masks"):
        discover_paired_files(split_dir)

    # Restore mask and add an orphan mask -> orphan mask detected.
    write_synthetic_pair(split_dir, "0002.png", seed_idx=99)
    (split_dir / MASK_SUBDIR / "orphan.png").write_bytes(b"mask")
    with pytest.raises(ValueError, match="orphan mask"):
        discover_paired_files(split_dir)


def test_resolve_dataset_paths_cli_and_env_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli_root = tmp_path / "cli_root"
    env_root = tmp_path / "env_root"
    legacy_root = tmp_path / "legacy_root"
    for r in (cli_root, env_root, legacy_root):
        r.mkdir()

    # Default resolves to REPO_ROOT.
    default_paths = resolve_dataset_paths()
    assert default_paths["root"] == REPO_ROOT

    # Legacy fallback env var.
    monkeypatch.setenv(LEGACY_DATASET_ROOT_ENV_VAR, str(legacy_root))
    assert resolve_dataset_paths()["root"] == legacy_root.resolve()

    # Primary ORTPS_DATASET_ROOT overrides legacy env var.
    monkeypatch.setenv(DATASET_ROOT_ENV_VAR, str(env_root))
    env_paths = resolve_dataset_paths()
    assert env_paths["root"] == env_root.resolve()
    assert env_paths["train"] == (
        env_root / "Offroad_Segmentation_Training_Dataset" / "train"
    ).resolve()
    assert env_paths["val"] == (
        env_root / "Offroad_Segmentation_Training_Dataset" / "val"
    ).resolve()
    assert env_paths["test"] == (
        env_root / "Offroad_Segmentation_testImages"
    ).resolve()

    # Explicit --dataset-root argument overrides environment variables.
    cli_paths = resolve_dataset_paths(dataset_root=cli_root)
    assert cli_paths["root"] == cli_root.resolve()


@pytest.mark.parametrize(
    "rel_script",
    [
        "train_segmentation.py",
        "train_segmentation_deeplabv3.py",
        "test_segmentation.py",
        "visualize.py",
        "Offroad_Segmentation_Scripts/train_segmentation.py",
        "Offroad_Segmentation_Scripts/test_segmentation.py",
        "Offroad_Segmentation_Scripts/visualize.py",
    ],
)
def test_all_root_and_legacy_scripts_import_shared_eleven_class_map(
    rel_script: str,
) -> None:
    script_path = REPO_ROOT / rel_script
    mod_name = "loaded_" + rel_script.replace("/", "_").replace(".py", "")
    module = _load_module_from_path(mod_name, script_path)

    assert module.value_map is dataset_contract.VALUE_MAP
    assert module.value_map[600] == 6
    assert module.n_classes == 11


def test_legacy_scripts_metrics_and_mask_dataset_use_eleven_classes_and_sorted_ids(
    tmp_path: Path,
) -> None:
    split_dir = tmp_path / "split"
    for idx, fname in enumerate(["b_frame.png", "a_frame.png"], start=1):
        write_synthetic_pair(split_dir, fname, seed_idx=idx)

    for rel_script in (
        "train_segmentation.py",
        "train_segmentation_deeplabv3.py",
        "test_segmentation.py",
        "Offroad_Segmentation_Scripts/train_segmentation.py",
        "Offroad_Segmentation_Scripts/test_segmentation.py",
    ):
        mod = _load_module_from_path(
            "ds_" + rel_script.replace("/", "_").replace(".py", ""),
            REPO_ROOT / rel_script,
        )
        ds = mod.MaskDataset(str(split_dir))
        ids = getattr(ds, "data_ids", None) or getattr(ds, "ids")
        assert ids == ["a_frame.png", "b_frame.png"]
        sample = ds[0]
        mask_pil = sample[1]
        arr = np.asarray(mask_pil)
        assert 6 in set(np.unique(arr).tolist())  # Class 6 (Flowers, raw 600)

    # Confirm legacy compute_iou evaluates class index 10 (11th class) properly.
    legacy_train = _load_module_from_path(
        "legacy_train_check",
        REPO_ROOT / "Offroad_Segmentation_Scripts/train_segmentation.py",
    )
    logits = torch.full((1, 11, 4, 4), -10.0)
    logits[:, 10, :, :] = 10.0  # Predict Sky (class 10)
    target = torch.full((1, 4, 4), 10, dtype=torch.long)
    iou = legacy_train.compute_iou(logits, target)
    assert np.isclose(iou, 1.0)
