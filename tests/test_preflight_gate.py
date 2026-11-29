"""Integration tests confirming pre-flight gate blocks invalid runs before model loading."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch

from dataset_contract import DATASET_ROOT_ENV_VAR, IMAGE_SUBDIR, MASK_SUBDIR, REPO_ROOT
from tests.conftest import build_synthetic_dataset, write_synthetic_pair
from verify_dataset import DatasetVerificationError

ALL_GATED_SCRIPTS = [
    "train_segmentation.py",
    "train_segmentation_deeplabv3.py",
    "test_segmentation.py",
    "Offroad_Segmentation_Scripts/train_segmentation.py",
    "Offroad_Segmentation_Scripts/test_segmentation.py",
]


def _load_script_module(rel_script: str):
    script_path = REPO_ROOT / rel_script
    mod_name = "gate_" + rel_script.replace("/", "_").replace(".py", "")
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("rel_script", ALL_GATED_SCRIPTS)
@pytest.mark.parametrize(
    "corruption_mode",
    [
        "missing_mask",
        "dimension_mismatch",
        "unmapped_pixel",
        "wrong_split_counts",
        "cross_split_leak",
    ],
)
def test_scripts_block_corrupted_datasets_before_model_or_gpu_init(
    rel_script: str,
    corruption_mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Also guard torch.load and torch.cuda.is_available to prove gate runs first.
    def _forbidden_torch_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("torch.load must not be reached when pre-flight gate fails")

    def _forbidden_cuda_check() -> bool:
        raise AssertionError(
            "GPU device check must not be reached when pre-flight gate fails"
        )

    monkeypatch.setattr(torch, "load", _forbidden_torch_load)
    monkeypatch.setattr(torch.cuda, "is_available", _forbidden_cuda_check)

    ds_root = tmp_path / "dataset"
    paths = build_synthetic_dataset(ds_root, counts={"train": 3, "val": 2, "test": 2})

    is_eval_script = "test_segmentation" in rel_script
    target_split = "test" if is_eval_script else "train"

    argv = ["--dataset-root", str(ds_root), "--allow-custom-counts"]

    if corruption_mode == "missing_mask":
        (paths[target_split] / MASK_SUBDIR / "0000.png").unlink()
    elif corruption_mode == "dimension_mismatch":
        write_synthetic_pair(
            paths[target_split],
            "0000.png",
            seed_idx=901,
            width=64,
            height=48,
            mask_size=(40, 30),
        )
    elif corruption_mode == "unmapped_pixel":
        write_synthetic_pair(
            paths[target_split],
            "0000.png",
            seed_idx=902,
            raw_values=(0, 600, 1234),
        )
    elif corruption_mode == "wrong_split_counts":
        argv = ["--dataset-root", str(ds_root)]  # Enforce 2857 / 317 / 1002
    elif corruption_mode == "cross_split_leak":
        # Leak an image from train into test -> must block BOTH train and test scripts!
        shutil.copyfile(
            paths["train"] / IMAGE_SUBDIR / "0000.png",
            paths["test"] / IMAGE_SUBDIR / "0000.png",
        )

    module = _load_script_module(rel_script)
    with pytest.raises(DatasetVerificationError):
        module.main(argv)


@pytest.mark.parametrize("rel_script", ALL_GATED_SCRIPTS)
def test_scripts_honor_dataset_root_env_var_and_fail_cleanly_in_cli_subprocess(
    rel_script: str,
    tmp_path: Path,
) -> None:
    empty_custom_root = tmp_path / "missing_splits_root"
    empty_custom_root.mkdir()

    env = dict(os.environ)
    env[DATASET_ROOT_ENV_VAR] = str(empty_custom_root)

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / rel_script)],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "Dataset verification failed" in proc.stderr
    assert "Remediation:" in proc.stderr
