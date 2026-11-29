"""Offline tests for tracked binary file validation and details.pdf corruption detection."""

from __future__ import annotations

from pathlib import Path
import subprocess
import zipfile

from PIL import Image
import numpy as np

from dataset_contract import REPO_ROOT
from tests.conftest import (
    build_corrupted_pdf_bytes,
    build_synthetic_dataset,
    build_valid_pdf_bytes,
)
import verify_dataset
from verify_dataset import (
    validate_binary_file,
    validate_pdf_file,
    verify_tracked_binaries,
)


def test_valid_tracked_binaries_pass_verification(tmp_path: Path) -> None:
    repo = tmp_path / "clean_repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)

    # Valid PDF with /FlateDecode zlib stream
    pdf_path = repo / "docs.pdf"
    pdf_path.write_bytes(build_valid_pdf_bytes("Clean Off-Road Documentation"))

    # Valid PNG asset
    png_path = repo / "diagram.png"
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8), mode="RGB").save(png_path)

    # Valid ZIP-backed .pth checkpoint
    ckpt_path = repo / "head.pth"
    with zipfile.ZipFile(ckpt_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("archive/version", "3\n")
        zf.writestr("archive/data.pkl", b"valid-bytes")

    subprocess.run(["git", "add", "docs.pdf", "diagram.png", "head.pth"], cwd=repo, check=True)

    section, errors = verify_tracked_binaries(repo)
    assert errors == []
    assert section["status"] == "passed"
    assert section["checked_count"] == 3

    rc = verify_dataset.main(
        ["--check-binaries-only", "--repo-root", str(repo), "--no-manifest"]
    )
    assert rc == 0


def test_corrupted_pdf_png_and_archive_streams_fail_verification(tmp_path: Path) -> None:
    repo = tmp_path / "corrupt_repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)

    bad_pdf = repo / "broken_guide.pdf"
    bad_pdf.write_bytes(build_corrupted_pdf_bytes())

    bad_png = repo / "broken_plot.png"
    bad_png.write_bytes(b"\x89PNG\r\n\x1a\ncorrupted-idat")

    bad_zip = repo / "broken_weights.pth"
    bad_zip.write_bytes(b"PK\x03\x04truncated-zip-archive")

    subprocess.run(
        ["git", "add", "broken_guide.pdf", "broken_plot.png", "broken_weights.pth"],
        cwd=repo,
        check=True,
    )

    section, errors = verify_tracked_binaries(repo)
    assert section["status"] == "failed"
    assert section["failed_count"] == 3
    assert len(errors) == 3

    # Also verify full CLI dataset run fails when dataset_root contains a corrupted PDF.
    ds_with_bad_pdf = tmp_path / "ds_with_bad_pdf"
    build_synthetic_dataset(ds_with_bad_pdf)
    (ds_with_bad_pdf / "corrupt_doc.pdf").write_bytes(build_corrupted_pdf_bytes())

    rc = verify_dataset.main(
        [
            "--dataset-root",
            str(ds_with_bad_pdf),
            "--allow-custom-counts",
            "--no-manifest",
        ]
    )
    assert rc == 1


def test_committed_details_pdf_corrupted_flate_streams_fail_verification() -> None:
    details_pdf = REPO_ROOT / "details.pdf"
    assert details_pdf.is_file()

    pdf_err = validate_pdf_file(details_pdf)
    assert pdf_err is not None
    assert "FlateDecode" in pdf_err

    bin_err = validate_binary_file(details_pdf)
    assert bin_err is not None

    rc = verify_dataset.main(
        ["--check-binaries-only", "--repo-root", str(REPO_ROOT), "--no-manifest"]
    )
    assert rc == 1
