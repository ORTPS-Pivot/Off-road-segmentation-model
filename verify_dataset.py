"""Standalone dataset verifier CLI and pre-training/pre-evaluation gate.

Validates dataset split counts, deterministic sorted Color_Images/Segmentation
pairings, full image and mask decoding, matching dimensions, 11-class raw pixel
vocabulary, intra/cross-split SHA-256 duplicate/leakage freedom, and tracked
binary file health (including PDF /FlateDecode zlib stream integrity), then
writes a byte-for-byte deterministic JSON verification manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from dataset_contract import (
    CLASS_NAMES,
    DATASET_ROOT_ENV_VAR,
    EXPECTED_SPLIT_COUNTS,
    IMAGE_SUBDIR,
    MASK_SUBDIR,
    REPO_ROOT,
    SPLIT_ORDER,
    VALID_RAW_MASK_VALUES,
    VALUE_MAP,
    PathLike,
    resolve_dataset_paths,
    resolve_dataset_root,
)

MANIFEST_FILENAME: str = "dataset_verification_manifest.json"
MANIFEST_ENV_VAR: str = "ORTPS_VERIFICATION_MANIFEST"

BINARY_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif", ".webp"}
)
BINARY_ARCHIVE_EXTENSIONS: frozenset[str] = frozenset({".zip", ".pth", ".pt"})
BINARY_EXTENSIONS: frozenset[str] = (
    BINARY_IMAGE_EXTENSIONS | BINARY_ARCHIVE_EXTENSIONS | frozenset({".pdf", ".onnx"})
)
IGNORED_SCAN_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)


class DatasetVerificationError(ValueError):
    """Raised when pre-flight dataset or binary verification fails."""

    def __init__(self, message: str, report: Dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _to_rel_posix(path: Path, base_root: Path) -> str:
    resolved_path = path.resolve()
    resolved_base = base_root.resolve()
    try:
        return resolved_path.relative_to(resolved_base).as_posix()
    except ValueError:
        return resolved_path.name


def _extract_pdf_stream_dict(data: bytes, close_dict_pos: int) -> bytes:
    """Walk balanced PDF ``<<`` ... ``>>`` delimiters backwards from ``close_dict_pos``."""
    pos = close_dict_pos
    depth = 0
    while pos >= 0:
        if data[pos : pos + 2] == b">>":
            depth += 1
            pos -= 2
            continue
        if data[pos : pos + 2] == b"<<":
            depth -= 1
            if depth == 0:
                return data[pos + 2 : close_dict_pos]
            pos -= 2
            continue
        pos -= 1
    return b""


def _decompress_pdf_flate_stream(raw_stream: bytes) -> None:
    """Decompress a PDF /FlateDecode stream or raise ``zlib.error``."""
    candidates = [raw_stream]
    stripped = raw_stream.rstrip(b"\r\n")
    if stripped != raw_stream:
        candidates.append(stripped)
    if raw_stream.endswith(b"\r\n"):
        candidates.append(raw_stream[:-2])
    elif raw_stream.endswith(b"\n") or raw_stream.endswith(b"\r"):
        candidates.append(raw_stream[:-1])

    last_exc: Optional[Exception] = None
    for buf in candidates:
        for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
            try:
                zlib.decompress(buf, wbits)
                return
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
    if last_exc is not None:
        raise last_exc
    raise zlib.error("Unable to decompress empty /FlateDecode stream")


def validate_pdf_file(path: Path) -> Optional[str]:
    """Validate PDF structure and decompress all /FlateDecode streams.

    Returns ``None`` if valid, or a descriptive error string if corrupted.
    """
    try:
        data = path.read_bytes()
    except OSError as exc:
        return f"Unable to read PDF file: {exc}"

    if len(data) < 16 or not data[:1024].lstrip().startswith(b"%PDF-"):
        return "Missing '%PDF-' file header"

    if b"%%EOF" not in data[-4096:] and b"%%EOF" not in data:
        return "Missing '%%EOF' trailer marker"

    if not re.search(rb"\b\d+\s+\d+\s+obj\b", data):
        return "PDF contains no indirect objects"

    stream_pattern = re.compile(rb">>([ \t\r\n]*)stream(?:\r\n|\n)")
    flate_checked = 0
    corrupt_streams: List[str] = []

    for stream_idx, match in enumerate(stream_pattern.finditer(data)):
        dict_bytes = _extract_pdf_stream_dict(data, match.start())
        if b"/FlateDecode" not in dict_bytes:
            continue

        # Skip streams where ASCII85/ASCIIHex precedes FlateDecode in a filter array.
        filter_array = re.search(rb"/Filter\s*\[(.*?)\]", dict_bytes, re.S)
        if filter_array:
            first_filter = filter_array.group(1).strip().split()
            if first_filter and not first_filter[0].startswith(b"/FlateDecode"):
                continue

        flate_checked += 1
        stream_start = match.end()
        endstream_pos = data.find(b"endstream", stream_start)
        if endstream_pos == -1:
            corrupt_streams.append(f"stream #{stream_idx}: missing 'endstream'")
            continue

        # Prefer direct integer /Length when present and bounded by endstream.
        raw_candidates: List[bytes] = []
        len_match = re.search(rb"/Length\s+(\d+)(?!\s+\d+\s+R)\b", dict_bytes)
        if len_match:
            declared_len = int(len_match.group(1))
            if 0 <= declared_len <= (endstream_pos - stream_start):
                raw_candidates.append(data[stream_start : stream_start + declared_len])
        raw_candidates.append(data[stream_start:endstream_pos])

        decompressed = False
        last_err = ""
        for raw_buf in raw_candidates:
            try:
                _decompress_pdf_flate_stream(raw_buf)
                decompressed = True
                break
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)

        if not decompressed:
            corrupt_streams.append(f"stream #{stream_idx}: {last_err}")

    if corrupt_streams:
        preview = "; ".join(corrupt_streams[:3])
        return (
            f"Failed /FlateDecode zlib decompression in {len(corrupt_streams)}/"
            f"{flate_checked} compressed PDF stream(s) ({preview})"
        )

    return None


def validate_binary_file(path: Path) -> Optional[str]:
    """Validate integrity of a binary asset file.

    Returns ``None`` if healthy, or an error description string if corrupted.
    """
    if not path.is_file():
        return "File does not exist or is not a regular file"

    try:
        size = path.stat().st_size
    except OSError as exc:
        return f"Unable to stat binary file: {exc}"

    if size == 0:
        return "Binary file is empty (0 bytes)"

    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return validate_pdf_file(path)

    if suffix in BINARY_IMAGE_EXTENSIONS:
        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                img.load()
                if img.size[0] <= 0 or img.size[1] <= 0:
                    return f"Invalid image dimensions {img.size}"
        except Exception as exc:  # noqa: BLE001
            return f"Corrupted or unreadable image stream: {exc}"
        return None

    if suffix in BINARY_ARCHIVE_EXTENSIONS:
        try:
            with path.open("rb") as handle:
                magic = handle.read(4)
        except OSError as exc:
            return f"Unable to read archive header: {exc}"

        if suffix == ".zip" or magic == b"PK\x03\x04":
            try:
                with zipfile.ZipFile(path, "r") as zf:
                    bad_member = zf.testzip()
                    if bad_member is not None:
                        return f"CRC/decompression error in archive member '{bad_member}'"
            except Exception as exc:  # noqa: BLE001
                return f"Corrupted ZIP/checkpoint archive: {exc}"
            return None

        # Legacy pickle-based PyTorch checkpoint starts with protocol opcode \x80.
        if suffix in {".pth", ".pt"} and magic[:1] == b"\x80":
            return None

        return f"Unrecognized archive/checkpoint header bytes {magic!r}"

    return None


def _discover_binary_files(
    root_dir: Path,
    excluded_dirs: Sequence[Path] = (),
) -> List[Path]:
    """Discover tracked (or non-dataset) binary files under ``root_dir``."""
    resolved_root = root_dir.resolve()
    excluded_resolved = [p.resolve() for p in excluded_dirs if p.exists()]

    def _is_excluded(candidate: Path) -> bool:
        resolved = candidate.resolve()
        for excl in excluded_resolved:
            if resolved == excl or excl in resolved.parents:
                return True
        return False

    discovered: List[Path] = []
    git_marker = resolved_root / ".git"
    used_git = False

    if git_marker.exists():
        try:
            proc = subprocess.run(
                ["git", "-C", str(resolved_root), "ls-files", "-z"],
                check=True,
                capture_output=True,
            )
            used_git = True
            for raw_rel in proc.stdout.split(b"\x00"):
                if not raw_rel:
                    continue
                rel_str = raw_rel.decode("utf-8", errors="surrogateescape")
                candidate = resolved_root / rel_str
                if (
                    candidate.is_file()
                    and candidate.suffix.lower() in BINARY_EXTENSIONS
                    and not _is_excluded(candidate)
                ):
                    discovered.append(candidate)
        except (OSError, subprocess.SubprocessError):
            used_git = False

    if not used_git and resolved_root.is_dir():
        for dirpath, dirnames, filenames in os.walk(resolved_root):
            current_dir = Path(dirpath)
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in IGNORED_SCAN_DIRS
                and not _is_excluded(current_dir / d)
            )
            for fname in sorted(filenames):
                candidate = current_dir / fname
                if (
                    candidate.suffix.lower() in BINARY_EXTENSIONS
                    and not _is_excluded(candidate)
                ):
                    discovered.append(candidate)

    return sorted(discovered, key=lambda p: _to_rel_posix(p, resolved_root))


def verify_tracked_binaries(
    root_dir: PathLike = REPO_ROOT,
    excluded_dirs: Sequence[Path] = (),
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Verify tracked binary files under ``root_dir``.

    Returns ``(binary_report_section, errors_list)``.
    """
    resolved_root = Path(root_dir).expanduser().resolve()
    files = _discover_binary_files(resolved_root, excluded_dirs=excluded_dirs)
    records: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    for file_path in files:
        rel_posix = _to_rel_posix(file_path, resolved_root)
        err = validate_binary_file(file_path)
        sha256_hex = _sha256_file(file_path) if file_path.is_file() else ""
        if err is None:
            records.append(
                {
                    "file": rel_posix,
                    "sha256": sha256_hex,
                    "status": "passed",
                }
            )
        else:
            records.append(
                {
                    "error": err,
                    "file": rel_posix,
                    "sha256": sha256_hex,
                    "status": "failed",
                }
            )
            errors.append(
                {
                    "category": "corrupted_binary_file",
                    "message": f"Tracked binary file '{rel_posix}' failed validation: {err}.",
                    "remediation": (
                        f"Re-export and re-commit '{rel_posix}' as a clean binary stream "
                        f"(avoid text/UTF-8 re-encoding or truncated uploads)."
                    ),
                    "split": None,
                    "target": rel_posix,
                }
            )

    section = {
        "checked_count": len(records),
        "failed_count": len(errors),
        "files": records,
        "status": "passed" if not errors else "failed",
    }
    return section, errors


def _format_error_message(report: Dict[str, Any]) -> str:
    errors: List[Dict[str, Any]] = report.get("errors", [])
    lines = [
        f"Dataset verification failed with {len(errors)} error(s):",
    ]
    for idx, item in enumerate(errors[:25], start=1):
        split_prefix = f"[{item['split']}] " if item.get("split") else ""
        lines.append(
            f"  {idx}. {split_prefix}({item['category']}) {item['message']}\n"
            f"     Remediation: {item['remediation']}"
        )
    if len(errors) > 25:
        lines.append(f"  ... and {len(errors) - 25} additional error(s) in manifest.")
    return "\n".join(lines)


def serialize_manifest(report: Dict[str, Any]) -> str:
    """Serialize verification report into canonical deterministic JSON."""
    payload = dict(report)
    payload.pop("manifest_sha256", None)
    canonical_body = json.dumps(payload, indent=2, sort_keys=True)
    payload["manifest_sha256"] = _sha256_bytes(canonical_body.encode("utf-8"))
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def write_manifest(report: Dict[str, Any], manifest_path: PathLike) -> Path:
    """Write deterministic JSON manifest to ``manifest_path`` and update ``manifest_sha256``."""
    target = Path(manifest_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    rendered = serialize_manifest(report)
    parsed = json.loads(rendered)
    report["manifest_sha256"] = parsed["manifest_sha256"]
    target.write_text(rendered, encoding="utf-8")
    return target


def resolve_manifest_path(
    dataset_root: Path,
    manifest_path: Optional[PathLike] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Path:
    """Resolve output path for the JSON verification manifest."""
    if manifest_path is not None and str(manifest_path).strip():
        return Path(manifest_path).expanduser().resolve()

    environ = os.environ if env is None else env
    env_val = environ.get(MANIFEST_ENV_VAR, "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()

    return dataset_root / MANIFEST_FILENAME


def _verify_single_split(
    split: str,
    split_dir: Path,
    base_root: Path,
    allow_custom_counts: bool,
    expected_counts: Mapping[str, int],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Verify a single dataset split and return ``(split_report, errors)``."""
    errors: List[Dict[str, Any]] = []
    expected_count = expected_counts.get(split)
    split_rel = _to_rel_posix(split_dir, base_root)

    class_pixel_counts: Dict[str, int] = {
        str(raw_val): 0 for raw_val in sorted(VALUE_MAP.keys())
    }
    records: List[Dict[str, Any]] = []

    if not split_dir.is_dir():
        errors.append(
            {
                "category": "missing_split",
                "message": f"Split directory '{split_dir}' does not exist.",
                "remediation": (
                    f"Extract the '{split}' split into '{split_dir}' with "
                    f"'{IMAGE_SUBDIR}/' and '{MASK_SUBDIR}/' subfolders, or set "
                    f"--dataset-root / {DATASET_ROOT_ENV_VAR}."
                ),
                "split": split,
                "target": split_rel,
            }
        )
        return (
            {
                "class_pixel_counts": class_pixel_counts,
                "expected_count": expected_count,
                "pair_count": 0,
                "records": records,
                "split_relpath": split_rel,
                "status": "failed",
            },
            errors,
        )

    image_dir = split_dir / IMAGE_SUBDIR
    mask_dir = split_dir / MASK_SUBDIR
    missing_subdirs = [
        sub.name for sub in (image_dir, mask_dir) if not sub.is_dir()
    ]
    if missing_subdirs:
        errors.append(
            {
                "category": "missing_split",
                "message": (
                    f"Split '{split}' is missing required subdirectory(ies): "
                    f"{missing_subdirs} under '{split_dir}'."
                ),
                "remediation": (
                    f"Create '{IMAGE_SUBDIR}/' and '{MASK_SUBDIR}/' inside "
                    f"'{split_dir}' and populate matching image/mask files."
                ),
                "split": split,
                "target": split_rel,
            }
        )
        return (
            {
                "class_pixel_counts": class_pixel_counts,
                "expected_count": expected_count,
                "pair_count": 0,
                "records": records,
                "split_relpath": split_rel,
                "status": "failed",
            },
            errors,
        )

    image_entries = sorted(os.listdir(image_dir))
    mask_entries = sorted(os.listdir(mask_dir))

    non_file_entries = sorted(
        [f"{IMAGE_SUBDIR}/{n}" for n in image_entries if not (image_dir / n).is_file()]
        + [f"{MASK_SUBDIR}/{n}" for n in mask_entries if not (mask_dir / n).is_file()]
    )
    if non_file_entries:
        errors.append(
            {
                "category": "pairing_mismatch",
                "message": (
                    f"Split '{split}' contains non-file entries: {non_file_entries[:10]}."
                ),
                "remediation": (
                    f"Remove nested directories or special files from "
                    f"'{image_dir}' and '{mask_dir}'."
                ),
                "split": split,
                "target": split_rel,
            }
        )

    image_files = [n for n in image_entries if (image_dir / n).is_file()]
    mask_files = [n for n in mask_entries if (mask_dir / n).is_file()]

    image_set = set(image_files)
    mask_set = set(mask_files)
    missing_masks = sorted(image_set - mask_set)
    orphan_masks = sorted(mask_set - image_set)

    if missing_masks:
        errors.append(
            {
                "category": "pairing_mismatch",
                "message": (
                    f"Split '{split}' has {len(missing_masks)} image(s) without matching "
                    f"masks in '{MASK_SUBDIR}/': {missing_masks[:10]}."
                ),
                "remediation": (
                    f"Add matching segmentation mask files in '{mask_dir}' or remove "
                    f"unpaired images from '{image_dir}'."
                ),
                "split": split,
                "target": _to_rel_posix(mask_dir, base_root),
            }
        )

    if orphan_masks:
        errors.append(
            {
                "category": "pairing_mismatch",
                "message": (
                    f"Split '{split}' has {len(orphan_masks)} orphan mask(s) without "
                    f"matching images in '{IMAGE_SUBDIR}/': {orphan_masks[:10]}."
                ),
                "remediation": (
                    f"Add matching color images in '{image_dir}' or remove orphan "
                    f"masks from '{mask_dir}'."
                ),
                "split": split,
                "target": _to_rel_posix(image_dir, base_root),
            }
        )

    paired_names = sorted(image_set & mask_set)
    pair_count = len(paired_names)

    if pair_count == 0:
        errors.append(
            {
                "category": "split_count_mismatch",
                "message": f"Split '{split}' contains 0 valid image/mask pairs.",
                "remediation": (
                    f"Populate '{split_dir}' with paired '{IMAGE_SUBDIR}/' and "
                    f"'{MASK_SUBDIR}/' samples before running."
                ),
                "split": split,
                "target": split_rel,
            }
        )
    elif not allow_custom_counts and expected_count is not None and pair_count != expected_count:
        errors.append(
            {
                "category": "split_count_mismatch",
                "message": (
                    f"Split '{split}' has {pair_count} paired sample(s), "
                    f"expected {expected_count}."
                ),
                "remediation": (
                    f"Verify the complete '{split}' archive ({expected_count} pairs) "
                    f"was extracted, or pass --allow-custom-counts when intentionally "
                    f"running on a custom dataset subset."
                ),
                "split": split,
                "target": split_rel,
            }
        )

    for name in paired_names:
        img_path = image_dir / name
        mask_path = mask_dir / name
        img_rel = _to_rel_posix(img_path, base_root)
        mask_rel = _to_rel_posix(mask_path, base_root)

        try:
            img_sha256 = _sha256_file(img_path)
        except OSError as exc:
            errors.append(
                {
                    "category": "unreadable_file",
                    "message": f"Cannot read image bytes '{img_rel}': {exc}.",
                    "remediation": f"Replace or re-extract corrupted file '{img_rel}'.",
                    "split": split,
                    "target": img_rel,
                }
            )
            continue

        try:
            mask_sha256 = _sha256_file(mask_path)
        except OSError as exc:
            errors.append(
                {
                    "category": "unreadable_file",
                    "message": f"Cannot read mask bytes '{mask_rel}': {exc}.",
                    "remediation": f"Replace or re-extract corrupted file '{mask_rel}'.",
                    "split": split,
                    "target": mask_rel,
                }
            )
            continue

        img_size: Optional[Tuple[int, int]] = None
        try:
            with Image.open(img_path) as im:
                im.load()
                rgb = im.convert("RGB")
                img_size = rgb.size
            if img_size[0] <= 0 or img_size[1] <= 0:
                raise ValueError(f"Non-positive image dimensions {img_size}")
        except Exception as exc:  # noqa: BLE001
            errors.append(
                {
                    "category": "unreadable_file",
                    "message": f"Failed to decode color image '{img_rel}': {exc}.",
                    "remediation": (
                        f"Re-extract or re-encode '{img_rel}' as a valid RGB image."
                    ),
                    "split": split,
                    "target": img_rel,
                }
            )

        mask_size: Optional[Tuple[int, int]] = None
        mask_arr: Optional[np.ndarray] = None
        try:
            with Image.open(mask_path) as mk:
                mk.load()
                mask_size = mk.size
                mask_arr = np.asarray(mk)
            if mask_size[0] <= 0 or mask_size[1] <= 0:
                raise ValueError(f"Non-positive mask dimensions {mask_size}")
        except Exception as exc:  # noqa: BLE001
            errors.append(
                {
                    "category": "unreadable_file",
                    "message": f"Failed to decode segmentation mask '{mask_rel}': {exc}.",
                    "remediation": (
                        f"Re-extract or re-encode '{mask_rel}' as a valid single-channel PNG mask."
                    ),
                    "split": split,
                    "target": mask_rel,
                }
            )

        if img_size is None or mask_size is None or mask_arr is None:
            continue

        if img_size != mask_size:
            errors.append(
                {
                    "category": "dimension_mismatch",
                    "message": (
                        f"Dimension mismatch for '{name}' in split '{split}': "
                        f"image is {img_size[0]}x{img_size[1]} (WxH) but mask is "
                        f"{mask_size[0]}x{mask_size[1]} (WxH)."
                    ),
                    "remediation": (
                        f"Resize or regenerate '{mask_rel}' to match '{img_rel}' "
                        f"({img_size[0]}x{img_size[1]})."
                    ),
                    "split": split,
                    "target": mask_rel,
                }
            )

        if mask_arr.ndim != 2:
            errors.append(
                {
                    "category": "invalid_mask_shape",
                    "message": (
                        f"Segmentation mask '{mask_rel}' has {mask_arr.ndim} dimensions "
                        f"(shape {mask_arr.shape}); expected a 2D single-channel mask."
                    ),
                    "remediation": (
                        f"Export '{mask_rel}' as a single-channel 2D integer mask "
                        f"containing raw 11-class terrain values."
                    ),
                    "split": split,
                    "target": mask_rel,
                }
            )
            continue

        unique_vals, counts = np.unique(mask_arr, return_counts=True)
        raw_vals_list = [int(v) for v in unique_vals.tolist()]
        unmapped_vals = [v for v in raw_vals_list if v not in VALID_RAW_MASK_VALUES]

        if unmapped_vals:
            allowed_sorted = sorted(VALID_RAW_MASK_VALUES)
            errors.append(
                {
                    "category": "unmapped_pixel_values",
                    "message": (
                        f"Mask '{mask_rel}' contains unmapped raw pixel value(s) "
                        f"{unmapped_vals}; allowed 11-class values are {allowed_sorted}."
                    ),
                    "remediation": (
                        f"Remap invalid label values in '{mask_rel}' to the shared "
                        f"11-class terrain map (0, 100, 200, 300, 500, 550, 600, "
                        f"700, 800, 7100, 10000)."
                    ),
                    "split": split,
                    "target": mask_rel,
                }
            )

        for raw_v, px_count in zip(raw_vals_list, counts.tolist()):
            if raw_v in VALID_RAW_MASK_VALUES:
                class_pixel_counts[str(raw_v)] += int(px_count)

        records.append(
            {
                "height": int(img_size[1]),
                "id": name,
                "image_relpath": img_rel,
                "image_sha256": img_sha256,
                "mask_relpath": mask_rel,
                "mask_sha256": mask_sha256,
                "raw_classes_present": raw_vals_list,
                "width": int(img_size[0]),
            }
        )

    split_report = {
        "class_pixel_counts": class_pixel_counts,
        "expected_count": expected_count,
        "pair_count": pair_count,
        "records": records,
        "split_relpath": split_rel,
        "status": "passed" if not errors else "failed",
    }
    return split_report, errors


def verify_dataset(
    dataset_root: Optional[PathLike] = None,
    splits: Sequence[str] = SPLIT_ORDER,
    allow_custom_counts: bool = False,
    expected_counts: Optional[Mapping[str, int]] = None,
    split_dir_overrides: Optional[Mapping[str, PathLike]] = None,
    check_binaries: bool = False,
    binary_root: Optional[PathLike] = None,
    manifest_path: Optional[PathLike] = None,
    write_report: bool = True,
    raise_on_error: bool = True,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Run full dataset & optional tracked-binary verification.

    Produces a deterministic JSON verification report and raises
    ``DatasetVerificationError`` when ``raise_on_error=True`` and any check fails.
    """
    resolved_paths = resolve_dataset_paths(dataset_root=dataset_root, env=env)
    root_path = resolved_paths["root"]
    target_counts = dict(EXPECTED_SPLIT_COUNTS if expected_counts is None else expected_counts)

    ordered_splits = list(splits)
    for sp in ordered_splits:
        if sp not in EXPECTED_SPLIT_COUNTS:
            raise ValueError(
                f"Unsupported split '{sp}'. Expected subset of {list(SPLIT_ORDER)}."
            )

    split_dirs: Dict[str, Path] = {}
    for sp in ordered_splits:
        if split_dir_overrides and sp in split_dir_overrides:
            split_dirs[sp] = Path(split_dir_overrides[sp]).expanduser().resolve()
        else:
            split_dirs[sp] = resolved_paths[sp]

    all_errors: List[Dict[str, Any]] = []
    splits_report: Dict[str, Any] = {}
    split_counts: Dict[str, int] = {}

    for sp in ordered_splits:
        sp_report, sp_errors = _verify_single_split(
            split=sp,
            split_dir=split_dirs[sp],
            base_root=root_path,
            allow_custom_counts=allow_custom_counts,
            expected_counts=target_counts,
        )
        splits_report[sp] = sp_report
        split_counts[sp] = sp_report["pair_count"]
        all_errors.extend(sp_errors)

    # Compute intra-split duplicate and cross-split leakage via image SHA-256.
    hash_index: Dict[str, List[Tuple[str, str]]] = {}
    total_decoded_pairs = 0
    for sp in ordered_splits:
        for rec in splits_report[sp]["records"]:
            total_decoded_pairs += 1
            digest = rec["image_sha256"]
            hash_index.setdefault(digest, []).append((sp, rec["image_relpath"]))

    duplicate_image_count = 0
    cross_split_leak_count = 0

    for digest in sorted(hash_index.keys()):
        occurrences = hash_index[digest]
        if len(occurrences) <= 1:
            continue
        involved_splits = sorted({sp for sp, _ in occurrences})
        formatted_locs = [f"{sp}:{rel}" for sp, rel in occurrences]
        if len(involved_splits) > 1:
            cross_split_leak_count += 1
            all_errors.append(
                {
                    "category": "cross_split_image_leakage",
                    "message": (
                        f"Image SHA-256 '{digest[:16]}...' appears across multiple "
                        f"splits {involved_splits}: {formatted_locs}."
                    ),
                    "remediation": (
                        "Remove leaked duplicate images (and their paired masks) so "
                        "train, val, and test splits are strictly disjoint."
                    ),
                    "split": ",".join(involved_splits),
                    "target": occurrences[0][1],
                }
            )
            for sp in involved_splits:
                splits_report[sp]["status"] = "failed"
        else:
            duplicate_image_count += 1
            sp_only = involved_splits[0]
            all_errors.append(
                {
                    "category": "duplicate_image_in_split",
                    "message": (
                        f"Duplicate image SHA-256 '{digest[:16]}...' found {len(occurrences)} "
                        f"times within split '{sp_only}': {formatted_locs}."
                    ),
                    "remediation": (
                        f"Remove duplicate image/mask pairs within split '{sp_only}'."
                    ),
                    "split": sp_only,
                    "target": occurrences[0][1],
                }
            )
            splits_report[sp_only]["status"] = "failed"

    binary_section: Dict[str, Any] = {
        "checked_count": 0,
        "failed_count": 0,
        "files": [],
        "status": "skipped",
    }
    if check_binaries:
        bin_target = Path(binary_root).expanduser().resolve() if binary_root else root_path
        excluded_split_dirs = [
            p
            for sp_dir in (
                resolved_paths["train"],
                resolved_paths["val"],
                resolved_paths["test"],
                *split_dirs.values(),
            )
            for p in (sp_dir / IMAGE_SUBDIR, sp_dir / MASK_SUBDIR)
        ]
        binary_section, binary_errors = verify_tracked_binaries(
            root_dir=bin_target,
            excluded_dirs=excluded_split_dirs,
        )
        all_errors.extend(binary_errors)

    class_map_doc = {
        str(raw_val): {
            "class_id": class_id,
            "name": CLASS_NAMES[class_id],
        }
        for raw_val, class_id in sorted(VALUE_MAP.items())
    }

    status = "passed" if not all_errors else "failed"
    report: Dict[str, Any] = {
        "allow_custom_counts": bool(allow_custom_counts),
        "binary_checks": binary_section,
        "class_map": class_map_doc,
        "errors": all_errors,
        "schema_version": "1.0",
        "split_counts": split_counts,
        "splits": splits_report,
        "status": status,
        "summary": {
            "checked_splits": ordered_splits,
            "cross_split_leak_count": cross_split_leak_count,
            "duplicate_image_count": duplicate_image_count,
            "error_count": len(all_errors),
            "total_pairs": sum(split_counts.values()),
            "unique_image_hashes": len(hash_index),
        },
    }

    rendered = serialize_manifest(report)
    report["manifest_sha256"] = json.loads(rendered)["manifest_sha256"]

    if write_report:
        out_path = resolve_manifest_path(
            dataset_root=root_path,
            manifest_path=manifest_path,
            env=env,
        )
        # Only create manifest directory automatically when root_path exists or explicit path given.
        if manifest_path is not None or root_path.exists():
            write_manifest(report, out_path)

    if all_errors and raise_on_error:
        raise DatasetVerificationError(_format_error_message(report), report=report)

    return report


def add_dataset_cli_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach standard dataset root & pre-flight gate options to ``parser``."""
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help=(
            f"Root directory containing dataset splits (overrides "
            f"{DATASET_ROOT_ENV_VAR}; defaults to repository root)."
        ),
    )
    parser.add_argument(
        "--allow-custom-counts",
        action="store_true",
        help=(
            "Allow custom non-empty split sizes instead of enforcing canonical "
            "counts (2857 train, 317 val, 1002 test)."
        ),
    )
    parser.add_argument(
        "--manifest-path",
        type=str,
        default=None,
        help=(
            f"Path to write the deterministic JSON verification manifest "
            f"(defaults to <dataset-root>/{MANIFEST_FILENAME})."
        ),
    )
    parser.add_argument(
        "--check-binaries",
        action="store_true",
        help="Also validate tracked binary files in the dataset/repository root.",
    )
    return parser


def parse_script_args(
    parser: argparse.ArgumentParser,
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    """Parse CLI arguments safely from both standalone execution and pytest calls."""
    if argv is not None:
        return parser.parse_args(list(argv))

    prog_name = os.path.basename(sys.argv[0]) if sys.argv else ""
    if prog_name.startswith("pytest") or prog_name == "__main__.py" and "pytest" in sys.modules:
        return parser.parse_args([])

    return parser.parse_args(sys.argv[1:])


def run_preflight_gate(
    required_splits: Sequence[str],
    dataset_root: Optional[PathLike] = None,
    allow_custom_counts: bool = False,
    manifest_path: Optional[PathLike] = None,
    check_binaries: bool = False,
    split_dir_overrides: Optional[Mapping[str, PathLike]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Run automatic pre-training / pre-evaluation gate before model initialization.

    Always validates ``required_splits`` and includes any other canonical peer splits
    present under the resolved dataset root so cross-split SHA-256 leakage across
    ``train``, ``val``, and ``test`` is caught before backbone or GPU loading.
    """
    resolved = resolve_dataset_paths(dataset_root=dataset_root, env=env)
    required_set = set(required_splits)
    splits_to_check: List[str] = []

    for sp in SPLIT_ORDER:
        override_exists = (
            split_dir_overrides is not None
            and sp in split_dir_overrides
            and Path(split_dir_overrides[sp]).exists()
        )
        if sp in required_set or override_exists or resolved[sp].exists():
            splits_to_check.append(sp)

    report = verify_dataset(
        dataset_root=resolved["root"],
        splits=splits_to_check,
        allow_custom_counts=allow_custom_counts,
        split_dir_overrides=split_dir_overrides,
        check_binaries=check_binaries,
        manifest_path=manifest_path,
        write_report=True,
        raise_on_error=True,
        env=env,
    )
    checked_str = ", ".join(
        f"{sp}={report['split_counts'][sp]}" for sp in splits_to_check
    )
    print(f"Pre-flight dataset gate passed ({checked_str}).")
    return report


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone dataset and tracked-binary verifier for the "
            "Off-Road Terrain Perception System."
        )
    )
    add_dataset_cli_args(parser)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=list(SPLIT_ORDER),
        default=list(SPLIT_ORDER),
        help="Dataset splits to verify (default: train val test).",
    )
    parser.add_argument(
        "--no-manifest",
        action="store_true",
        help="Skip writing the JSON verification manifest to disk.",
    )
    parser.add_argument(
        "--skip-binary-check",
        action="store_true",
        help="Skip tracked binary file validation.",
    )
    parser.add_argument(
        "--check-binaries-only",
        action="store_true",
        help="Validate tracked binary files only (skip dataset split checks).",
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default=None,
        help="Optional directory override for tracked binary validation.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_cli_parser()
    args = parse_script_args(parser, argv=argv)

    root = resolve_dataset_root(dataset_root=args.dataset_root)
    target_binary_root = (
        Path(args.repo_root).expanduser().resolve() if args.repo_root else root
    )

    if args.check_binaries_only:
        binary_section, errors = verify_tracked_binaries(root_dir=target_binary_root)
        report: Dict[str, Any] = {
            "allow_custom_counts": bool(args.allow_custom_counts),
            "binary_checks": binary_section,
            "class_map": {
                str(raw_val): {"class_id": cls_id, "name": CLASS_NAMES[cls_id]}
                for raw_val, cls_id in sorted(VALUE_MAP.items())
            },
            "errors": errors,
            "schema_version": "1.0",
            "split_counts": {},
            "splits": {},
            "status": "passed" if not errors else "failed",
            "summary": {
                "checked_splits": [],
                "cross_split_leak_count": 0,
                "duplicate_image_count": 0,
                "error_count": len(errors),
                "total_pairs": 0,
                "unique_image_hashes": 0,
            },
        }
        rendered = serialize_manifest(report)
        report["manifest_sha256"] = json.loads(rendered)["manifest_sha256"]
        if not args.no_manifest and (args.manifest_path is not None or target_binary_root.exists()):
            out_path = resolve_manifest_path(target_binary_root, args.manifest_path)
            write_manifest(report, out_path)
        if errors:
            print(_format_error_message(report), file=sys.stderr)
            return 1
        print(
            f"Tracked binary verification passed "
            f"({binary_section['checked_count']} file(s) checked)."
        )
        return 0

    check_bins = not args.skip_binary_check
    try:
        report = verify_dataset(
            dataset_root=root,
            splits=args.splits,
            allow_custom_counts=args.allow_custom_counts,
            check_binaries=check_bins,
            binary_root=target_binary_root,
            manifest_path=args.manifest_path,
            write_report=not args.no_manifest,
            raise_on_error=True,
        )
    except DatasetVerificationError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    out_path = resolve_manifest_path(root, args.manifest_path)
    counts_summary = ", ".join(
        f"{sp}={report['split_counts'][sp]}" for sp in args.splits
    )
    msg = (
        f"Dataset verification passed ({counts_summary}; "
        f"{report['summary']['unique_image_hashes']} unique SHA-256 image(s))."
    )
    if not args.no_manifest:
        msg += f" Manifest written to {out_path}"
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
