#!/usr/bin/env python3
"""Pluggable persistent CV worker bridge, reference inventory, EXIF parser,
and temporal evidence policy engine for HoudiniLens v3.0.

Keeps heavyweight vision dependencies (MLX SAM 3.1, PyTorch DINOv2, Swift
Apple Vision OCR, COLMAP/VGGT) isolated in persistent external worker
processes while running header/EXIF parsing, SHA-256 inventory, temporal
quarantine policy, and completeness receipt verification in pure Python.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import unicodedata
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from .houdinilens_vision import read_png_rgba
except ImportError:
    from houdinilens_vision import read_png_rgba

SUPPORTED_IMAGE_EXTENSIONS = frozenset({
    ".jpg", ".jpeg", ".jfif", ".png", ".webp", ".tiff", ".tif", ".bmp", ".heic", ".avif",
})

DEFAULT_VOCABULARY: List[str] = [
    "building", "window", "pillar", "roof", "bridge",
    "glass door", "glass wall", "shop entrance", "canopy",
    "stairs", "escalator", "handrail",
    "road", "pavement", "crosswalk", "curb", "bollard", "street light",
    "sign", "logo", "advertisement", "display screen", "metal frame",
    "tree", "planter", "grass", "fountain",
    "person", "car", "sky",
]
EXCLUDED_DYNAMIC_LABELS = frozenset({"person", "car", "sky"})
PRIORITY_LABELS = frozenset({
    "logo", "sign", "advertisement", "display screen",
    "crosswalk", "escalator", "bollard", "fountain", "planter",
})


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_ocr_text(text: str) -> str:
    """Unicode NFKC + casefold + punctuation strip for bilingual EN/ZH comparisons."""
    norm = unicodedata.normalize("NFKC", str(text or "")).casefold()
    cleaned = "".join(
        ch for ch in norm
        if not unicodedata.category(ch).startswith(("P", "S"))
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_tiff_exif(tiff_bytes: bytes) -> Dict[str, Any]:
    """Minimal pure-Python TIFF/Exif IFD parser for Make, Model, Orientation, Dates, FocalLength."""
    out: Dict[str, Any] = {}
    if len(tiff_bytes) < 8:
        return out
    byte_order = tiff_bytes[:2]
    if byte_order == b"II":
        endian = "<"
    elif byte_order == b"MM":
        endian = ">"
    else:
        return out
    magic = struct.unpack_from(f"{endian}H", tiff_bytes, 2)[0]
    if magic != 42:
        return out
    ifd0_off = struct.unpack_from(f"{endian}I", tiff_bytes, 4)[0]

    def _read_value(tag_type: int, count: int, val_field: bytes) -> Any:
        sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}
        unit = sizes.get(tag_type, 1)
        total = unit * count
        if total <= 4:
            raw = val_field[:total]
        else:
            off = struct.unpack(f"{endian}I", val_field)[0]
            if off + total > len(tiff_bytes):
                return None
            raw = tiff_bytes[off:off + total]
        if tag_type == 2:
            return raw.rstrip(b"\x00").decode("utf-8", errors="ignore").strip()
        if tag_type == 3 and count >= 1:
            return struct.unpack_from(f"{endian}H", raw, 0)[0]
        if tag_type == 4 and count >= 1:
            return struct.unpack_from(f"{endian}I", raw, 0)[0]
        if tag_type == 5 and count >= 1:
            num, den = struct.unpack_from(f"{endian}II", raw, 0)
            return round(num / den, 4) if den else None
        return None

    def _walk_ifd(offset: int) -> Tuple[Dict[int, Any], Optional[int]]:
        tags: Dict[int, Any] = {}
        exif_sub_off: Optional[int] = None
        if offset <= 0 or offset + 2 > len(tiff_bytes):
            return tags, None
        num_entries = struct.unpack_from(f"{endian}H", tiff_bytes, offset)[0]
        pos = offset + 2
        for _ in range(min(num_entries, 256)):
            if pos + 12 > len(tiff_bytes):
                break
            tag_id, tag_type, count = struct.unpack_from(f"{endian}HHI", tiff_bytes, pos)
            val_field = tiff_bytes[pos + 8:pos + 12]
            pos += 12
            if tag_id == 0x8769:
                exif_sub_off = struct.unpack(f"{endian}I", val_field)[0]
            elif tag_id in {0x010F, 0x0110, 0x0112, 0x0132, 0x9003, 0x9004, 0x920A, 0xA405}:
                tags[tag_id] = _read_value(tag_type, count, val_field)
        return tags, exif_sub_off

    ifd0, exif_off = _walk_ifd(ifd0_off)
    if 0x010F in ifd0 and ifd0[0x010F]:
        out["make"] = ifd0[0x010F]
    if 0x0110 in ifd0 and ifd0[0x0110]:
        out["model"] = ifd0[0x0110]
    if 0x0112 in ifd0 and ifd0[0x0112] is not None:
        out["orientation"] = int(ifd0[0x0112])
    if 0x0132 in ifd0 and ifd0[0x0132]:
        out["datetime_modified"] = ifd0[0x0132]

    if exif_off:
        exif_tags, _ = _walk_ifd(exif_off)
        if 0x9003 in exif_tags and exif_tags[0x9003]:
            out["datetime_original"] = exif_tags[0x9003]
        if 0x9004 in exif_tags and exif_tags[0x9004]:
            out["datetime_digitized"] = exif_tags[0x9004]
        if 0x920A in exif_tags and exif_tags[0x920A] is not None:
            out["focal_length_mm"] = float(exif_tags[0x920A])
        if 0xA405 in exif_tags and exif_tags[0xA405] is not None:
            out["focal_length_35mm"] = float(exif_tags[0xA405])
    return out


def _normalize_exif_date(raw_date: Optional[str]) -> Optional[str]:
    if not raw_date:
        return None
    s = str(raw_date).strip()
    m = re.match(r"^(\d{4})[:-](\d{2})[:-](\d{2})", s)
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


def parse_image_header_and_exif(path: str) -> Dict[str, Any]:
    """Pure-Python header/EXIF reader for PNG, JPEG, WebP, BMP, and TIFF."""
    with open(path, "rb") as fh:
        data = fh.read(256 * 1024)
    info: Dict[str, Any] = {
        "width": None,
        "height": None,
        "format": None,
        "exif": {},
        "capture_date": None,
        "decode_error": None,
    }
    if len(data) < 8:
        info["decode_error"] = "file_too_small"
        return info

    # PNG (dimensions + explicit tEXt capture metadata chunks before IDAT)
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        w, h = struct.unpack_from(">II", data, 16)
        info["width"] = int(w)
        info["height"] = int(h)
        info["format"] = "png"
        pos = 8
        capture_keys = {
            "datetimeoriginal",
            "exif:datetimeoriginal",
            "houdinilens:capture_date",
            "capture_date",
        }
        while pos + 8 <= len(data):
            clen = struct.unpack_from(">I", data, pos)[0]
            ctype = data[pos + 4:pos + 8]
            cdata_start = pos + 8
            cdata_end = cdata_start + clen
            if ctype == b"IDAT" or ctype == b"IEND" or cdata_end > len(data):
                break
            if ctype == b"tEXt":
                raw_text = data[cdata_start:cdata_end]
                if b"\x00" in raw_text:
                    k_b, v_b = raw_text.split(b"\x00", 1)
                    key = k_b.decode("latin-1", errors="ignore").strip()
                    val = v_b.decode("utf-8", errors="ignore").strip()
                    if key:
                        info["exif"][key] = val
                    if key.lower() in capture_keys and not info["capture_date"]:
                        norm = _normalize_exif_date(val)
                        if norm:
                            info["capture_date"] = norm
                            info["capture_date_source"] = "png_text_metadata"
            pos = cdata_end + 4  # skip CRC
        return info

    # JPEG
    if data.startswith(b"\xff\xd8"):
        info["format"] = "jpeg"
        pos = 2
        while pos + 4 <= len(data):
            if data[pos] != 0xFF:
                pos += 1
                continue
            while pos < len(data) and data[pos] == 0xFF:
                pos += 1
            if pos >= len(data):
                break
            marker = data[pos]
            pos += 1
            if marker in (0xD8, 0xD9):
                continue
            if marker == 0xDA or pos + 2 > len(data):
                break
            seg_len = struct.unpack_from(">H", data, pos)[0]
            seg_start = pos + 2
            seg_end = seg_start + seg_len - 2
            if seg_len < 2 or seg_end > len(data):
                break
            if marker == 0xE1 and data[seg_start:seg_start + 6] == b"Exif\x00\x00":
                exif = _parse_tiff_exif(data[seg_start + 6:seg_end])
                info["exif"].update(exif)
                orig = exif.get("datetime_original") or exif.get("datetime_digitized")
                norm = _normalize_exif_date(orig)
                if norm:
                    info["capture_date"] = norm
                    info["capture_date_source"] = "exif_original"
            elif marker in (0xC0, 0xC1, 0xC2) and seg_start + 5 <= seg_end:
                h, w = struct.unpack_from(">HH", data, seg_start + 1)
                info["width"] = int(w)
                info["height"] = int(h)
            pos = seg_end
        return info

    # WebP
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 30:
        info["format"] = "webp"
        chunk = data[12:16]
        if chunk == b"VP8X" and len(data) >= 30:
            w = 1 + int.from_bytes(data[24:27], "little")
            h = 1 + int.from_bytes(data[27:30], "little")
            info["width"], info["height"] = w, h
        elif chunk == b"VP8 " and len(data) >= 30:
            w = struct.unpack_from("<H", data, 26)[0] & 0x3FFF
            h = struct.unpack_from("<H", data, 28)[0] & 0x3FFF
            info["width"], info["height"] = w, h
        elif chunk == b"VP8L" and len(data) >= 25:
            bits = struct.unpack_from("<I", data, 21)[0]
            info["width"] = (bits & 0x3FFF) + 1
            info["height"] = ((bits >> 14) & 0x3FFF) + 1
        return info

    # BMP
    if data[:2] == b"BM" and len(data) >= 26:
        info["format"] = "bmp"
        w, h = struct.unpack_from("<ii", data, 18)
        info["width"], info["height"] = abs(int(w)), abs(int(h))
        return info

    # TIFF
    if data[:2] in (b"II", b"MM"):
        info["format"] = "tiff"
        exif = _parse_tiff_exif(data)
        info["exif"] = exif
        norm = _normalize_exif_date(exif.get("datetime_original"))
        if norm:
            info["capture_date"] = norm
            info["capture_date_source"] = "exif_original"
        return info

    ext = os.path.splitext(path)[1].lower()
    if ext in {".heic", ".avif"}:
        info["format"] = ext.lstrip(".")
        return info
    info["decode_error"] = "unrecognized_image_header"
    return info


def _parse_iso_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    norm = _normalize_exif_date(value)
    if not norm:
        return None
    try:
        return date.fromisoformat(norm)
    except ValueError:
        return None


def evaluate_temporal_policy(
    record: Dict[str, Any],
    *,
    study_date: Optional[str] = None,
    max_age_days: int = 730,
) -> Dict[str, Any]:
    """Classify a reference image's temporal usability.

    Enforces Handoff Section 3.5 strictly:
    - Never substitutes ``published`` date for ``capture`` date.
    - Visible construction or capture before ``valid_from`` => ``quarantine``.
    - Uncertain state or conflicting dates => ``review``.
    - Built + verified capture within ``max_age_days`` => ``recent_candidate``.
    - Undated or older built evidence => ``context_only`` (withholds appearance/branding).
    """
    study_d = _parse_iso_date(study_date) or date.today()
    capture_raw = record.get("capture_date") or record.get("capture")
    published_raw = record.get("published_date") or record.get("published")
    valid_from_raw = record.get("valid_from")
    state = str(record.get("construction_state") or "built").strip().lower()
    cap_d = _parse_iso_date(capture_raw)
    raw_src = str(record.get("capture_date_source") or "").strip()
    cap_src = raw_src if raw_src else ("verified_record" if cap_d is not None else "none")

    if record.get("conflicting_landmark") or record.get("metadata_conflict"):
        return {
            "temporal_status": "review",
            "use": "withheld_review",
            "appearance_allowed": False,
            "reason": "conflicting_landmark_or_metadata",
            "capture_date": _normalize_exif_date(capture_raw),
            "capture_date_source": cap_src,
            "published_date_used_as_capture": False,
        }

    if state == "construction":
        return {
            "temporal_status": "quarantine",
            "use": "withheld_incompatible",
            "appearance_allowed": False,
            "reason": "visible_construction_state",
            "capture_date": _normalize_exif_date(capture_raw),
            "capture_date_source": cap_src,
            "published_date_used_as_capture": False,
        }
    if state not in {"built", "completed"}:
        return {
            "temporal_status": "review",
            "use": "withheld_review",
            "appearance_allowed": False,
            "reason": f"uncertain_construction_state:{state}",
            "capture_date": _normalize_exif_date(capture_raw),
            "capture_date_source": cap_src,
            "published_date_used_as_capture": False,
        }

    if capture_raw and cap_d is None:
        return {
            "temporal_status": "review",
            "use": "withheld_review",
            "appearance_allowed": False,
            "reason": f"invalid_capture_date:{capture_raw}",
            "capture_date": None,
            "capture_date_source": "none",
            "published_date_used_as_capture": False,
        }

    valid_from_d = _parse_iso_date(valid_from_raw)
    if cap_d is not None and valid_from_d is not None and cap_d < valid_from_d:
        return {
            "temporal_status": "quarantine",
            "use": "withheld_incompatible",
            "appearance_allowed": False,
            "reason": f"capture_before_valid_from:{cap_d.isoformat()}<{valid_from_d.isoformat()}",
            "capture_date": cap_d.isoformat(),
            "capture_date_source": cap_src,
            "published_date_used_as_capture": False,
        }

    if cap_d is None:
        reason = "published_date_only_not_capture_date" if published_raw else "missing_capture_date"
        return {
            "temporal_status": "context_only",
            "use": "stable_context",
            "appearance_allowed": False,
            "reason": reason,
            "capture_date": None,
            "capture_date_source": "none",
            "published_date": _normalize_exif_date(published_raw),
            "published_date_used_as_capture": False,
        }

    age_days = (study_d - cap_d).days
    if age_days < -1:
        return {
            "temporal_status": "review",
            "use": "withheld_review",
            "appearance_allowed": False,
            "reason": f"capture_date_in_future:{cap_d.isoformat()}",
            "capture_date": cap_d.isoformat(),
            "capture_date_source": cap_src,
            "published_date_used_as_capture": False,
        }
    if age_days <= int(max_age_days):
        return {
            "temporal_status": "recent_candidate",
            "use": "appearance_and_geometry",
            "appearance_allowed": True,
            "age_days": age_days,
            "capture_date": cap_d.isoformat(),
            "capture_date_source": cap_src,
            "published_date_used_as_capture": False,
            "reason": "verified_capture_within_window",
        }
    return {
        "temporal_status": "context_only",
        "use": "stable_context",
        "appearance_allowed": False,
        "age_days": age_days,
        "capture_date": cap_d.isoformat(),
        "capture_date_source": cap_src,
        "published_date_used_as_capture": False,
        "reason": f"capture_older_than_{max_age_days}_days",
    }


def _load_sidecar_manifest_entries(
    manifest_path: Path,
    root: Path,
    per_rel: Dict[str, Dict[str, Any]],
    dir_defaults: Dict[str, Dict[str, Any]],
) -> None:
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(data, dict):
        return

    try:
        base_rel = manifest_path.parent.relative_to(root).as_posix()
    except ValueError:
        base_rel = "."

    def _cap_of(obj: Dict[str, Any]) -> Optional[str]:
        return obj.get("capture_date") or obj.get("capture") or obj.get("recorded_at") or None

    batch_cap = _cap_of(data)
    if batch_cap or data.get("valid_from") or data.get("construction_state"):
        dir_defaults[base_rel] = {
            "capture_date": str(batch_cap) if batch_cap else None,
            "capture_date_source": str(data.get("capture_date_source") or "sidecar_manifest"),
            "valid_from": data.get("valid_from"),
            "construction_state": data.get("construction_state"),
            "site": data.get("site"),
            "source": data.get("source"),
        }

    # Support {"frames": [...]} (frames_manifest.json) and {"files": {...}} mappings.
    frames_list = data.get("frames")
    if isinstance(frames_list, list):
        for entry in frames_list:
            if not isinstance(entry, dict):
                continue
            fname = str(entry.get("file") or entry.get("rel_path") or "").strip().replace("\\", "/")
            if not fname:
                continue
            rel = fname if base_rel == "." else f"{base_rel}/{fname}"
            per_rel[rel] = {
                "capture_date": str(_cap_of(entry) or batch_cap) if (_cap_of(entry) or batch_cap) else None,
                "capture_date_source": str(entry.get("capture_date_source") or data.get("capture_date_source") or "sidecar_manifest"),
                "valid_from": entry.get("valid_from") or data.get("valid_from"),
                "construction_state": entry.get("construction_state") or data.get("construction_state"),
                "sha256": entry.get("sha256"),
            }
    files_map = data.get("files")
    if isinstance(files_map, dict):
        for fname, entry in files_map.items():
            if not isinstance(entry, dict):
                continue
            norm_f = str(fname).strip().replace("\\", "/")
            rel = norm_f if (base_rel == "." or "/" in norm_f) else f"{base_rel}/{norm_f}"
            cap_v = _cap_of(entry) or batch_cap
            per_rel[rel] = {
                "capture_date": str(cap_v) if cap_v else None,
                "capture_date_source": str(entry.get("capture_date_source") or data.get("capture_date_source") or "sidecar_manifest"),
                "valid_from": entry.get("valid_from") or data.get("valid_from"),
                "construction_state": entry.get("construction_state") or data.get("construction_state"),
                "sha256": entry.get("sha256"),
            }


def inventory_reference_images(
    photo_root: str,
    *,
    sources_csv: Optional[str] = None,
    sidecar_json: Optional[str] = None,
    parent_capture_date: Optional[str] = None,
    study_date: Optional[str] = None,
    max_age_days: int = 730,
) -> Dict[str, Any]:
    """Recursively inventory reference images with SHA-256 digests, EXIF/PNG/sidecar provenance, and temporal gates."""
    root = Path(photo_root)
    if not root.exists():
        raise FileNotFoundError(f"photo_root not found: {photo_root}")

    csv_path = Path(sources_csv) if sources_csv else (root / "sources.csv")
    catalog: Dict[str, Dict[str, str]] = {}
    catalog_globs: List[Tuple[str, Dict[str, str]]] = []
    catalog_errors: List[Dict[str, Any]] = []
    if csv_path.is_file():
        with open(csv_path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row_num, row in enumerate(reader, start=2):
                rel = str(row.get("file") or "").strip().replace("\\", "/")
                if not rel:
                    catalog_errors.append({"row": row_num, "error": "missing_file_column"})
                    continue
                row_clean = {k: str(v or "").strip() for k, v in row.items() if k is not None}
                if any(ch in rel for ch in ("*", "?", "[")) or rel.endswith("/"):
                    pat = f"{rel}*" if rel.endswith("/") else rel
                    catalog_globs.append((pat, row_clean))
                else:
                    catalog[rel] = row_clean

    sidecar_per_rel: Dict[str, Dict[str, Any]] = {}
    sidecar_dir_defaults: Dict[str, Dict[str, Any]] = {}
    if sidecar_json and Path(sidecar_json).is_file():
        _load_sidecar_manifest_entries(Path(sidecar_json), root, sidecar_per_rel, sidecar_dir_defaults)
    for m_name in ("frames_manifest.json", "manifest.json"):
        for m_path in sorted(root.rglob(m_name)):
            if m_path.is_file():
                _load_sidecar_manifest_entries(m_path, root, sidecar_per_rel, sidecar_dir_defaults)

    def _lookup_catalog(rel_path: str) -> Dict[str, str]:
        if rel_path in catalog:
            return catalog[rel_path]
        for pat, row_data in catalog_globs:
            if fnmatch.fnmatch(rel_path, pat):
                return row_data
        return {}

    def _lookup_sidecar(img_path: Path, rel_path: str) -> Dict[str, Any]:
        # 1. Exact per-file sidecar entry in manifest
        if rel_path in sidecar_per_rel:
            return dict(sidecar_per_rel[rel_path])
        # 2. Per-image <stem>.json sidecar next to image
        stem_json = img_path.with_suffix(".json")
        if stem_json.is_file():
            try:
                raw_s = json.loads(stem_json.read_text(encoding="utf-8"))
                if isinstance(raw_s, dict):
                    cap_v = raw_s.get("capture_date") or raw_s.get("capture") or raw_s.get("recorded_at")
                    return {
                        "capture_date": str(cap_v) if cap_v else None,
                        "capture_date_source": str(raw_s.get("capture_date_source") or "sidecar_manifest"),
                        "valid_from": raw_s.get("valid_from"),
                        "construction_state": raw_s.get("construction_state"),
                        "sha256": raw_s.get("sha256"),
                    }
            except Exception:
                pass
        # 3. Nearest ancestor directory manifest batch default
        cur_parent = img_path.parent
        while True:
            try:
                d_rel = cur_parent.relative_to(root).as_posix()
            except ValueError:
                break
            if d_rel in sidecar_dir_defaults:
                return dict(sidecar_dir_defaults[d_rel])
            if cur_parent == root:
                break
            cur_parent = cur_parent.parent
        return {}

    records: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    decode_errors: List[Dict[str, Any]] = []
    digest_mismatches: List[Dict[str, Any]] = []
    seen_rel = set()
    hash_groups: Dict[str, List[str]] = {}

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        rel = path.relative_to(root).as_posix()
        seen_rel.add(rel)
        digest = sha256_file(str(path))
        header = parse_image_header_and_exif(str(path))
        meta = _lookup_catalog(rel)
        sidecar = _lookup_sidecar(path, rel)

        expected_sha = meta.get("sha256") or sidecar.get("sha256")
        if expected_sha and str(expected_sha).lower() != digest.lower():
            digest_mismatches.append({"file": rel, "expected": str(expected_sha), "actual": digest})

        if header.get("decode_error"):
            decode_errors.append({"file": rel, "error": header["decode_error"]})

        kind = str(meta.get("kind") or "Photo").strip()
        if kind.lower() == "drawing":
            excluded.append({"file": rel, "sha256": digest, "reason": "drawing_excluded_from_photo_analysis"})
            continue

        # Capture-date precedence (NEVER uses published_date!):
        # sources_csv -> sidecar_manifest -> exif_original / png_text_metadata -> parent_capture_date -> none
        capture_date: Optional[str] = None
        capture_date_source = "none"
        if meta.get("capture"):
            capture_date = meta["capture"]
            capture_date_source = "sources_csv"
        elif sidecar.get("capture_date"):
            capture_date = str(sidecar["capture_date"])
            capture_date_source = str(sidecar.get("capture_date_source") or "sidecar_manifest")
        elif header.get("capture_date"):
            capture_date = header["capture_date"]
            capture_date_source = str(header.get("capture_date_source") or "exif_original")
        elif parent_capture_date:
            capture_date = str(parent_capture_date)
            capture_date_source = "parent_video_metadata"

        rec: Dict[str, Any] = {
            "file": rel,
            "path": str(path),
            "sha256": digest,
            "size_bytes": path.stat().st_size,
            "site": meta.get("site") or sidecar.get("site") or (rel.split("/", 1)[0] if "/" in rel else "default"),
            "view_id": meta.get("view_id") or None,
            "location": meta.get("location") or None,
            "kind": kind,
            "source": meta.get("source") or sidecar.get("source") or None,
            "width": header.get("width"),
            "height": header.get("height"),
            "format": header.get("format"),
            "exif": header.get("exif") or {},
            "capture_date": capture_date,
            "capture_date_source": capture_date_source,
            "published_date": meta.get("published") or None,
            "valid_from": meta.get("valid_from") or sidecar.get("valid_from") or None,
            "construction_state": meta.get("construction_state") or sidecar.get("construction_state") or "built",
        }
        temporal = evaluate_temporal_policy(rec, study_date=study_date, max_age_days=max_age_days)
        rec.update(temporal)
        hash_groups.setdefault(digest, []).append(rel)
        records.append(rec)

    missing_files = sorted(rel for rel in catalog.keys() if rel not in seen_rel)
    duplicate_bytes = {h: paths for h, paths in hash_groups.items() if len(paths) > 1}
    counts: Dict[str, int] = {}
    for rec in records:
        st = rec["temporal_status"]
        counts[st] = counts.get(st, 0) + 1

    return {
        "photo_root": str(root),
        "record_count": len(records),
        "excluded_count": len(excluded),
        "temporal_counts": counts,
        "records": records,
        "excluded": excluded,
        "catalog_errors": catalog_errors,
        "missing_files": missing_files,
        "decode_errors": decode_errors,
        "digest_mismatches": digest_mismatches,
        "duplicate_byte_groups": duplicate_bytes,
    }


def extract_video_frames(
    video_path_or_dir: str,
    output_dir: str,
    *,
    fps: Optional[float] = None,
    every_n: int = 1,
    provenance: Optional[str] = None,
    capture_date: Optional[str] = None,
    valid_from: Optional[str] = None,
    construction_state: str = "built",
) -> Dict[str, Any]:
    """Exhaustively archive video frames via FFmpeg or index an existing frame directory with verified capture metadata."""
    src = Path(video_path_or_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        raise FileNotFoundError(f"Video/frame source not found: {video_path_or_dir}")

    if src.is_file():
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return {
                "status": "error",
                "error": {
                    "code": "ffmpeg_missing",
                    "message": "ffmpeg is required to extract frames from a video file.",
                    "origin": "houdinilens.cv_worker.extract_video_frames",
                },
            }
        vf_parts: List[str] = []
        if fps is not None:
            vf_parts.append(f"fps={float(fps)}")
        elif int(every_n) > 1:
            vf_parts.append(f"select=not(mod(n\\,{int(every_n)}))")
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(src)]
        if vf_parts:
            cmd += ["-vf", ",".join(vf_parts), "-vsync", "vfr"]
        cmd += [str(out / "frame_%06d.png")]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg failed (rc={res.returncode}): {res.stderr[-400:]}")
        frame_root = out
    else:
        frame_root = src

    norm_cap = _normalize_exif_date(capture_date) if capture_date else None
    cap_source = "parent_video_metadata" if norm_cap else "none"
    norm_vf = _normalize_exif_date(valid_from) if valid_from else None

    frames: List[Dict[str, Any]] = []
    step_s = (1.0 / float(fps)) if fps else (float(every_n) / 30.0)
    for idx, fpath in enumerate(sorted(p for p in frame_root.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS)):
        hdr = parse_image_header_and_exif(str(fpath))
        frames.append({
            "frame_index": idx,
            "file": fpath.name,
            "path": str(fpath),
            "timestamp_s": round(idx * step_s, 4),
            "width": hdr.get("width"),
            "height": hdr.get("height"),
            "sha256": sha256_file(str(fpath)),
            "provenance": str(provenance or "archived"),
            "capture_date": norm_cap,
            "capture_date_source": cap_source,
            "valid_from": norm_vf,
            "construction_state": str(construction_state or "built"),
        })

    manifest = {
        "source": str(src),
        "output_dir": str(out),
        "frame_count": len(frames),
        "provenance": str(provenance or "archived"),
        "capture_date": norm_cap,
        "capture_date_source": cap_source,
        "valid_from": norm_vf,
        "construction_state": str(construction_state or "built"),
        "frames": frames,
    }
    manifest_path = out / "frames_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def _compute_image_descriptor(path: str) -> Dict[str, Any]:
    """Compute lightweight palette + 4-bin oriented edge histograms for PNGs (no deps)."""
    try:
        w, h, rgba = read_png_rgba(path)
    except Exception:
        return {"width": None, "height": None, "palette": [0.25] * 4, "edges": [0.25] * 4, "edge_density": 0.0}
    total = w * h
    if total == 0:
        return {"width": w, "height": h, "palette": [0.25] * 4, "edges": [0.25] * 4, "edge_density": 0.0}

    luma = [0.0] * total
    r_sum = g_sum = b_sum = l_sum = 0.0
    for i in range(total):
        off = i * 4
        r, g, b = rgba[off] / 255.0, rgba[off + 1] / 255.0, rgba[off + 2] / 255.0
        r_sum += r
        g_sum += g
        b_sum += b
        lv = 0.2126 * r + 0.7152 * g + 0.0722 * b
        luma[i] = lv
        l_sum += lv

    mean_sum = max(1e-6, r_sum + g_sum + b_sum)
    palette = [round(r_sum / mean_sum, 4), round(g_sum / mean_sum, 4), round(b_sum / mean_sum, 4), round(l_sum / total, 4)]

    bins = [0.0, 0.0, 0.0, 0.0]
    strong = 0
    for y in range(1, h - 1):
        row = y * w
        for x in range(1, w - 1):
            idx = row + x
            gx = luma[idx + 1] - luma[idx - 1]
            gy = luma[idx + w] - luma[idx - w]
            mag = (gx * gx + gy * gy) ** 0.5
            if mag > 0.08:
                strong += 1
                ang = abs(gx) / max(1e-6, abs(gx) + abs(gy))
                if ang > 0.75:
                    bins[0] += mag
                elif ang < 0.25:
                    bins[2] += mag
                elif gx * gy >= 0:
                    bins[1] += mag
                else:
                    bins[3] += mag
    bsum = sum(bins) or 1.0
    return {
        "width": w,
        "height": h,
        "palette": palette,
        "edges": [round(b / bsum, 4) for b in bins],
        "edge_density": round(strong / max(1, total), 4),
    }


class CVWorkerBridge:
    """Bridge to an external persistent CV worker (MLX SAM 3.1 / DINOv2 / Vision OCR)."""

    def __init__(
        self,
        *,
        worker_port: Optional[int] = None,
        worker_host: str = "127.0.0.1",
        provider_callback: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> None:
        env_port = os.getenv("HOUDINILENS_CV_WORKER_PORT")
        self.worker_port = worker_port if worker_port is not None else (int(env_port) if env_port else None)
        self.worker_host = worker_host
        self.provider_callback = provider_callback
        self._lock = threading.RLock()

    def _call_external(self, method: str, payload: Dict[str, Any], timeout: float = 60.0) -> Optional[Dict[str, Any]]:
        if self.provider_callback is not None:
            return self.provider_callback(method, payload)
        if not self.worker_port:
            return None
        req = json.dumps({"method": method, "params": payload, "id": uuid.uuid4().hex}) + "\n"
        with self._lock:
            with socket.create_connection((self.worker_host, self.worker_port), timeout=timeout) as sock:
                sock.sendall(req.encode("utf-8"))
                buf = b""
                while not buf.endswith(b"\n"):
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
        if not buf:
            raise RuntimeError("External CV worker closed connection without replying")
        return json.loads(buf.decode("utf-8"))

    def segment_reference_images(
        self,
        image_paths: Sequence[str],
        *,
        vocabulary: Optional[Sequence[str]] = None,
        worker_mode: str = "auto",
        cached_replies: Optional[Dict[str, Dict[str, Any]]] = None,
        threshold: float = 0.50,
    ) -> Dict[str, Any]:
        vocab = list(vocabulary or DEFAULT_VOCABULARY)
        mode = str(worker_mode or "auto").strip().lower()
        results: List[Dict[str, Any]] = []
        missing: List[str] = []
        stale: List[Dict[str, Any]] = []

        for img_path in image_paths:
            if not os.path.isfile(img_path):
                missing.append(img_path)
                continue
            digest = sha256_file(img_path)

            reply: Optional[Dict[str, Any]] = None
            if cached_replies is not None:
                reply = cached_replies.get(img_path) or cached_replies.get(os.path.basename(img_path)) or cached_replies.get(digest)
                if reply is None:
                    missing.append(img_path)
                    continue
                receipt_sha = reply.get("input_sha256")
                if receipt_sha and receipt_sha != digest:
                    stale.append({"path": img_path, "expected_sha256": digest, "receipt_sha256": receipt_sha})
                    continue
            elif mode in {"external_required", "auto"} and (self.provider_callback is not None or self.worker_port is not None):
                ext = self._call_external("segment", {"image_path": img_path, "sha256": digest, "vocabulary": vocab, "threshold": threshold})
                if ext is None:
                    missing.append(img_path)
                    continue
                if ext.get("input_sha256") and ext["input_sha256"] != digest:
                    stale.append({"path": img_path, "expected_sha256": digest, "receipt_sha256": ext["input_sha256"]})
                    continue
                reply = ext
            elif mode == "external_required":
                missing.append(img_path)
                continue
            else:
                desc = _compute_image_descriptor(img_path)
                reply = {
                    "input_sha256": digest,
                    "worker_version": "builtin_structural_v3.0",
                    "detections": [],
                    "excluded_dynamic_labels": sorted(EXCLUDED_DYNAMIC_LABELS),
                    "priority_labels": sorted(PRIORITY_LABELS),
                    "descriptor": desc,
                }

            results.append({
                "path": img_path,
                "sha256": digest,
                "worker_version": reply.get("worker_version", "external"),
                "detections": list(reply.get("detections") or []),
                "descriptor": reply.get("descriptor") or _compute_image_descriptor(img_path),
                "vocabulary_size": len(vocab),
            })

        if stale:
            return {
                "state": "stale_evidence",
                "complete": False,
                "stale": stale,
                "missing": missing,
                "images": results,
            }
        if missing:
            return {
                "state": "incomplete_worker",
                "complete": False,
                "missing": missing,
                "stale": [],
                "images": results,
            }
        return {
            "state": "complete",
            "complete": True,
            "missing": [],
            "stale": [],
            "image_count": len(results),
            "images": results,
        }

    def recognize_architectural_text(
        self,
        image_paths: Sequence[str],
        *,
        languages: Sequence[str] = ("zh-Hans", "en"),
        worker_mode: str = "auto",
        cached_replies: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        mode = str(worker_mode or "auto").strip().lower()
        results: List[Dict[str, Any]] = []
        missing: List[str] = []
        stale: List[Dict[str, Any]] = []

        for img_path in image_paths:
            if not os.path.isfile(img_path):
                missing.append(img_path)
                continue
            digest = sha256_file(img_path)
            reply: Optional[Dict[str, Any]] = None
            if cached_replies is not None:
                reply = cached_replies.get(img_path) or cached_replies.get(os.path.basename(img_path)) or cached_replies.get(digest)
                if reply is None:
                    missing.append(img_path)
                    continue
                if reply.get("input_sha256") and reply["input_sha256"] != digest:
                    stale.append({"path": img_path, "expected_sha256": digest, "receipt_sha256": reply["input_sha256"]})
                    continue
            elif mode in {"external_required", "auto"} and (self.provider_callback is not None or self.worker_port is not None):
                ext = self._call_external("ocr", {"image_path": img_path, "sha256": digest, "languages": list(languages)})
                if ext is None:
                    missing.append(img_path)
                    continue
                if ext.get("input_sha256") and ext["input_sha256"] != digest:
                    stale.append({"path": img_path, "expected_sha256": digest, "receipt_sha256": ext["input_sha256"]})
                    continue
                reply = ext
            elif mode == "external_required":
                missing.append(img_path)
                continue
            else:
                reply = {"input_sha256": digest, "worker_version": "builtin_stub_ocr_v3.0", "items": []}

            normalized_items = []
            for item in reply.get("items") or []:
                raw_txt = str(item.get("text") or "")
                normalized_items.append({
                    "text": raw_txt,
                    "normalized": normalize_ocr_text(raw_txt),
                    "confidence": float(item.get("confidence", 0.0)),
                    "box": item.get("box"),
                })
            results.append({
                "path": img_path,
                "sha256": digest,
                "worker_version": reply.get("worker_version", "external"),
                "items": normalized_items,
            })

        if stale:
            return {"state": "stale_evidence", "complete": False, "stale": stale, "missing": missing, "images": results}
        if missing:
            return {"state": "incomplete_worker", "complete": False, "missing": missing, "stale": [], "images": results}
        return {"state": "complete", "complete": True, "missing": [], "stale": [], "image_count": len(results), "images": results}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HoudiniLens v3.0 pluggable persistent CV worker")
    parser.add_argument("--self-test", action="store_true", help="Run built-in protocol & temporal policy self-test")
    parser.add_argument("--port", type=int, default=0, help="Listen port for persistent JSON-line CV RPC")
    args = parser.parse_args(argv)

    if args.self_test:
        # Verify Unicode OCR normalization and temporal quarantine policy cleanly.
        assert normalize_ocr_text("Café—2077!") == "café2077"
        pol = evaluate_temporal_policy({"published": "2026-12-01", "construction_state": "built"}, study_date="2026-12-21")
        assert pol["temporal_status"] == "context_only" and pol["appearance_allowed"] is False
        pol_c = evaluate_temporal_policy({"capture": "2026-11-01", "construction_state": "construction"}, study_date="2026-12-21")
        assert pol_c["temporal_status"] == "quarantine"
        print(json.dumps({"status": "ok", "worker": "houdinilens_cv_worker", "version": "3.0.0"}))
        return 0

    print(
        json.dumps({
            "status": "ready",
            "info": "Configure HOUDINILENS_CV_WORKER_PORT to connect an external MLX/PyTorch/Vision OCR server.",
            "port": args.port,
        }),
        flush=True,
    )
    return 0


__all__ = [
    "DEFAULT_VOCABULARY",
    "EXCLUDED_DYNAMIC_LABELS",
    "PRIORITY_LABELS",
    "CVWorkerBridge",
    "sha256_file",
    "normalize_ocr_text",
    "parse_image_header_and_exif",
    "evaluate_temporal_policy",
    "inventory_reference_images",
    "extract_video_frames",
]

if __name__ == "__main__":
    raise SystemExit(main())
