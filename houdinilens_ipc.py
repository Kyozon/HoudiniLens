"""Zero-copy shared-memory IPC and pure-Python OpenEXR v2 scanline I/O for HoudiniLens v3.0.

Provides:
- ``SharedBufferStore`` backed by ``multiprocessing.shared_memory`` (with a
  temp-file ``mmap`` fallback if POSIX shm segments are restricted).
- Zero-dependency multi-channel OpenEXR v2 scanline writer/reader supporting
  ``UINT`` (0), ``HALF`` (1), and ``FLOAT`` (2) pixel types, plus
  ``NO_COMPRESSION`` (0), ``ZIPS_COMPRESSION`` (2), and ``ZIP_COMPRESSION`` (3)
  with OpenEXR byte-reordering and delta-predictor coding.
"""

from __future__ import annotations

import array
import hashlib
import json
import mmap
import os
import struct
import tempfile
import threading
import uuid
import zlib
from multiprocessing import shared_memory
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

_EXR_MAGIC = b"\x76\x2f\x31\x01"
_EXR_VERSION = 2

UINT = 0
HALF = 1
FLOAT = 2

_TYPE_META = {
    UINT: ("I", 4, "uint32"),
    HALF: ("e", 2, "float16"),
    FLOAT: ("f", 4, "float32"),
}
_NAME_TO_TYPE = {
    "uint": UINT,
    "uint32": UINT,
    "i": UINT,
    "half": HALF,
    "float16": HALF,
    "f16": HALF,
    "e": HALF,
    "float": FLOAT,
    "float32": FLOAT,
    "f32": FLOAT,
    "f": FLOAT,
}

NO_COMPRESSION = 0
ZIPS_COMPRESSION = 2
ZIP_COMPRESSION = 3

_COMP_NAME_TO_ID = {
    "none": NO_COMPRESSION,
    "no_compression": NO_COMPRESSION,
    "zips": ZIPS_COMPRESSION,
    "zip": ZIP_COMPRESSION,
}
_COMP_ID_TO_NAME = {
    NO_COMPRESSION: "none",
    ZIPS_COMPRESSION: "zips",
    ZIP_COMPRESSION: "zip",
}


class SharedBufferStore:
    """Thread-safe shared-memory buffer registry for zero-copy array transfer."""

    def __init__(self, prefix: str = "hlshm_") -> None:
        self._prefix = str(prefix)
        self._lock = threading.RLock()
        self._segments: Dict[str, Dict[str, Any]] = {}

    def put_shared_array(
        self,
        data_bytes: bytes,
        shape: Sequence[int],
        dtype: str = "float32",
        channels: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload = bytes(data_bytes)
        size = len(payload)
        if size <= 0:
            raise ValueError("Shared buffer payload must be non-empty")
        digest = hashlib.sha256(payload).hexdigest()
        token = f"{self._prefix}{uuid.uuid4().hex[:16]}"
        backend = "shared_memory"
        shm_ref: Any = None
        mmap_path: Optional[str] = None

        try:
            shm = shared_memory.SharedMemory(name=token, create=True, size=size)
            shm.buf[:size] = payload
            shm_ref = shm
        except (PermissionError, OSError):
            backend = "mmap"
            fd, mmap_path = tempfile.mkstemp(prefix=self._prefix, suffix=".bin")
            try:
                os.write(fd, payload)
            finally:
                os.close(fd)

        handle = {
            "shm_name": token if backend == "shared_memory" else mmap_path,
            "backend": backend,
            "byte_length": size,
            "shape": [int(dim) for dim in shape],
            "dtype": str(dtype),
            "channels": list(channels) if channels is not None else [],
            "sha256": digest,
            "metadata": dict(metadata) if metadata is not None else {},
        }
        with self._lock:
            self._segments[str(handle["shm_name"])] = {
                "backend": backend,
                "shm": shm_ref,
                "path": mmap_path,
                "handle": dict(handle),
            }
        return handle

    def get_shared_array(self, handle: Dict[str, Any]) -> Tuple[bytes, Dict[str, Any]]:
        if not isinstance(handle, dict):
            raise ValueError("handle must be a dict")
        name = str(handle.get("shm_name") or "")
        backend = str(handle.get("backend") or "shared_memory")
        byte_length = int(handle.get("byte_length") or 0)
        expected_sha = handle.get("sha256")
        if not name or byte_length <= 0:
            raise ValueError("Invalid shared buffer handle")

        if backend == "shared_memory":
            shm = shared_memory.SharedMemory(name=name, create=False)
            try:
                data = bytes(shm.buf[:byte_length])
            finally:
                shm.close()
        elif backend == "mmap":
            with open(name, "rb") as fh:
                with mmap.mmap(fh.fileno(), length=byte_length, access=mmap.ACCESS_READ) as mm:
                    data = bytes(mm[:byte_length])
        else:
            raise ValueError(f"Unsupported shared buffer backend: {backend}")

        actual_sha = hashlib.sha256(data).hexdigest()
        if expected_sha and actual_sha != expected_sha:
            raise ValueError("shared_buffer_digest_mismatch")

        meta = {
            "shape": list(handle.get("shape") or []),
            "dtype": handle.get("dtype", "float32"),
            "channels": list(handle.get("channels") or []),
            "sha256": actual_sha,
            "byte_length": len(data),
            "backend": backend,
            "metadata": dict(handle.get("metadata") or {}),
        }
        return data, meta

    def release_shared_array(self, handle: Dict[str, Any]) -> bool:
        name = str((handle or {}).get("shm_name") or "")
        backend = str((handle or {}).get("backend") or "shared_memory")
        if not name:
            return False
        with self._lock:
            entry = self._segments.pop(name, None)

        released = False
        if entry is not None:
            if entry["backend"] == "shared_memory" and entry["shm"] is not None:
                shm = entry["shm"]
                try:
                    shm.close()
                except Exception:
                    pass
                try:
                    shm.unlink()
                    released = True
                except FileNotFoundError:
                    pass
            elif entry["backend"] == "mmap" and entry["path"]:
                try:
                    os.unlink(entry["path"])
                    released = True
                except FileNotFoundError:
                    pass
            return released

        # Cross-process release by handle when not registered in this instance.
        if backend == "shared_memory":
            try:
                shm = shared_memory.SharedMemory(name=name, create=False)
            except FileNotFoundError:
                return False
            try:
                shm.close()
                shm.unlink()
                return True
            except FileNotFoundError:
                return False
        if backend == "mmap":
            try:
                os.unlink(name)
                return True
            except FileNotFoundError:
                return False
        return False

    def cleanup_all_shared_arrays(self) -> int:
        with self._lock:
            handles = [dict(entry["handle"]) for entry in self._segments.values()]
        count = 0
        for handle in handles:
            if self.release_shared_array(handle):
                count += 1
        return count

    def active_count(self) -> int:
        with self._lock:
            return len(self._segments)


def _exr_zip_encode(raw: bytes) -> bytes:
    """OpenEXR ZIP/ZIPS predictor + byte-interleave + zlib compression."""
    n = len(raw)
    tmp = bytearray(n)
    half = (n + 1) // 2
    t1 = 0
    t2 = half
    for i in range(0, n, 2):
        tmp[t1] = raw[i]
        t1 += 1
        if i + 1 < n:
            tmp[t2] = raw[i + 1]
            t2 += 1
    # Forward delta predictor.
    prev = tmp[0] if n > 0 else 0
    for i in range(1, n):
        cur = tmp[i]
        tmp[i] = (cur - prev + 128) & 0xFF
        prev = cur
    return zlib.compress(bytes(tmp), level=6)


def _exr_zip_decode(compressed: bytes) -> bytes:
    """Inverse OpenEXR ZIP/ZIPS zlib decompression + predictor + reorder."""
    raw = bytearray(zlib.decompress(compressed))
    n = len(raw)
    if n == 0:
        return b""
    # Inverse delta predictor.
    for i in range(1, n):
        raw[i] = (raw[i - 1] + raw[i] - 128) & 0xFF
    out = bytearray(n)
    half = (n + 1) // 2
    t1 = 0
    t2 = half
    for i in range(0, n, 2):
        out[i] = raw[t1]
        t1 += 1
        if i + 1 < n:
            out[i + 1] = raw[t2]
            t2 += 1
    return bytes(out)


def _pack_exr_attr(name: str, attr_type: str, value_bytes: bytes) -> bytes:
    return (
        name.encode("ascii") + b"\x00"
        + attr_type.encode("ascii") + b"\x00"
        + struct.pack("<I", len(value_bytes))
        + value_bytes
    )


def _infer_pixel_type(name: str, explicit_map: Optional[Dict[str, Union[int, str]]]) -> int:
    if explicit_map and name in explicit_map:
        val = explicit_map[name]
        if isinstance(val, int) and val in _TYPE_META:
            return val
        key = str(val).strip().lower()
        if key in _NAME_TO_TYPE:
            return _NAME_TO_TYPE[key]
        raise ValueError(f"Unsupported EXR pixel type '{val}' for channel '{name}'")
    low = name.lower()
    if low.endswith("id") or low in {"primid", "instanceid", "materialid", "faceid", "objectid"}:
        return UINT
    return FLOAT


def _encode_channel_bytes(
    name: str,
    values: Any,
    pixel_type: int,
    expected_count: int,
) -> bytes:
    fmt_char, item_size, _label = _TYPE_META[pixel_type]
    if isinstance(values, (bytes, bytearray, memoryview)):
        raw = bytes(values)
        if len(raw) != expected_count * item_size:
            raise ValueError(
                f"Channel '{name}' raw byte length {len(raw)} != expected {expected_count * item_size}"
            )
        return raw
    if isinstance(values, array.array):
        if len(values) != expected_count:
            raise ValueError(f"Channel '{name}' length {len(values)} != expected {expected_count}")
        if values.typecode == fmt_char and item_size == values.itemsize:
            return values.tobytes()
    seq = list(values)
    if len(seq) != expected_count:
        raise ValueError(f"Channel '{name}' length {len(seq)} != expected {expected_count}")
    if pixel_type == UINT:
        seq = [max(0, int(v)) & 0xFFFFFFFF for v in seq]
    else:
        seq = [float(v) for v in seq]
    return struct.pack(f"<{expected_count}{fmt_char}", *seq)


def _decode_channel_bytes(raw: bytes, pixel_type: int, count: int) -> List[Union[int, float]]:
    fmt_char, item_size, _label = _TYPE_META[pixel_type]
    if len(raw) != count * item_size:
        raise ValueError(f"EXR channel buffer length {len(raw)} != expected {count * item_size}")
    return list(struct.unpack(f"<{count}{fmt_char}", raw))


def write_exr_channels(
    path: str,
    width: int,
    height: int,
    channels_dict: Dict[str, Any],
    *,
    channel_types: Optional[Dict[str, Union[int, str]]] = None,
    compression: str = "zips",
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write a multi-channel OpenEXR v2 scanline file using pure Python stdlib."""
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise ValueError("EXR width and height must be positive")
    if not channels_dict:
        raise ValueError("channels_dict must contain at least one channel")

    comp_key = str(compression or "zips").strip().lower()
    if comp_key not in _COMP_NAME_TO_ID:
        raise ValueError(f"Unsupported EXR compression '{compression}'. Choose none, zips, or zip.")
    comp_id = _COMP_NAME_TO_ID[comp_key]

    sorted_names = sorted(str(name) for name in channels_dict.keys())
    resolved_types: Dict[str, int] = {}
    channel_buffers: Dict[str, bytes] = {}
    total_pixels = w * h

    for name in sorted_names:
        ptype = _infer_pixel_type(name, channel_types)
        resolved_types[name] = ptype
        channel_buffers[name] = _encode_channel_bytes(name, channels_dict[name], ptype, total_pixels)

    chlist = bytearray()
    for name in sorted_names:
        chlist.extend(name.encode("ascii") + b"\x00")
        chlist.extend(struct.pack("<iiii", resolved_types[name], 0, 1, 1))
    chlist.append(0)

    box = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    header = bytearray()
    header.extend(_EXR_MAGIC)
    header.extend(struct.pack("<I", _EXR_VERSION))
    header.extend(_pack_exr_attr("channels", "chlist", bytes(chlist)))
    header.extend(_pack_exr_attr("compression", "compression", struct.pack("<B", comp_id)))
    header.extend(_pack_exr_attr("dataWindow", "box2i", box))
    header.extend(_pack_exr_attr("displayWindow", "box2i", box))
    header.extend(_pack_exr_attr("lineOrder", "lineOrder", struct.pack("<B", 0)))
    header.extend(_pack_exr_attr("pixelAspectRatio", "float", struct.pack("<f", 1.0)))
    header.extend(_pack_exr_attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0)))
    header.extend(_pack_exr_attr("screenWindowWidth", "float", struct.pack("<f", 1.0)))
    if metadata is not None:
        meta_bytes = json.dumps(metadata, sort_keys=True).encode("utf-8")
        header.extend(_pack_exr_attr("houdinilens_metadata", "string", meta_bytes))
    header.append(0)  # End of header.

    lines_per_chunk = 16 if comp_id == ZIP_COMPRESSION else 1
    chunks: List[Tuple[int, bytes]] = []
    for y_start in range(0, h, lines_per_chunk):
        y_end = min(h, y_start + lines_per_chunk)
        raw_chunk = bytearray()
        for y in range(y_start, y_end):
            for name in sorted_names:
                _fmt, item_size, _label = _TYPE_META[resolved_types[name]]
                row_bytes = w * item_size
                off = y * row_bytes
                raw_chunk.extend(channel_buffers[name][off:off + row_bytes])
        raw_bytes = bytes(raw_chunk)
        if comp_id == NO_COMPRESSION:
            packed = raw_bytes
        else:
            candidate = _exr_zip_encode(raw_bytes)
            packed = candidate if len(candidate) < len(raw_bytes) else raw_bytes
        chunks.append((y_start, packed))

    offset_table_pos = len(header)
    table_size = len(chunks) * 8
    cur_offset = offset_table_pos + table_size
    offsets: List[int] = []
    for _y_start, packed in chunks:
        offsets.append(cur_offset)
        cur_offset += 8 + len(packed)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.{uuid.uuid4().hex[:6]}.tmp"
    with open(tmp_path, "wb") as fh:
        fh.write(header)
        for off in offsets:
            fh.write(struct.pack("<Q", off))
        for y_start, packed in chunks:
            fh.write(struct.pack("<ii", y_start, len(packed)))
            fh.write(packed)
    os.replace(tmp_path, path)

    return {
        "path": path,
        "width": w,
        "height": h,
        "compression": _COMP_ID_TO_NAME[comp_id],
        "channels": sorted_names,
        "channel_types": {name: _TYPE_META[resolved_types[name]][2] for name in sorted_names},
        "file_size_bytes": os.path.getsize(path),
        "has_metadata": metadata is not None,
    }


def _parse_exr_header(data: bytes) -> Tuple[Dict[str, Any], int]:
    if not data.startswith(_EXR_MAGIC):
        raise ValueError("Not a valid OpenEXR file (bad magic bytes)")
    version_field = struct.unpack_from("<I", data, 4)[0]
    version = version_field & 0xFF
    if version != 2:
        raise ValueError(f"Unsupported OpenEXR version: {version}")
    flags = version_field & ~0xFF
    if flags & 0x0200:
        raise ValueError("Tiled OpenEXR files are not supported by pure-Python reader")

    pos = 8
    attrs: Dict[str, Tuple[str, bytes]] = {}
    while pos < len(data):
        name_end = data.find(b"\x00", pos)
        if name_end == -1:
            raise ValueError("Truncated OpenEXR header attribute name")
        if name_end == pos:
            pos += 1
            break
        attr_name = data[pos:name_end].decode("ascii")
        pos = name_end + 1
        type_end = data.find(b"\x00", pos)
        if type_end == -1:
            raise ValueError("Truncated OpenEXR header attribute type")
        attr_type = data[pos:type_end].decode("ascii")
        pos = type_end + 1
        attr_size = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        attr_val = data[pos:pos + attr_size]
        pos += attr_size
        attrs[attr_name] = (attr_type, attr_val)

    if "channels" not in attrs or "dataWindow" not in attrs or "compression" not in attrs:
        raise ValueError("OpenEXR missing required header attributes")

    ch_bytes = attrs["channels"][1]
    channels: List[Tuple[str, int]] = []
    cpos = 0
    while cpos < len(ch_bytes):
        if ch_bytes[cpos] == 0:
            break
        end = ch_bytes.find(b"\x00", cpos)
        ch_name = ch_bytes[cpos:end].decode("ascii")
        cpos = end + 1
        pixel_type, _plinear, _sx, _sy = struct.unpack_from("<iiii", ch_bytes, cpos)
        cpos += 16
        channels.append((ch_name, pixel_type))

    x_min, y_min, x_max, y_max = struct.unpack("<iiii", attrs["dataWindow"][1])
    width = x_max - x_min + 1
    height = y_max - y_min + 1
    comp_id = struct.unpack("<B", attrs["compression"][1])[0]
    metadata = None
    if "houdinilens_metadata" in attrs:
        metadata = json.loads(attrs["houdinilens_metadata"][1].decode("utf-8"))

    header_info = {
        "width": width,
        "height": height,
        "data_window": [x_min, y_min, x_max, y_max],
        "compression_id": comp_id,
        "compression": _COMP_ID_TO_NAME.get(comp_id, f"unknown_{comp_id}"),
        "channels_spec": channels,
        "channels": [name for name, _pt in channels],
        "channel_types": {name: _TYPE_META[pt][2] for name, pt in channels if pt in _TYPE_META},
        "metadata": metadata,
    }
    return header_info, pos


def inspect_exr_header(path: str) -> Dict[str, Any]:
    """Read metadata, dimensions, and channel schema from an OpenEXR file."""
    with open(path, "rb") as fh:
        data = fh.read()
    header_info, _pos = _parse_exr_header(data)
    header_info["path"] = path
    return header_info


def read_exr_channels(
    path: str,
    channel_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Read scanline channel data from a pure-Python/Houdini OpenEXR v2 file."""
    with open(path, "rb") as fh:
        data = fh.read()
    header_info, pos = _parse_exr_header(data)
    width = header_info["width"]
    height = header_info["height"]
    comp_id = header_info["compression_id"]
    if comp_id not in _COMP_ID_TO_NAME:
        raise ValueError(f"Unsupported OpenEXR compression id: {comp_id}")

    specs: List[Tuple[str, int]] = header_info["channels_spec"]
    wanted = set(channel_names) if channel_names is not None else {name for name, _ in specs}
    lines_per_chunk = 16 if comp_id == ZIP_COMPRESSION else 1
    num_chunks = (height + lines_per_chunk - 1) // lines_per_chunk
    offsets = list(struct.unpack_from(f"<{num_chunks}Q", data, pos))

    raw_channels: Dict[str, bytearray] = {name: bytearray() for name, _ in specs if name in wanted}
    y_min = header_info["data_window"][1]

    for off in offsets:
        _y_coord, packed_size = struct.unpack_from("<ii", data, off)
        packed = data[off + 8:off + 8 + packed_size]
        lines_in_chunk = min(lines_per_chunk, height - (_y_coord - y_min))
        expected_raw_size = sum(lines_in_chunk * width * _TYPE_META[pt][1] for _n, pt in specs)
        if comp_id == NO_COMPRESSION or packed_size == expected_raw_size:
            raw_chunk = packed
        else:
            raw_chunk = _exr_zip_decode(packed)
        if len(raw_chunk) != expected_raw_size:
            raise ValueError(
                f"Decoded EXR chunk size {len(raw_chunk)} != expected {expected_raw_size}"
            )
        cursor = 0
        for _line in range(lines_in_chunk):
            for ch_name, pt in specs:
                row_bytes = width * _TYPE_META[pt][1]
                if ch_name in raw_channels:
                    raw_channels[ch_name].extend(raw_chunk[cursor:cursor + row_bytes])
                cursor += row_bytes

    decoded: Dict[str, List[Union[int, float]]] = {}
    total_pixels = width * height
    for ch_name, pt in specs:
        if ch_name in raw_channels:
            decoded[ch_name] = _decode_channel_bytes(bytes(raw_channels[ch_name]), pt, total_pixels)

    return {
        "path": path,
        "width": width,
        "height": height,
        "compression": header_info["compression"],
        "channel_types": header_info["channel_types"],
        "metadata": header_info["metadata"],
        "channels": decoded,
    }


__all__ = [
    "UINT",
    "HALF",
    "FLOAT",
    "NO_COMPRESSION",
    "ZIPS_COMPRESSION",
    "ZIP_COMPRESSION",
    "SharedBufferStore",
    "write_exr_channels",
    "read_exr_channels",
    "inspect_exr_header",
]
