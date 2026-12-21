"""Visual intelligence for HoudiniLens v2.0: framing checks, image diffing,
PSNR/SSIM/IoU metrics, diff heatmaps, and contact-sheet composition.

Includes a zero-dependency pure-Python 8-bit RGB/RGBA PNG reader & writer
(``zlib`` + ``struct``) so visual analysis and contact sheets work even in
minimal Python or headless environments without Pillow/OpenCV/Qt. Uses Pillow
or Qt automatically when decoding JPEGs or other non-PNG formats.
"""

from __future__ import annotations

import base64
import math
import os
import struct
import tempfile
import zlib
from typing import Any, Dict, List, Optional, Tuple

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack("!I", len(data)) + chunk_type + data + struct.pack("!I", crc)


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def write_png_rgba(path: str, width: int, height: int, rgba_bytes: bytes) -> str:
    """Write an 8-bit RGBA PNG file using only the Python standard library."""
    if len(rgba_bytes) != width * height * 4:
        raise ValueError("rgba_bytes length must equal width * height * 4")
    stride = width * 4
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # Filter type 0 (None)
        raw.extend(rgba_bytes[y * stride:(y + 1) * stride])
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 6, 0, 0, 0)
    compressed = zlib.compress(bytes(raw), level=6)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(_PNG_SIGNATURE)
        handle.write(_png_chunk(b"IHDR", ihdr))
        handle.write(_png_chunk(b"IDAT", compressed))
        handle.write(_png_chunk(b"IEND", b""))
    return path


def read_png_rgba(path: str) -> Tuple[int, int, bytearray]:
    """Read an 8-bit non-interlaced RGB/RGBA/Grayscale PNG into RGBA bytes."""
    with open(path, "rb") as handle:
        data = handle.read()
    if not data.startswith(_PNG_SIGNATURE):
        raise ValueError("Not a PNG file")
    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat = bytearray()
    while pos + 8 <= len(data):
        length = struct.unpack("!I", data[pos:pos + 4])[0]
        chunk_type = data[pos + 4:pos + 8]
        chunk_data = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack("!IIBBBBB", chunk_data)
        elif chunk_type == b"IDAT":
            idat.extend(chunk_data)
        elif chunk_type == b"IEND":
            break
    if bit_depth != 8 or interlace != 0:
        raise ValueError(f"Unsupported PNG format (bit_depth={bit_depth}, interlace={interlace})")
    channels_map = {0: 1, 2: 3, 4: 2, 6: 4}
    if color_type not in channels_map:
        raise ValueError(f"Unsupported PNG color_type={color_type}")
    bpp = channels_map[color_type]
    stride = width * bpp
    raw = zlib.decompress(bytes(idat))
    recon = bytearray(height * stride)
    src_pos = 0
    for y in range(height):
        ftype = raw[src_pos]
        src_pos += 1
        row_start = y * stride
        prev_start = (y - 1) * stride
        for x in range(stride):
            val = raw[src_pos + x]
            a = recon[row_start + x - bpp] if x >= bpp else 0
            b = recon[prev_start + x] if y > 0 else 0
            c = recon[prev_start + x - bpp] if (y > 0 and x >= bpp) else 0
            if ftype == 0:
                recon[row_start + x] = val
            elif ftype == 1:
                recon[row_start + x] = (val + a) & 0xFF
            elif ftype == 2:
                recon[row_start + x] = (val + b) & 0xFF
            elif ftype == 3:
                recon[row_start + x] = (val + ((a + b) >> 1)) & 0xFF
            elif ftype == 4:
                recon[row_start + x] = (val + _paeth_predictor(a, b, c)) & 0xFF
            else:
                raise ValueError(f"Unsupported PNG filter type {ftype}")
        src_pos += stride

    if color_type == 6:
        return width, height, recon
    rgba = bytearray(width * height * 4)
    dst = 0
    for i in range(0, len(recon), bpp):
        if color_type == 2:
            rgba[dst:dst + 4] = bytes((recon[i], recon[i + 1], recon[i + 2], 255))
        elif color_type == 0:
            g = recon[i]
            rgba[dst:dst + 4] = bytes((g, g, g, 255))
        elif color_type == 4:
            g = recon[i]
            rgba[dst:dst + 4] = bytes((g, g, g, recon[i + 1]))
        dst += 4
    return width, height, rgba


def load_image_rgba(path: str) -> Tuple[int, int, bytearray]:
    """Load an image file into ``(width, height, rgba_bytearray)``."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"Image file not found: {path}")
    if path.lower().endswith(".png"):
        try:
            return read_png_rgba(path)
        except Exception:
            pass
    # Optional Pillow path.
    try:
        from PIL import Image as PILImage  # type: ignore

        with PILImage.open(path) as img:
            conv = img.convert("RGBA")
            return conv.width, conv.height, bytearray(conv.tobytes())
    except ImportError:
        pass
    # Optional Qt path (available inside Houdini).
    for mod_name in ("PySide6.QtGui", "PySide2.QtGui"):
        try:
            qt_gui = __import__(mod_name, fromlist=["QImage"])
            qimg = qt_gui.QImage(path)
            if not qimg.isNull():
                converted = qimg.convertToFormat(qt_gui.QImage.Format_RGBA8888)
                ptr = converted.bits()
                raw = bytes(ptr[:converted.width() * converted.height() * 4])
                return converted.width(), converted.height(), bytearray(raw)
        except Exception:
            continue
    return read_png_rgba(path)


def _resize_nearest(
    src_w: int,
    src_h: int,
    src_rgba: bytearray,
    dst_w: int,
    dst_h: int,
) -> bytearray:
    if src_w == dst_w and src_h == dst_h:
        return src_rgba
    out = bytearray(dst_w * dst_h * 4)
    for y in range(dst_h):
        sy = min(src_h - 1, int(y * src_h / dst_h))
        for x in range(dst_w):
            sx = min(src_w - 1, int(x * src_w / dst_w))
            si = (sy * src_w + sx) * 4
            di = (y * dst_w + x) * 4
            out[di:di + 4] = src_rgba[si:si + 4]
    return out


def _framing_from_rgba(
    width: int,
    height: int,
    rgba: bytearray,
    bg_threshold: int = 25,
    border_margin: int = 4,
) -> Dict[str, Any]:
    min_x, min_y = width, height
    max_x, max_y = -1, -1
    fg_count = 0
    total = width * height
    for y in range(height):
        row = y * width * 4
        for x in range(width):
            i = row + x * 4
            if max(rgba[i], rgba[i + 1], rgba[i + 2]) > bg_threshold:
                fg_count += 1
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
    if fg_count == 0:
        return {
            "width": width,
            "height": height,
            "is_blank": True,
            "clipped": False,
            "foreground_ratio": 0.0,
            "bounds": None,
        }
    clipped = (
        min_x < border_margin
        or min_y < border_margin
        or max_x >= width - border_margin
        or max_y >= height - border_margin
    )
    return {
        "width": width,
        "height": height,
        "is_blank": False,
        "clipped": bool(clipped),
        "foreground_ratio": round(fg_count / max(1, total), 4),
        "bounds": [min_x, min_y, max_x, max_y],
    }


def analyze_image_framing(
    image_path: str,
    bg_threshold: int = 25,
    border_margin: int = 4,
) -> Dict[str, Any]:
    """Detect blank renders, foreground bounds, coverage ratio, and border clipping."""
    w, h, rgba = load_image_rgba(image_path)
    info = _framing_from_rgba(w, h, rgba, bg_threshold=bg_threshold, border_margin=border_margin)
    info["path"] = image_path
    return info


def compare_images(
    image_a_path: str,
    image_b_path: str,
    *,
    diff_output_path: Optional[str] = None,
    threshold: float = 0.05,
    bg_threshold: int = 25,
    include_base64: bool = True,
) -> Dict[str, Any]:
    """Compare two images with MAE, RMSE, PSNR, SSIM, silhouette IoU, and a diff heatmap."""
    wa, ha, a = load_image_rgba(image_a_path)
    wb, hb, b = load_image_rgba(image_b_path)
    target_w, target_h = wa, ha
    resized = (wa != wb or ha != hb)
    if resized:
        b = _resize_nearest(wb, hb, b, target_w, target_h)

    pixel_count = target_w * target_h
    diff_rgba = bytearray(pixel_count * 4)
    abs_err_sum = 0.0
    sq_err_sum = 0.0
    changed_pixels = 0
    fg_inter = 0
    fg_union = 0
    lum_a_sum = 0.0
    lum_b_sum = 0.0
    lum_a_sq = 0.0
    lum_b_sq = 0.0
    lum_ab = 0.0

    for p in range(pixel_count):
        i = p * 4
        ar, ag, ab = a[i], a[i + 1], a[i + 2]
        br, bg, bb = b[i], b[i + 1], b[i + 2]
        dr = abs(ar - br) / 255.0
        dg = abs(ag - bg) / 255.0
        db = abs(ab - bb) / 255.0
        mean_d = (dr + dg + db) / 3.0
        abs_err_sum += mean_d
        sq_err_sum += (dr * dr + dg * dg + db * db) / 3.0
        if mean_d > threshold:
            changed_pixels += 1

        fa = max(ar, ag, ab) > bg_threshold
        fb = max(br, bg, bb) > bg_threshold
        if fa and fb:
            fg_inter += 1
        if fa or fb:
            fg_union += 1

        la = (0.299 * ar + 0.587 * ag + 0.114 * ab) / 255.0
        lb = (0.299 * br + 0.587 * bg + 0.114 * bb) / 255.0
        lum_a_sum += la
        lum_b_sum += lb
        lum_a_sq += la * la
        lum_b_sq += lb * lb
        lum_ab += la * lb

        # Heatmap: red/magenta highlights where B brightened or changed strongly, cyan where darkened.
        amp = min(1.0, mean_d * 4.0)
        if mean_d > threshold:
            if lb >= la:
                diff_rgba[i] = min(255, int(255 * amp))
                diff_rgba[i + 1] = int(40 * (1.0 - amp))
                diff_rgba[i + 2] = int(90 * amp)
            else:
                diff_rgba[i] = 0
                diff_rgba[i + 1] = min(255, int(220 * amp))
                diff_rgba[i + 2] = min(255, int(255 * amp))
        else:
            gray = int(la * 90.0)
            diff_rgba[i] = gray
            diff_rgba[i + 1] = gray
            diff_rgba[i + 2] = gray
        diff_rgba[i + 3] = 255

    n = float(max(1, pixel_count))
    mae = abs_err_sum / n
    rmse = math.sqrt(sq_err_sum / n)
    psnr = 99.0 if rmse <= 1e-12 else (20.0 * math.log10(1.0 / rmse))

    mu_a = lum_a_sum / n
    mu_b = lum_b_sum / n
    var_a = max(0.0, lum_a_sq / n - mu_a * mu_a)
    var_b = max(0.0, lum_b_sq / n - mu_b * mu_b)
    cov_ab = (lum_ab / n) - mu_a * mu_b
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim = ((2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2)) / (
        (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    )
    silhouette_iou = 1.0 if fg_union == 0 else (fg_inter / float(fg_union))

    out_path = diff_output_path or os.path.join(
        tempfile.gettempdir(),
        f"houdinilens_diff_{os.getpid()}.png",
    )
    write_png_rgba(out_path, target_w, target_h, bytes(diff_rgba))

    result: Dict[str, Any] = {
        "image_a": image_a_path,
        "image_b": image_b_path,
        "resolution": [target_w, target_h],
        "resized_b_to_match_a": resized,
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "psnr_db": round(psnr, 2),
        "ssim": round(ssim, 5),
        "changed_pixel_ratio": round(changed_pixels / n, 5),
        "silhouette_iou": round(silhouette_iou, 5),
        "framing_a": _framing_from_rgba(wa, ha, a, bg_threshold=bg_threshold),
        "framing_b": _framing_from_rgba(target_w, target_h, b, bg_threshold=bg_threshold),
        "diff_image_path": out_path,
        "format": "png",
    }
    if include_base64:
        with open(out_path, "rb") as handle:
            result["image_base64"] = base64.b64encode(handle.read()).decode("ascii")
    return result


def compose_contact_sheet(
    image_entries: List[Dict[str, Any]],
    *,
    columns: int = 2,
    tile_width: int = 384,
    tile_height: int = 384,
    output_path: Optional[str] = None,
    include_base64: bool = True,
) -> Dict[str, Any]:
    """Composite multiple images into a single labeled contact-sheet PNG.

    Each entry accepts ``path`` or ``image_base64`` plus optional ``label`` and
    ``verdict`` (``"pass"``=green header bar, ``"fail"``/``"error"``=red,
    ``"inconclusive"``=amber, otherwise slate).
    """
    if not image_entries:
        raise ValueError("image_entries must be a non-empty list")
    cols = max(1, min(int(columns), len(image_entries)))
    rows = math.ceil(len(image_entries) / cols)
    tw = max(32, int(tile_width))
    th = max(32, int(tile_height))
    header_h = 10
    gap = 6
    canvas_w = cols * tw + (cols + 1) * gap
    canvas_h = rows * (th + header_h) + (rows + 1) * gap

    canvas = bytearray([24, 26, 32, 255] * (canvas_w * canvas_h))
    verdict_colors = {
        "pass": (46, 196, 118, 255),
        "fail": (235, 76, 76, 255),
        "error": (235, 76, 76, 255),
        "inconclusive": (235, 179, 52, 255),
    }

    tiles_meta: List[Dict[str, Any]] = []
    temp_files: List[str] = []
    try:
        for idx, entry in enumerate(image_entries):
            row = idx // cols
            col = idx % cols
            ox = gap + col * (tw + gap)
            oy = gap + row * (th + header_h + gap)
            verdict = str(entry.get("verdict") or "").lower()
            bar_color = verdict_colors.get(verdict, (90, 104, 130, 255))

            # Draw status bar header.
            bar_row_bytes = bytes(bar_color) * tw
            for hy in range(header_h):
                start = ((oy + hy) * canvas_w + ox) * 4
                canvas[start:start + tw * 4] = bar_row_bytes

            img_path = entry.get("path")
            if not img_path and entry.get("image_base64"):
                fd, tmp_p = tempfile.mkstemp(prefix="hl_tile_", suffix=".png")
                os.close(fd)
                with open(tmp_p, "wb") as handle:
                    handle.write(base64.b64decode(entry["image_base64"]))
                img_path = tmp_p
                temp_files.append(tmp_p)

            if img_path and os.path.isfile(img_path):
                iw, ih, irgba = load_image_rgba(img_path)
                tile = _resize_nearest(iw, ih, irgba, tw, th)
                for ty in range(th):
                    src_start = ty * tw * 4
                    dst_start = ((oy + header_h + ty) * canvas_w + ox) * 4
                    canvas[dst_start:dst_start + tw * 4] = tile[src_start:src_start + tw * 4]
            tiles_meta.append({
                "index": idx,
                "label": entry.get("label") or f"tile_{idx}",
                "verdict": verdict or None,
                "bounds": [ox, oy, ox + tw, oy + header_h + th],
            })
    finally:
        for tmp_p in temp_files:
            try:
                os.unlink(tmp_p)
            except OSError:
                pass

    out_path = output_path or os.path.join(
        tempfile.gettempdir(),
        f"houdinilens_contact_{os.getpid()}.png",
    )
    write_png_rgba(out_path, canvas_w, canvas_h, bytes(canvas))
    result: Dict[str, Any] = {
        "path": out_path,
        "format": "png",
        "resolution": [canvas_w, canvas_h],
        "tile_count": len(tiles_meta),
        "columns": cols,
        "rows": rows,
        "tiles": tiles_meta,
    }
    if include_base64:
        with open(out_path, "rb") as handle:
            result["image_base64"] = base64.b64encode(handle.read()).decode("ascii")
    return result


__all__ = [
    "write_png_rgba",
    "read_png_rgba",
    "load_image_rgba",
    "analyze_image_framing",
    "compare_images",
    "compose_contact_sheet",
]
