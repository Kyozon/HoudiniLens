"""Modern Houdini 21/22 pipeline pillars for HoudiniLens v3.0:
- Solaris OpenUSD composition debugging & reversible ``.usda`` overlay authoring.
- Copernicus 2D/3D GPU COP network inspection & PBR layer validation.
- APEX packed character/rig graph inspection, type-safe patching, & pose evaluation.
- PDG / TOPs network inspection & cooperative execution telemetry.
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
import math
import os
import re
import struct
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import hou  # type: ignore
except ImportError:  # pragma: no cover
    hou = None  # type: ignore

try:
    from .houdinilens_contracts import failure
    from .houdinilens_ipc import read_exr_channels
    from .houdinilens_vision import read_png_rgba, write_png_rgba
except ImportError:
    from houdinilens_contracts import failure
    from houdinilens_ipc import read_exr_channels
    from houdinilens_vision import read_png_rgba, write_png_rgba

_PRIM_SEG_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DECL_LINE_RE = re.compile(r'^\s*(def|over|class)\s+(?:[A-Za-z_][A-Za-z0-9_]*\s+)?"([^"]*)"')
_COLOR_INPUT_NAMES = frozenset({
    "base_color",
    "diffuse_color",
    "specular_color",
    "coat_color",
    "transmission_color",
    "subsurface_color",
    "emission_color",
    "sheen_color",
    "diffuseColor",
    "emissiveColor",
    "specularColor",
    "displayColor",
})
_ASSET_INPUT_NAMES = frozenset({"file", "filename"})

_APEX_TYPE_COMPAT = {
    ("Float", "Float"),
    ("Int", "Int"),
    ("Bool", "Bool"),
    ("String", "String"),
    ("Vector3", "Vector3"),
    ("Vector4", "Vector4"),
    ("Matrix3", "Matrix3"),
    ("Matrix4", "Matrix4"),
    ("Geometry", "Geometry"),
    ("AnimChannel", "AnimChannel"),
    ("Float", "Int"),
    ("Int", "Float"),
    ("Dict", "Dict"),
    ("Any", "Any"),
}


def _apex_types_compatible(src_type: str, dst_type: str) -> bool:
    s = str(src_type or "Any").strip()
    d = str(dst_type or "Any").strip()
    if s == "Any" or d == "Any":
        return True
    return (s, d) in _APEX_TYPE_COMPAT


def _escape_usda_string(value: Any) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")


def _validate_prim_segment(seg: str, full_path: str) -> str:
    if not seg or "/" in seg or not _PRIM_SEG_RE.match(seg):
        raise ValueError(
            f"Invalid USD prim name segment '{seg}' in path '{full_path}' "
            "(must match ^[A-Za-z_][A-Za-z0-9_]*$ and contain no '/')."
        )
    return seg


def _parse_prim_segments(prim_path: str) -> List[str]:
    path = str(prim_path or "").strip()
    if not path.startswith("/"):
        raise ValueError(f"USD prim_path must start with '/': {prim_path!r}")
    parts = [p for p in path.split("/") if p]
    if not parts:
        raise ValueError(f"USD prim_path cannot be root '/': {prim_path!r}")
    return [_validate_prim_segment(seg, path) for seg in parts]


def _format_num(value: float) -> str:
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite float value in USDA overlay: {value!r}")
    if fv == 0.0:
        return "0"
    return repr(fv)


def _format_usd_tuple(vals: Sequence[Any]) -> str:
    return "(" + ", ".join(_format_num(float(v)) for v in vals) + ")"


def _infer_usda_type_and_value(attr: str, val: Any, sdf_type: Optional[str] = None) -> Tuple[str, str]:
    leaf = attr.split(":")[-1]
    leaf_low = leaf.lower()
    explicit = str(sdf_type).strip() if sdf_type else ""

    if explicit == "asset" or (
        not explicit
        and (
            (isinstance(val, dict) and "asset" in val)
            or (isinstance(val, str) and val.startswith("@") and val.endswith("@") and len(val) >= 2)
            or (leaf_low in _ASSET_INPUT_NAMES and isinstance(val, str))
        )
    ):
        raw_asset = val["asset"] if isinstance(val, dict) and "asset" in val else str(val)
        clean_path = str(raw_asset).strip()
        if clean_path.startswith("@") and clean_path.endswith("@") and len(clean_path) >= 2:
            clean_path = clean_path[1:-1]
        clean_path = clean_path.replace("@", "")
        return "asset", f"@{clean_path}@"

    if explicit == "bool" or (not explicit and isinstance(val, bool)):
        return "bool", ("true" if bool(val) else "false")

    if explicit == "int" or (not explicit and isinstance(val, int) and not isinstance(val, bool)):
        return "int", str(int(val))

    if explicit == "int[]":
        items = ", ".join(str(int(x)) for x in (val or []))
        return "int[]", f"[{items}]"

    if explicit in {"float", "double"} or (not explicit and isinstance(val, float)):
        return (explicit or "float"), _format_num(float(val))

    if explicit == "float[]":
        items = ", ".join(_format_num(float(x)) for x in (val or []))
        return "float[]", f"[{items}]"

    if explicit == "token[]":
        items = ", ".join(f'"{_escape_usda_string(x)}"' for x in (val or []))
        return "token[]", f"[{items}]"

    if explicit == "token":
        return "token", f'"{_escape_usda_string(val)}"'

    if explicit == "string":
        return "string", f'"{_escape_usda_string(val)}"'

    if explicit == "matrix4d":
        rows = ", ".join(_format_usd_tuple(row) for row in val)
        return "matrix4d", f"( {rows} )"

    if explicit in {"float2", "float3", "float4", "color3f", "color4f", "normal3f", "vector3f", "point3f"}:
        return explicit, _format_usd_tuple(val)

    if isinstance(val, (list, tuple)):
        if len(val) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
            return "float2", _format_usd_tuple(val)
        if len(val) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
            is_color = ("color" in attr.lower()) or (leaf in _COLOR_INPUT_NAMES)
            return ("color3f" if is_color else "float3"), _format_usd_tuple(val)
        if len(val) == 4 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
            is_color = "color" in attr.lower()
            return ("color4f" if is_color else "float4"), _format_usd_tuple(val)

    return (explicit or "string"), f'"{_escape_usda_string(val)}"'


def _infer_connect_type(attr: str, sdf_type: Optional[str] = None) -> str:
    if sdf_type:
        return str(sdf_type).strip()
    leaf = attr.split(":")[-1]
    low = leaf.lower()
    if "color" in low or leaf in _COLOR_INPUT_NAMES:
        return "color3f"
    if "normal" in low or "tangent" in low:
        return "vector3f"
    return "float"


def _to_usd_row_vector_matrix(raw_m: Sequence[Sequence[float]], convention: Optional[str] = None) -> List[List[float]]:
    m = [[float(v) for v in row] for row in raw_m]
    if len(m) != 4 or any(len(r) != 4 for r in m):
        raise ValueError("world_transform must be a 4x4 matrix")
    conv = str(convention or "").strip().lower()
    if conv == "usd_row_vector":
        return m
    if conv == "column_vector":
        return [[m[j][i] for j in range(4)] for i in range(4)]
    col3_nonzero = any(abs(m[i][3]) > 1e-12 for i in range(3))
    row3_nonzero = any(abs(m[3][j]) > 1e-12 for j in range(3))
    if row3_nonzero and not col3_nonzero:
        return m
    return [[m[j][i] for j in range(4)] for i in range(4)]


def _new_prim_node(name: str) -> Dict[str, Any]:
    return {
        "name": name,
        "specifier": "over",
        "prim_type": None,
        "api_schemas": [],
        "variants": OrderedDict(),
        "props": OrderedDict(),
        "children": OrderedDict(),
    }


def _ensure_prim_node(root: Dict[str, Any], segments: Sequence[str]) -> Dict[str, Any]:
    cur = root
    for seg in segments:
        if seg not in cur["children"]:
            cur["children"][seg] = _new_prim_node(seg)
        cur = cur["children"][seg]
    return cur


def _add_api_schema(node: Dict[str, Any], schema: str) -> None:
    if schema not in node["api_schemas"]:
        node["api_schemas"].append(schema)


def _emit_prim_node(node: Dict[str, Any], lines: List[str], indent: int = 0) -> None:
    pad = "    " * indent
    inner_pad = "    " * (indent + 1)
    header = f'{node["specifier"]} {node["prim_type"]} "{node["name"]}"' if node["prim_type"] else f'{node["specifier"]} "{node["name"]}"'

    meta_lines: List[str] = []
    if node["api_schemas"]:
        joined = ", ".join(f'"{s}"' for s in node["api_schemas"])
        meta_lines.append(f"{inner_pad}prepend apiSchemas = [{joined}]")
    if node["variants"]:
        meta_lines.append(f"{inner_pad}variants = {{")
        for vset, vsel in node["variants"].items():
            meta_lines.append(f'{inner_pad}    string {vset} = "{_escape_usda_string(vsel)}"')
        meta_lines.append(f"{inner_pad}}}")

    if meta_lines:
        lines.append(f"{pad}{header} (")
        lines.extend(meta_lines)
        lines.append(f"{pad}) {{")
    else:
        lines.append(f"{pad}{header}")
        lines.append(f"{pad}{{")

    for prop_line in node["props"].values():
        lines.append(f"{inner_pad}{prop_line}")

    children = list(node["children"].values())
    if node["props"] and children:
        lines.append("")
    for idx, child in enumerate(children):
        _emit_prim_node(child, lines, indent=indent + 1)
        if idx < len(children) - 1:
            lines.append("")

    lines.append(f"{pad}}}")


def _render_usda_overlay(edits: Sequence[Dict[str, Any]], layer_comment: str = "HoudiniLens v3.1 Overlay") -> str:
    root = _new_prim_node("")
    for edit in edits:
        raw_path = str(edit.get("prim_path") or "").strip()
        if not raw_path:
            continue
        segments = _parse_prim_segments(raw_path)
        node = _ensure_prim_node(root, segments)
        op = str(edit.get("op") or edit.get("type") or "").lower()

        if op in {"define_prim", "def"}:
            prim_type = str(edit.get("prim_type") or edit.get("type_name") or "").strip() or None
            if prim_type and not _PRIM_SEG_RE.match(prim_type):
                raise ValueError(f"Invalid USD prim_type {prim_type!r} for {raw_path}")
            node["specifier"] = "def"
            node["prim_type"] = prim_type
            info_id = edit.get("info_id")
            if info_id is not None:
                node["props"]["info:id"] = f'uniform token info:id = "{_escape_usda_string(info_id)}"'
            # Allow inline shader inputs alongside define_prim if provided.
            inputs_map = edit.get("inputs") or {}
            if isinstance(inputs_map, dict):
                for k, v in inputs_map.items():
                    aname = str(k) if str(k).startswith("inputs:") else f"inputs:{k}"
                    t, lit = _infer_usda_type_and_value(aname, v)
                    node["props"][aname] = f"{t} {aname} = {lit}"
        elif op == "bind_material":
            mat_path = str(edit["material_path"]).strip()
            purpose = str(edit.get("material_purpose") or "").strip().lower()
            _add_api_schema(node, "MaterialBindingAPI")
            rel_name = f"material:binding:{purpose}" if purpose in {"full", "preview"} else "material:binding"
            node["props"][rel_name] = f"rel {rel_name} = <{mat_path}>"
        elif op == "bind_subset_material":
            subset_name = _validate_prim_segment(str(edit.get("subset_name") or "").strip(), raw_path)
            mat_path = str(edit["material_path"]).strip()
            purpose = str(edit.get("material_purpose") or "").strip().lower()
            face_indices = edit.get("face_indices")
            define_subset = bool(edit.get("define_subset")) or (face_indices is not None)
            sub_node = _ensure_prim_node(node, [subset_name])
            if define_subset:
                sub_node["specifier"] = "def"
                sub_node["prim_type"] = "GeomSubset"
            _add_api_schema(sub_node, "MaterialBindingAPI")
            sub_node["props"]["elementType"] = 'uniform token elementType = "face"'
            family = str(edit.get("family_name") or "materialBind")
            sub_node["props"]["familyName"] = f'uniform token familyName = "{_escape_usda_string(family)}"'
            if face_indices is not None:
                idxs = ", ".join(str(int(i)) for i in face_indices)
                sub_node["props"]["indices"] = f"int[] indices = [{idxs}]"
            rel_name = f"material:binding:{purpose}" if purpose in {"full", "preview"} else "material:binding"
            sub_node["props"][rel_name] = f"rel {rel_name} = <{mat_path}>"
        elif op == "set_visibility":
            vis = str(edit["visibility"])
            node["props"]["visibility"] = f'token visibility = "{_escape_usda_string(vis)}"'
        elif op == "set_purpose":
            purp = str(edit["purpose"])
            node["props"]["purpose"] = f'token purpose = "{_escape_usda_string(purp)}"'
        elif op == "set_variant":
            vset = _validate_prim_segment(str(edit["variant_set"]).strip(), raw_path)
            node["variants"][vset] = str(edit["variant"])
        elif op in {"set_attribute", "set_material_param", "set_shader_input"}:
            attr = str(edit.get("attribute") or edit.get("param") or edit.get("input") or "value").strip()
            if op == "set_shader_input" and not attr.startswith("inputs:"):
                attr = f"inputs:{attr}"
            val = edit.get("value")
            sdf_type, lit = _infer_usda_type_and_value(attr, val, edit.get("sdf_type"))
            node["props"][attr] = f"{sdf_type} {attr} = {lit}"
        elif op == "connect_shader_input":
            in_attr = str(edit.get("input") or edit.get("attribute") or "").strip()
            if not in_attr:
                raise ValueError(f"connect_shader_input requires 'input' on {raw_path}")
            if not in_attr.startswith("inputs:"):
                in_attr = f"inputs:{in_attr}"
            src_prim = str(edit["source_prim"]).strip()
            if not src_prim.startswith("/"):
                raise ValueError(f"connect_shader_input source_prim must start with '/': {src_prim!r}")
            src_out = str(edit.get("source_output") or "out").strip()
            if src_out.startswith("outputs:"):
                src_out = src_out[len("outputs:"):]
            conn_type = _infer_connect_type(in_attr, edit.get("sdf_type"))
            node["props"][f"{in_attr}.connect"] = f"{conn_type} {in_attr}.connect = <{src_prim}.outputs:{src_out}>"
        elif op == "connect_output":
            out_name = str(edit.get("output_name") or edit.get("output") or "surface").strip()
            if out_name.startswith("outputs:"):
                out_name = out_name[len("outputs:"):]
            src_prim = str(edit["source_prim"]).strip()
            if not src_prim.startswith("/"):
                raise ValueError(f"connect_output source_prim must start with '/': {src_prim!r}")
            src_out = str(edit.get("source_output") or "out").strip()
            if src_out.startswith("outputs:"):
                src_out = src_out[len("outputs:"):]
            out_type = str(edit.get("sdf_type") or "token").strip()
            node["props"][f"outputs:{out_name}.connect"] = (
                f"{out_type} outputs:{out_name}.connect = <{src_prim}.outputs:{src_out}>"
            )
        elif op == "set_world_transform":
            row_m = _to_usd_row_vector_matrix(edit["world_transform"], edit.get("matrix_convention"))
            rows = ", ".join(_format_usd_tuple(row) for row in row_m)
            node["props"]["xformOp:transform"] = f"matrix4d xformOp:transform = ( {rows} )"
            node["props"]["xformOpOrder"] = 'uniform token[] xformOpOrder = ["xformOp:transform"]'

    lines = [
        "#usda 1.0",
        "(",
        f'    doc = "{_escape_usda_string(layer_comment)}"',
        ")",
        "",
    ]
    top_children = list(root["children"].values())
    for idx, child in enumerate(top_children):
        _emit_prim_node(child, lines, indent=0)
        lines.append("")
    return "\n".join(lines)


def validate_usda_syntax(usda_text: str) -> Dict[str, Any]:
    """Validate USDA text structurally (pure Python) and with OpenUSD ``pxr.Sdf`` when installed."""
    text = str(usda_text or "")
    stripped = text.lstrip()
    if not stripped.startswith("#usda 1.0"):
        return {"valid": False, "validator": "structural", "error": "USDA layer must start with '#usda 1.0'."}

    # Check prim declaration names contain no '/' and match identifier rules.
    for lineno, line in enumerate(text.splitlines(), start=1):
        m = _DECL_LINE_RE.match(line)
        if m:
            prim_name = m.group(2)
            if "/" in prim_name or not _PRIM_SEG_RE.match(prim_name):
                return {
                    "valid": False,
                    "validator": "structural",
                    "error": f"Line {lineno}: invalid USD prim name '{prim_name}' (must not contain '/' and must match identifier syntax).",
                }

    # Check balanced delimiters outside quoted strings and comments.
    stack: List[str] = []
    pairs = {"}": "{", ")": "(", "]": "["}
    in_str = False
    in_asset = False
    escaped = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        elif in_asset:
            if ch == "@":
                in_asset = False
        else:
            if ch == "#":
                nl = text.find("\n", i)
                if nl == -1:
                    break
                i = nl + 1
                continue
            if ch == '"':
                in_str = True
            elif ch == "@":
                in_asset = True
            elif ch in "{([":
                stack.append(ch)
            elif ch in "})]":
                if not stack or stack[-1] != pairs[ch]:
                    return {"valid": False, "validator": "structural", "error": f"Unmatched closing delimiter '{ch}'."}
                stack.pop()
        i += 1
    if in_str:
        return {"valid": False, "validator": "structural", "error": "Unterminated string literal in USDA text."}
    if in_asset:
        return {"valid": False, "validator": "structural", "error": "Unterminated asset literal '@' in USDA text."}
    if stack:
        return {"valid": False, "validator": "structural", "error": f"Unclosed delimiter '{stack[-1]}' in USDA text."}

    try:
        from pxr import Sdf  # type: ignore
    except ImportError:
        return {"valid": True, "validator": "structural", "error": None}

    try:
        anon = Sdf.Layer.CreateAnonymous(".usda")
        ok = anon.ImportFromString(text)
        if not ok:
            return {"valid": False, "validator": "pxr.Sdf", "error": "Sdf.Layer.ImportFromString returned False."}
        return {"valid": True, "validator": "pxr.Sdf", "error": None}
    except Exception as exc:
        return {"valid": False, "validator": "pxr.Sdf", "error": str(exc)}


def _json_safe_usd_val(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if hasattr(val, "path"):
        return str(val.path)
    if isinstance(val, (list, tuple)):
        return [_json_safe_usd_val(v) for v in val]
    try:
        seq = list(val)
        return [_json_safe_usd_val(v) for v in seq]
    except Exception:
        return str(val)


def _sample_texture_mean_rgb(resolved_path: str) -> Optional[List[float]]:
    if not resolved_path or not os.path.isfile(resolved_path):
        return None
    ext = os.path.splitext(resolved_path)[1].lower()
    try:
        if ext == ".png":
            w, h, rgba = read_png_rgba(resolved_path)
            total = w * h
            if total <= 0:
                return None
            step = max(1, total // 4096)
            sr = sg = sb = cnt = 0.0
            for idx in range(0, total, step):
                off = idx * 4
                sr += (rgba[off] / 255.0) ** 2.2
                sg += (rgba[off + 1] / 255.0) ** 2.2
                sb += (rgba[off + 2] / 255.0) ** 2.2
                cnt += 1.0
            return [round(sr / cnt, 5), round(sg / cnt, 5), round(sb / cnt, 5)] if cnt > 0 else None
        if ext == ".exr":
            exr = read_exr_channels(resolved_path, channel_names=["R", "G", "B"])
            r_ch = exr["channels"].get("R")
            g_ch = exr["channels"].get("G")
            b_ch = exr["channels"].get("B")
            if not (r_ch and g_ch and b_ch):
                return None
            total = len(r_ch)
            step = max(1, total // 4096)
            sr = sg = sb = cnt = 0.0
            for idx in range(0, total, step):
                rv, gv, bv = float(r_ch[idx]), float(g_ch[idx]), float(b_ch[idx])
                if math.isfinite(rv) and math.isfinite(gv) and math.isfinite(bv):
                    sr += rv
                    sg += gv
                    sb += bv
                    cnt += 1.0
            return [round(sr / cnt, 5), round(sg / cnt, 5), round(sb / cnt, 5)] if cnt > 0 else None
    except Exception:
        return None
    return None


def _default_pbr_summary(mat_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    src = dict(mat_dict or {})
    alb_raw = src.get("albedo")
    if isinstance(alb_raw, (list, tuple)) and len(alb_raw) >= 3:
        albedo = [float(alb_raw[0]), float(alb_raw[1]), float(alb_raw[2])]
    else:
        albedo = [0.7, 0.7, 0.7]
    emi_raw = src.get("emission")
    if isinstance(emi_raw, (list, tuple)) and len(emi_raw) >= 3:
        emission = [float(emi_raw[0]), float(emi_raw[1]), float(emi_raw[2])]
    else:
        emission = [0.0, 0.0, 0.0]
    return {
        "surface_shader_path": src.get("surface_shader_path"),
        "surface_shader_id": src.get("surface_shader_id"),
        "albedo": albedo,
        "albedo_textured": bool(src.get("albedo_textured", False)),
        "roughness": float(src.get("roughness", 0.5)),
        "metallic": float(src.get("metallic", 0.0)),
        "specular_weight": float(src.get("specular_weight", 1.0)),
        "ior": float(src.get("ior", 1.5)),
        "transmission": float(src.get("transmission", 0.0)),
        "coat": float(src.get("coat", 0.0)),
        "coat_roughness": float(src.get("coat_roughness", 0.1)),
        "emission": emission,
        "textured_channels": sorted(str(c) for c in (src.get("textured_channels") or [])),
    }


def extract_usd_material_network(
    stage: Any,
    material_path: str,
    time_code: Optional[float] = None,
) -> Dict[str, Any]:
    """Extract MaterialX / UsdPreviewSurface / Karma shader graph, textures, and PBR summary."""
    mat_path = str(material_path or "")
    if not mat_path:
        return {
            "material_path": "",
            "found": False,
            "shaders": [],
            "textures": [],
            "pbr_summary": _default_pbr_summary(),
            **_default_pbr_summary(),
        }

    if isinstance(stage, dict):
        mats = dict(stage.get("materials") or {})
        raw_mat = mats.get(mat_path)
        if not raw_mat:
            return {
                "material_path": mat_path,
                "found": False,
                "shaders": [],
                "textures": [],
                "pbr_summary": _default_pbr_summary(),
                **_default_pbr_summary(),
            }
        raw_dict = dict(raw_mat)
        pbr_in = dict(raw_dict.get("pbr_summary") or {})
        merged = {**raw_dict, **pbr_in}
        shaders = list(raw_dict.get("shaders") or [])
        textures = list(raw_dict.get("textures") or [])
        if textures and not merged.get("textured_channels"):
            merged["textured_channels"] = sorted({str(t.get("channel") or t.get("target_input") or "") for t in textures if t.get("channel") or t.get("target_input")})
        pbr = _default_pbr_summary(merged)
        return {
            "material_path": mat_path,
            "found": True,
            "surface_context": raw_dict.get("surface_context") or "fixture",
            "shaders": shaders,
            "textures": textures,
            "pbr_summary": pbr,
            **pbr,
        }

    try:
        from pxr import Sdf, Usd, UsdShade  # type: ignore
    except ImportError as exc:
        raise RuntimeError("OpenUSD 'pxr' is required to inspect a native USD material") from exc

    tc = Usd.TimeCode(time_code) if time_code is not None else Usd.TimeCode.Default()
    mat_prim = stage.GetPrimAtPath(mat_path)
    if not mat_prim or not mat_prim.IsValid():
        pbr = _default_pbr_summary()
        return {
            "material_path": mat_path,
            "found": False,
            "shaders": [],
            "textures": [],
            "pbr_summary": pbr,
            **pbr,
        }

    mat_api = UsdShade.Material(mat_prim)
    surf_shader = None
    surf_context = ""
    for ctx in ("mtlx", "kma", ""):
        try:
            src_pair = mat_api.ComputeSurfaceSource(ctx)
        except Exception:
            src_pair = (None, "")
        if src_pair and src_pair[0]:
            surf_shader = src_pair[0]
            surf_context = ctx or "universal"
            break

    visited_paths = set()
    queue: List[Any] = []
    if surf_shader is not None:
        p = surf_shader.GetPrim()
        if p and p.IsValid():
            queue.append(p)
            visited_paths.add(str(p.GetPath()))
    for child in mat_prim.GetChildren():
        cp = str(child.GetPath())
        if cp not in visited_paths and (child.IsA(UsdShade.Shader) or child.IsA(UsdShade.NodeGraph)):
            queue.append(child)
            visited_paths.add(cp)
            for desc in Usd.PrimRange(child):
                dp = str(desc.GetPath())
                if dp not in visited_paths and (desc.IsA(UsdShade.Shader) or desc.IsA(UsdShade.NodeGraph)):
                    queue.append(desc)
                    visited_paths.add(dp)

    shaders_by_path: Dict[str, Dict[str, Any]] = {}
    upstream_edges: Dict[str, List[Tuple[str, str]]] = {}  # src_prim_path -> [(dst_prim_path, dst_input)]
    texture_entries: List[Dict[str, Any]] = []

    idx = 0
    while idx < len(queue):
        prim = queue[idx]
        idx += 1
        ppath = str(prim.GetPath())
        is_shader = prim.IsA(UsdShade.Shader)
        shader_id = ""
        if is_shader:
            sh = UsdShade.Shader(prim)
            id_attr = sh.GetIdAttr()
            if id_attr and id_attr.IsValid():
                raw_id = id_attr.Get(tc)
                shader_id = str(raw_id) if raw_id is not None else ""
            if surf_shader is None and any(tok in shader_id.lower() for tok in ("standard_surface", "open_pbr", "previewsurface", "kma_")):
                surf_shader = sh
                surf_context = "child_fallback"
            inputs_iter = sh.GetInputs()
        else:
            ng = UsdShade.NodeGraph(prim)
            inputs_iter = ng.GetInputs()

        prim_stack = prim.GetPrimStack()
        winning_layer = str(prim_stack[0].layer.identifier) if prim_stack else ""
        inputs_data: Dict[str, Any] = {}
        connections_data: Dict[str, List[Dict[str, str]]] = {}

        for inp in inputs_iter:
            iname = str(inp.GetBaseName())
            val = inp.Get(tc)
            attr = inp.GetAttr()
            type_name = str(attr.GetTypeName()) if attr and attr.IsValid() else ""
            if isinstance(val, Sdf.AssetPath):
                ap = str(val.path or "")
                rp = str(val.resolvedPath or "")
                check_path = rp or ap
                if "<UDIM>" in check_path:
                    check_path = check_path.replace("<UDIM>", "1001")
                exists = bool(check_path and os.path.isfile(check_path))
                inputs_data[iname] = {"asset_path": ap, "resolved_path": rp, "exists_on_disk": exists}
                texture_entries.append({
                    "shader_path": ppath,
                    "shader_id": shader_id,
                    "input_name": iname,
                    "asset_path": ap,
                    "resolved_path": rp,
                    "exists_on_disk": exists,
                    "channel": None,
                })
            elif val is not None:
                inputs_data[iname] = _json_safe_usd_val(val)

            try:
                conn_sources = inp.GetConnectedSources()[0]
            except Exception:
                conn_sources = []
            if conn_sources:
                conn_list = []
                for src in conn_sources:
                    sp = src.source.GetPrim()
                    sp_path = str(sp.GetPath()) if sp and sp.IsValid() else ""
                    conn_list.append({
                        "source_prim": sp_path,
                        "source_output": str(src.sourceName),
                        "type_name": type_name,
                    })
                    if sp_path:
                        upstream_edges.setdefault(sp_path, []).append((ppath, iname))
                        if sp_path not in visited_paths:
                            visited_paths.add(sp_path)
                            queue.append(sp)
                connections_data[iname] = conn_list

        shaders_by_path[ppath] = {
            "path": ppath,
            "kind": "shader" if is_shader else "nodegraph",
            "shader_id": shader_id,
            "winning_layer": winning_layer,
            "inputs": inputs_data,
            "connections": connections_data,
        }

    surf_path = str(surf_shader.GetPrim().GetPath()) if surf_shader is not None else ""
    surf_entry = shaders_by_path.get(surf_path, {})
    surf_inputs = dict(surf_entry.get("inputs") or {})
    surf_conns = dict(surf_entry.get("connections") or {})

    # Trace each discovered texture downstream to the surface shader input channel.
    def _trace_channels(start_path: str) -> List[str]:
        found: List[str] = []
        seen = {start_path}
        stk = [start_path]
        while stk:
            cur = stk.pop()
            for dst_p, dst_in in upstream_edges.get(cur, []):
                if dst_p == surf_path:
                    if dst_in not in found:
                        found.append(dst_in)
                elif dst_p not in seen:
                    seen.add(dst_p)
                    stk.append(dst_p)
        return found

    textured_channels = set(surf_conns.keys())
    albedo_tex_path = ""
    for tex in texture_entries:
        chans = _trace_channels(tex["shader_path"])
        tex["channel"] = chans[0] if chans else tex["input_name"]
        tex["target_channels"] = chans
        for c in chans:
            textured_channels.add(c)
            if c in {"base_color", "diffuseColor", "diffuse_color"} and not albedo_tex_path:
                cand = tex["resolved_path"] or tex["asset_path"]
                if "<UDIM>" in cand:
                    cand = cand.replace("<UDIM>", "1001")
                albedo_tex_path = cand

    def _fval(keys: Sequence[str], default: float) -> float:
        for k in keys:
            if k in surf_inputs and isinstance(surf_inputs[k], (int, float)) and not isinstance(surf_inputs[k], bool):
                return float(surf_inputs[k])
        return float(default)

    def _rgbval(keys: Sequence[str], default: List[float]) -> Tuple[List[float], bool]:
        for k in keys:
            v = surf_inputs.get(k)
            if isinstance(v, (list, tuple)) and len(v) >= 3:
                return [float(v[0]), float(v[1]), float(v[2])], True
        return list(default), False

    base_weight = _fval(("base",), 1.0)
    albedo, has_const_albedo = _rgbval(("base_color", "diffuseColor", "diffuse_color"), [0.7, 0.7, 0.7])
    albedo_textured = any(c in textured_channels for c in ("base_color", "diffuseColor", "diffuse_color"))
    if albedo_textured and not has_const_albedo and albedo_tex_path:
        sampled = _sample_texture_mean_rgb(albedo_tex_path)
        if sampled is not None:
            albedo = sampled
    albedo = [round(max(0.0, c * base_weight), 6) for c in albedo]

    emi_weight = _fval(("emission",), 1.0)
    emi_raw, has_emi_color = _rgbval(("emission_color", "emissiveColor", "emissionColor"), [0.0, 0.0, 0.0])
    if "emission" in surf_inputs and not has_emi_color and emi_weight > 0.0:
        emi_raw = [1.0, 1.0, 1.0]
    emission = [round(max(0.0, c * emi_weight), 6) for c in emi_raw]

    pbr = _default_pbr_summary({
        "surface_shader_path": surf_path or None,
        "surface_shader_id": surf_entry.get("shader_id") or None,
        "albedo": albedo,
        "albedo_textured": albedo_textured,
        "roughness": max(0.0, min(1.0, _fval(("specular_roughness", "roughness"), 0.5))),
        "metallic": max(0.0, min(1.0, _fval(("metalness", "metallic"), 0.0))),
        "specular_weight": max(0.0, _fval(("specular",), 1.0)),
        "ior": max(1.0, _fval(("specular_IOR", "ior"), 1.5)),
        "transmission": max(0.0, min(1.0, _fval(("transmission",), 0.0))),
        "coat": max(0.0, min(1.0, _fval(("coat", "clearcoat"), 0.0))),
        "coat_roughness": max(0.0, min(1.0, _fval(("coat_roughness", "clearcoatRoughness"), 0.1))),
        "emission": emission,
        "textured_channels": sorted(textured_channels),
    })

    return {
        "material_path": mat_path,
        "found": True,
        "surface_context": surf_context,
        "shaders": list(shaders_by_path.values()),
        "textures": texture_entries,
        "pbr_summary": pbr,
        **pbr,
    }



class ModernHoudiniMixin:
    """Mixin implementing Solaris composition, Copernicus, APEX, and TOPs tools."""

    def _modern_hou(self):
        return getattr(self, "_hou_override", None) or hou

    def _modern_undo(self, label: str):
        h = self._modern_hou()
        undos = getattr(h, "undos", None) if h is not None else None
        if undos is not None and callable(getattr(undos, "group", None)):
            return undos.group(label)
        return contextlib.nullcontext()

    # ------------------------------------------------------------------
    # Solaris OpenUSD Composition & Overlay Sublayer Authoring
    # ------------------------------------------------------------------

    def inspect_usd_composition(
        self,
        lop_path: str,
        prim_path: str = "/",
        attribute_name: Optional[str] = None,
        time_code: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Inspect USD layer stack, composition arcs, winning opinions, variants, and collections."""
        h = self._modern_hou()
        if h is None:
            raise RuntimeError("Houdini module 'hou' is unavailable")
        node = h.node(lop_path)
        if node is None:
            raise ValueError(f"LOP node not found: {lop_path}")
        stage = node.stage() if callable(getattr(node, "stage", None)) else None
        if stage is None:
            raise RuntimeError(f"Solaris stage unavailable on {lop_path}")

        if isinstance(stage, dict):
            layers = list(stage.get("layer_stack") or [])
            comp_map = dict(stage.get("composition") or {})
            entry = dict(comp_map.get(prim_path) or {})
            arcs = list(entry.get("arcs") or [])
            arcs.sort(key=lambda a: int(a.get("strength_rank", 99)))
            prop_opinions = dict(entry.get("properties") or {})
            winning = None
            if attribute_name and attribute_name in prop_opinions:
                stack = list(prop_opinions[attribute_name])
                stack.sort(key=lambda o: int(o.get("strength_rank", 99)))
                winning = stack[0] if stack else None
            elif arcs:
                winning = arcs[0]
            return {
                "lop_path": lop_path,
                "prim_path": prim_path,
                "attribute_name": attribute_name,
                "layer_stack": layers,
                "composition_arcs": arcs,
                "winning_opinion": winning,
                "variant_sets": dict(entry.get("variant_sets") or {}),
                "collections": list(stage.get("collections") or []),
            }

        try:
            from pxr import Usd  # type: ignore
        except ImportError as exc:
            raise RuntimeError("OpenUSD 'pxr' is required to inspect a native USD stage") from exc

        layer_stack = [
            {"identifier": str(l.identifier), "dirty": bool(l.dirty)}
            for l in stage.GetLayerStack()
        ]
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            raise ValueError(f"USD prim not found: {prim_path}")

        query = Usd.PrimCompositionQuery(prim)
        arcs = []
        for idx, arc in enumerate(query.GetCompositionArcs()):
            layer = arc.GetTargetLayer()
            arcs.append({
                "strength_rank": idx,
                "arc_type": str(arc.GetArcType()),
                "layer": str(layer.identifier) if layer else None,
                "prim_path": str(arc.GetTargetPrimPath()),
            })
        winning = arcs[0] if arcs else None
        if attribute_name:
            prop = prim.GetProperty(attribute_name)
            if prop and prop.IsValid():
                stack = prop.GetPropertyStack(Usd.TimeCode(time_code) if time_code is not None else Usd.TimeCode.Default())
                if stack:
                    winning = {
                        "strength_rank": 0,
                        "layer": str(stack[0].layer.identifier),
                        "property_path": str(stack[0].path),
                        "value": str(prop.Get()),
                    }
        vsets = {}
        for name in prim.GetVariantSets().GetNames():
            vs = prim.GetVariantSet(name)
            vsets[name] = {"available": list(vs.GetVariantNames()), "selected": vs.GetVariantSelection()}
        return {
            "lop_path": lop_path,
            "prim_path": prim_path,
            "attribute_name": attribute_name,
            "layer_stack": layer_stack,
            "composition_arcs": arcs,
            "winning_opinion": winning,
            "variant_sets": vsets,
            "collections": [],
        }

    def author_usd_overlay_layer(
        self,
        lop_path: str,
        layer_save_path: str,
        edits: Sequence[Dict[str, Any]],
        *,
        attach_sublayer: bool = True,
        authorization: Optional[Dict[str, Any]] = None,
        undo_label: str = "HoudiniLens: USD Overlay",
    ) -> Dict[str, Any]:
        """Write a validated, isolated reversible ``.usda`` overlay sublayer and enforce protected-prim locks."""
        if hasattr(self, "_check_usd_edits_protection"):
            try:
                self._check_usd_edits_protection(edits, authorization=authorization)
            except PermissionError as exc:
                return failure(
                    "unauthorized_protected_edit",
                    str(exc),
                    origin="houdini.modern.author_usd_overlay_layer",
                )

        try:
            usda_text = _render_usda_overlay(edits)
        except ValueError as exc:
            return failure(
                "invalid_usda_syntax",
                str(exc),
                origin="houdini.modern.author_usd_overlay_layer",
            )

        validation = validate_usda_syntax(usda_text)
        if not validation.get("valid"):
            return failure(
                "invalid_usda_syntax",
                f"Generated USDA overlay failed {validation.get('validator')} validation: {validation.get('error')}",
                origin="houdini.modern.author_usd_overlay_layer",
                details=validation,
            )

        os.makedirs(os.path.dirname(os.path.abspath(layer_save_path)), exist_ok=True)
        with open(layer_save_path, "w", encoding="utf-8") as fh:
            fh.write(usda_text)

        validated_by = str(validation.get("validator") or "structural")
        try:
            from pxr import Sdf  # type: ignore
        except ImportError:
            Sdf = None  # type: ignore
        if Sdf is not None:
            try:
                opened = Sdf.Layer.FindOrOpen(layer_save_path)
                if opened is None:
                    return failure(
                        "invalid_usda_syntax",
                        f"OpenUSD Sdf.Layer.FindOrOpen returned None for {layer_save_path}",
                        origin="houdini.modern.author_usd_overlay_layer",
                    )
                opened.Reload(force=True)
                validated_by = "pxr.Sdf"
            except Exception as exc:
                return failure(
                    "invalid_usda_syntax",
                    f"OpenUSD failed to reopen written overlay {layer_save_path}: {exc}",
                    origin="houdini.modern.author_usd_overlay_layer",
                )

        attached = False
        sublayer_node_path = None
        h = self._modern_hou()
        if attach_sublayer and h is not None:
            node = h.node(lop_path)
            if node is not None:
                with self._modern_undo(undo_label):
                    stage = node.stage() if callable(getattr(node, "stage", None)) else None
                    if isinstance(stage, dict):
                        stage.setdefault("layer_stack", []).insert(0, {"identifier": layer_save_path, "dirty": False, "is_overlay": True})
                        attached = True
                    elif callable(getattr(node, "parent", None)) and node.parent() is not None:
                        parent = node.parent()
                        if callable(getattr(parent, "createNode", None)):
                            sub = parent.createNode("sublayer", "hl_overlay")
                            if sub.parm("filepath1") is not None:
                                sub.parm("filepath1").set(layer_save_path)
                            sub.setInput(0, node)
                            sublayer_node_path = str(sub.path())
                            attached = True
        return {
            "layer_save_path": layer_save_path,
            "edit_count": len(edits),
            "attached_sublayer": attached,
            "sublayer_node_path": sublayer_node_path,
            "undo_group": undo_label,
            "validated_by": validated_by,
        }

    def inspect_material_network(
        self,
        lop_path: str,
        material_path: Optional[str] = None,
        *,
        prim_path: Optional[str] = None,
        face_id: Optional[int] = None,
        time_code: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Inspect a USD MaterialX / UsdPreviewSurface / Karma shader graph directly or via prim/face subset binding."""
        h = self._modern_hou()
        if h is None:
            raise RuntimeError("Houdini module 'hou' is unavailable")
        node = h.node(lop_path)
        if node is None:
            raise ValueError(f"LOP node not found: {lop_path}")
        stage = node.stage() if callable(getattr(node, "stage", None)) else None
        if stage is None:
            raise RuntimeError(f"Solaris stage unavailable on {lop_path}")

        resolved_from: Optional[Dict[str, Any]] = None
        target_mat = str(material_path or "").strip()

        if not target_mat and prim_path:
            subset_path = ""
            mat_source = "unbound"
            if isinstance(stage, dict):
                mesh = next(
                    (m for m in (stage.get("meshes") or []) if str(m.get("usd_prim")) == prim_path),
                    None,
                )
                if mesh is None:
                    return failure(
                        "prim_not_found",
                        f"Mesh prim not found in stage fixture: {prim_path}",
                        origin="houdini.modern.inspect_material_network",
                    )
                if face_id is not None:
                    fid = int(face_id)
                    for sub in mesh.get("geom_subsets") or []:
                        if fid in {int(i) for i in (sub.get("face_indices") or [])}:
                            cand = str(sub.get("material_path") or "")
                            if cand:
                                target_mat = cand
                                subset_path = str(sub.get("subset_path") or sub.get("subset_name") or "")
                                mat_source = "geom_subset"
                                break
                if not target_mat:
                    target_mat = str(mesh.get("material_path") or "")
                    mat_source = str(mesh.get("material_source") or ("mesh_binding" if target_mat else "unbound"))
            else:
                try:
                    from pxr import Usd, UsdGeom, UsdShade  # type: ignore
                except ImportError as exc:
                    raise RuntimeError("OpenUSD 'pxr' is required to inspect a native USD material") from exc
                prim = stage.GetPrimAtPath(prim_path)
                if not prim or not prim.IsValid():
                    return failure(
                        "prim_not_found",
                        f"USD prim not found: {prim_path}",
                        origin="houdini.modern.inspect_material_network",
                    )
                if face_id is not None and prim.IsA(UsdGeom.Mesh):
                    fid = int(face_id)
                    mesh_api = UsdGeom.Mesh(prim)
                    seen_subs = set()
                    candidates = list(UsdGeom.Subset.GetAllGeomSubsets(mesh_api))
                    try:
                        candidates += list(UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets())
                    except Exception:
                        pass
                    for sub in candidates:
                        sp = str(sub.GetPath())
                        if sp in seen_subs:
                            continue
                        seen_subs.add(sp)
                        elem_type = str(sub.GetElementTypeAttr().Get() or "face").lower()
                        if elem_type not in {"face", ""}:
                            continue
                        indices = list(sub.GetIndicesAttr().Get() or [])
                        if fid not in indices:
                            continue
                        bm = UsdShade.MaterialBindingAPI(sub.GetPrim()).ComputeBoundMaterial()[0]
                        if bm:
                            target_mat = str(bm.GetPath())
                            subset_path = sp
                            mat_source = "geom_subset"
                            break
                        rel = sub.GetPrim().GetRelationship("material:binding")
                        if rel and rel.IsValid():
                            targets = rel.GetTargets()
                            if targets:
                                target_mat = str(targets[0])
                                subset_path = sp
                                mat_source = "geom_subset"
                                break
                if not target_mat:
                    bm = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
                    if bm:
                        target_mat = str(bm.GetPath())
                        mat_source = "mesh_binding" if prim.HasRelationship("material:binding") else "inherited"
            resolved_from = {
                "prim_path": prim_path,
                "face_id": int(face_id) if face_id is not None else None,
                "geom_subset": subset_path,
                "material_source": mat_source,
            }

        if not target_mat:
            return failure(
                "material_unbound",
                f"No material binding resolved for prim={prim_path!r}, face_id={face_id!r}, material_path={material_path!r}",
                origin="houdini.modern.inspect_material_network",
                details={"resolved_from": resolved_from},
            )

        info = extract_usd_material_network(stage, target_mat, time_code=time_code)
        info["lop_path"] = lop_path
        if resolved_from is not None:
            info["resolved_from"] = resolved_from
        return info

    # ------------------------------------------------------------------
    # Copernicus 2D/3D GPU COPs
    # ------------------------------------------------------------------

    def inspect_copernicus_network(self, cop_net_path: str) -> Dict[str, Any]:
        h = self._modern_hou()
        if h is None:
            raise RuntimeError("Houdini module 'hou' is unavailable")
        net = h.node(cop_net_path)
        if net is None:
            raise ValueError(f"Copernicus network not found: {cop_net_path}")
        nodes = []
        for child in sorted(list(net.children() or []), key=lambda n: str(n.name())):
            tname = str(child.type().name()) if callable(getattr(child, "type", None)) else ""
            layers = list(child.planes() if callable(getattr(child, "planes", None)) else getattr(child, "layers", lambda: [])())
            res = None
            if callable(getattr(child, "xRes", None)) and callable(getattr(child, "yRes", None)):
                res = [int(child.xRes()), int(child.yRes())]
            elif hasattr(child, "resolution"):
                rval = child.resolution() if callable(child.resolution) else child.resolution
                res = [int(rval[0]), int(rval[1])]
            gpu_enabled = bool(child.isOpenCL() if callable(getattr(child, "isOpenCL", None)) else getattr(child, "gpu_enabled", False))
            nodes.append({
                "name": str(child.name()),
                "path": str(child.path()),
                "type": tname,
                "layers": layers,
                "resolution": res,
                "gpu_enabled": gpu_enabled,
            })
        return {"cop_net_path": cop_net_path, "node_count": len(nodes), "nodes": nodes}

    def validate_copernicus_layer(
        self,
        cop_node_path: str,
        layer_name: str = "C",
        channel_role: str = "auto",
        expectations: Optional[Dict[str, Any]] = None,
        preview_png_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate PBR energy ranges, tangent-space normal validity, NaNs, and range collapse."""
        h = self._modern_hou()
        if h is None:
            raise RuntimeError("Houdini module 'hou' is unavailable")
        node = h.node(cop_node_path)
        if node is None:
            raise ValueError(f"Copernicus node not found: {cop_node_path}")

        if callable(getattr(node, "get_layer_pixels", None)):
            w, h_px, n_ch, flat = node.get_layer_pixels(layer_name)
        elif callable(getattr(node, "allPixelsAsString", None)):
            w = int(node.xRes())
            h_px = int(node.yRes())
            raw = node.allPixelsAsString(plane=layer_name)
            total_floats = len(raw) // 4
            n_ch = max(1, total_floats // max(1, w * h_px))
            flat = list(struct.unpack(f"<{total_floats}f", raw))
        else:
            return {
                "cop_node_path": cop_node_path,
                "layer_name": layer_name,
                "verdict": "inconclusive",
                "passed": None,
                "reason": "cop_pixel_buffer_api_unavailable",
            }

        role = str(channel_role or "auto").strip().lower()
        if role == "auto":
            ln = layer_name.lower()
            if "albedo" in ln or "basecolor" in ln or ln in {"c", "color"}:
                role = "albedo"
            elif "norm" in ln or ln == "n":
                role = "normal_tangent"
            elif "rough" in ln:
                role = "roughness"
            elif "metal" in ln:
                role = "metallic"
            else:
                role = "mask"

        exp = dict(expectations or {})
        total_px = int(w) * int(h_px)
        vals = [float(v) for v in flat]
        finite_vals = [v for v in vals if math.isfinite(v)]
        nan_inf = len(vals) - len(finite_vals)
        issues: List[str] = []
        if nan_inf > 0:
            issues.append(f"non_finite_pixels:{nan_inf}")

        if finite_vals:
            sorted_v = sorted(finite_vals)
            vmin, vmax = sorted_v[0], sorted_v[-1]
            vmean = sum(sorted_v) / len(sorted_v)
            p05 = sorted_v[int(0.05 * (len(sorted_v) - 1))]
            p50 = sorted_v[int(0.50 * (len(sorted_v) - 1))]
            p95 = sorted_v[int(0.95 * (len(sorted_v) - 1))]
        else:
            vmin = vmax = vmean = p05 = p50 = p95 = 0.0

        if role == "albedo":
            lo = float(exp.get("min_albedo", 0.02))
            hi = float(exp.get("max_albedo", 0.90))
            if vmax > hi:
                issues.append(f"albedo_energy_exceeds_max:{vmax:.3f}>{hi:.3f}")
            if vmin < lo:
                issues.append(f"albedo_crushed_below_min:{vmin:.3f}<{lo:.3f}")
        elif role == "normal_tangent" and n_ch >= 3:
            tol = float(exp.get("unit_tolerance", 0.08))
            bad_len = 0
            bad_z = 0
            for i in range(total_px):
                off = i * n_ch
                nx, ny, nz = vals[off] * 2.0 - 1.0, vals[off + 1] * 2.0 - 1.0, vals[off + 2] * 2.0 - 1.0
                if math.isfinite(nx) and math.isfinite(ny) and math.isfinite(nz):
                    mag = math.sqrt(nx * nx + ny * ny + nz * nz)
                    if abs(mag - 1.0) > tol:
                        bad_len += 1
                    if nz <= 0.0:
                        bad_z += 1
            if bad_len > 0:
                issues.append(f"tangent_normal_non_unit:{bad_len}")
            if bad_z > 0:
                issues.append(f"tangent_normal_negative_z:{bad_z}")
        elif role in {"roughness", "metallic", "mask"}:
            if vmin < -1e-4 or vmax > 1.0 + 1e-4:
                issues.append(f"{role}_out_of_unit_range:[{vmin:.3f},{vmax:.3f}]")
            if abs(vmax - vmin) < 1e-5 and not exp.get("allow_constant", False):
                issues.append(f"{role}_constant_flat_buffer:{vmean:.3f}")

        if preview_png_path and total_px > 0:
            rgba = bytearray(total_px * 4)
            for i in range(total_px):
                off_s = i * n_ch
                r = vals[off_s] if n_ch >= 1 else 0.0
                g = vals[off_s + 1] if n_ch >= 2 else r
                b = vals[off_s + 2] if n_ch >= 3 else r
                a = vals[off_s + 3] if n_ch >= 4 else 1.0
                off_d = i * 4
                for ci, cv in enumerate((r, g, b, a)):
                    if not math.isfinite(cv):
                        rgba[off_d + ci] = 255 if ci in (0, 3) else 0
                    else:
                        rgba[off_d + ci] = max(0, min(255, int(round(max(0.0, min(1.0, cv)) * 255.0))))
            write_png_rgba(preview_png_path, int(w), int(h_px), bytes(rgba))

        passed = len(issues) == 0
        return {
            "cop_node_path": cop_node_path,
            "layer_name": layer_name,
            "channel_role": role,
            "resolution": [int(w), int(h_px)],
            "channels": int(n_ch),
            "nan_inf_count": nan_inf,
            "stats": {
                "min": round(vmin, 5),
                "max": round(vmax, 5),
                "mean": round(vmean, 5),
                "p05": round(p05, 5),
                "p50": round(p50, 5),
                "p95": round(p95, 5),
            },
            "passed": passed,
            "verdict": "pass" if passed else "fail",
            "issues": issues,
            "preview_png_path": preview_png_path,
        }

    # ------------------------------------------------------------------
    # APEX Packed Character & Rig Graphs
    # ------------------------------------------------------------------

    def _get_apex_graph_dict(self, node_path: str, packed_prim_name: Optional[str] = None) -> Tuple[Any, Dict[str, Any]]:
        h = self._modern_hou()
        if h is None:
            raise RuntimeError("Houdini module 'hou' is unavailable")
        node = h.node(node_path)
        if node is None:
            raise ValueError(f"APEX node not found: {node_path}")
        if callable(getattr(node, "get_apex_graph", None)):
            return node, node.get_apex_graph(packed_prim_name)
        geo = node.geometry() if callable(getattr(node, "geometry", None)) else None
        if geo is not None and callable(getattr(geo, "get_apex_graph", None)):
            return node, geo.get_apex_graph(packed_prim_name)
        raise RuntimeError(f"Packed APEX graph API unavailable on {node_path}")

    def inspect_apex_graph(
        self,
        node_path: str,
        packed_prim_name: Optional[str] = None,
        detail: str = "standard",
    ) -> Dict[str, Any]:
        _node, graph = self._get_apex_graph_dict(node_path, packed_prim_name=packed_prim_name)
        nodes = dict(graph.get("nodes") or {})
        wires = list(graph.get("wires") or [])
        mismatches: List[Dict[str, Any]] = []
        dangling: List[Dict[str, Any]] = []

        for wire in wires:
            src_n = nodes.get(wire["source_node"])
            dst_n = nodes.get(wire["target_node"])
            if src_n is None or dst_n is None:
                dangling.append(dict(wire))
                continue
            src_ports = dict(src_n.get("outputs") or {})
            dst_ports = dict(dst_n.get("inputs") or {})
            st = src_ports.get(wire["source_port"])
            dt = dst_ports.get(wire["target_port"])
            if st is None or dt is None:
                dangling.append(dict(wire))
                continue
            if not _apex_types_compatible(st, dt):
                mismatches.append({
                    **wire,
                    "source_type": st,
                    "target_type": dt,
                })

        return {
            "node_path": node_path,
            "packed_prim_name": packed_prim_name or graph.get("name"),
            "node_count": len(nodes),
            "wire_count": len(wires),
            "promoted_inputs": dict(graph.get("promoted_inputs") or {}),
            "promoted_outputs": dict(graph.get("promoted_outputs") or {}),
            "type_mismatches": mismatches,
            "dangling_wires": dangling,
            "nodes": nodes if detail != "summary" else sorted(nodes.keys()),
            "wires": wires if detail != "summary" else [],
        }

    def patch_apex_graph(
        self,
        node_path: str,
        operations: Sequence[Dict[str, Any]],
        packed_prim_name: Optional[str] = None,
        verify_cook: bool = True,
        undo_label: str = "HoudiniLens: Patch APEX Graph",
    ) -> Dict[str, Any]:
        node, graph = self._get_apex_graph_dict(node_path, packed_prim_name=packed_prim_name)
        import copy
        backup = copy.deepcopy(graph)
        nodes = graph.setdefault("nodes", {})
        wires = graph.setdefault("wires", [])
        applied: List[str] = []

        try:
            with self._modern_undo(undo_label):
                for op in operations:
                    kind = str(op.get("op") or "").lower()
                    if kind == "add_node":
                        nid = str(op["name"])
                        if nid in nodes:
                            raise ValueError(f"APEX node already exists: {nid}")
                        nodes[nid] = {
                            "callback": str(op["callback"]),
                            "inputs": dict(op.get("inputs") or {}),
                            "outputs": dict(op.get("outputs") or {}),
                            "defaults": dict(op.get("defaults") or {}),
                        }
                        applied.append(f"add_node:{nid}")
                    elif kind == "remove_node":
                        nid = str(op["name"])
                        if nid not in nodes:
                            raise ValueError(f"APEX node not found: {nid}")
                        del nodes[nid]
                        wires[:] = [w for w in wires if w["source_node"] != nid and w["target_node"] != nid]
                        applied.append(f"remove_node:{nid}")
                    elif kind == "connect_ports":
                        sn, sp = str(op["source_node"]), str(op["source_port"])
                        tn, tp = str(op["target_node"]), str(op["target_port"])
                        if sn not in nodes or tn not in nodes:
                            raise ValueError(f"APEX wire endpoints not found: {sn} -> {tn}")
                        st = (nodes[sn].get("outputs") or {}).get(sp)
                        dt = (nodes[tn].get("inputs") or {}).get(tp)
                        if st is None or dt is None:
                            raise ValueError(f"APEX port missing: {sn}.{sp} -> {tn}.{tp}")
                        if not _apex_types_compatible(st, dt):
                            raise TypeError(f"APEX port type mismatch: {sn}.{sp} ({st}) -> {tn}.{tp} ({dt})")
                        wires[:] = [w for w in wires if not (w["target_node"] == tn and w["target_port"] == tp)]
                        wires.append({"source_node": sn, "source_port": sp, "target_node": tn, "target_port": tp})
                        applied.append(f"connect:{sn}.{sp}->{tn}.{tp}")
                    elif kind == "disconnect_ports":
                        tn, tp = str(op["target_node"]), str(op["target_port"])
                        wires[:] = [w for w in wires if not (w["target_node"] == tn and w["target_port"] == tp)]
                        applied.append(f"disconnect:{tn}.{tp}")
                    elif kind == "set_port_defaults":
                        nid = str(op["name"])
                        if nid not in nodes:
                            raise ValueError(f"APEX node not found: {nid}")
                        nodes[nid].setdefault("defaults", {}).update(dict(op.get("values") or {}))
                        applied.append(f"defaults:{nid}")
                    elif kind == "promote_input":
                        graph.setdefault("promoted_inputs", {})[str(op["parm_name"])] = {
                            "node": str(op["node"]), "port": str(op["port"]),
                        }
                        applied.append(f"promote_input:{op['parm_name']}")
                    elif kind == "promote_output":
                        graph.setdefault("promoted_outputs", {})[str(op["parm_name"])] = {
                            "node": str(op["node"]), "port": str(op["port"]),
                        }
                        applied.append(f"promote_output:{op['parm_name']}")
                    else:
                        raise ValueError(f"Unsupported APEX patch op: {kind}")
            if verify_cook and callable(getattr(node, "cook", None)):
                node.cook(force=True)
        except Exception as exc:
            graph.clear()
            graph.update(backup)
            return failure(
                "apex_patch_rolled_back",
                str(exc),
                origin="houdini.modern.patch_apex_graph",
                details={"rolled_back": True, "node_path": node_path},
            )

        return {
            "state": "applied",
            "node_path": node_path,
            "applied_ops": applied,
            "node_count": len(nodes),
            "wire_count": len(wires),
            "undo_group": undo_label,
        }

    def evaluate_apex_rig_poses(
        self,
        node_path: str,
        test_poses: Sequence[Dict[str, Any]],
        *,
        rest_volume_tol: float = 0.35,
        max_edge_stretch_ratio: float = 3.0,
    ) -> Dict[str, Any]:
        h = self._modern_hou()
        if h is None:
            raise RuntimeError("Houdini module 'hou' is unavailable")
        node = h.node(node_path)
        if node is None:
            raise ValueError(f"APEX rig node not found: {node_path}")
        eval_fn = getattr(node, "evaluate_pose", None)
        if not callable(eval_fn):
            return {"node_path": node_path, "verdict": "inconclusive", "passed": None, "reason": "evaluate_pose_api_unavailable"}

        rest_pts, rest_tris = eval_fn({})
        def _bbox_vol(pts):
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            zs = [p[2] for p in pts]
            return max(1e-6, (max(xs) - min(xs)) * (max(ys) - min(ys)) * (max(zs) - min(zs)))

        def _edge_len(pts, i, j):
            a, b = pts[i], pts[j]
            return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

        rest_vol = _bbox_vol(rest_pts)
        rest_edges = {}
        for tri in rest_tris:
            for u, v in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                edge_key = (min(u, v), max(u, v))
                if edge_key not in rest_edges:
                    rest_edges[edge_key] = max(1e-6, _edge_len(rest_pts, u, v))

        reports = []
        any_fail = False
        try:
            for pose in test_poses:
                pname = str(pose.get("pose_name") or "pose")
                pts, tris = eval_fn(dict(pose.get("controls") or {}))
                bad_vals = sum(1 for p in pts for c in p if not math.isfinite(float(c)))
                issues = []
                if bad_vals > 0:
                    issues.append(f"non_finite_points:{bad_vals}")
                    max_stretch = None
                    vol_ratio = None
                else:
                    vol_ratio = _bbox_vol(pts) / rest_vol
                    if vol_ratio < (1.0 - float(rest_volume_tol)) or vol_ratio > (1.0 + float(rest_volume_tol) * 3.0):
                        issues.append(f"bbox_volume_ratio_anomaly:{vol_ratio:.3f}")
                    max_stretch = 0.0
                    for (u, v), rlen in rest_edges.items():
                        ratio = _edge_len(pts, u, v) / rlen
                        if ratio > max_stretch:
                            max_stretch = ratio
                    if max_stretch > float(max_edge_stretch_ratio):
                        issues.append(f"edge_stretch_exceeded:{max_stretch:.3f}")
                ok = len(issues) == 0
                if not ok:
                    any_fail = True
                reports.append({
                    "pose_name": pname,
                    "passed": ok,
                    "bbox_volume_ratio": round(vol_ratio, 4) if vol_ratio is not None else None,
                    "max_edge_stretch": round(max_stretch, 4) if max_stretch is not None else None,
                    "issues": issues,
                })
        finally:
            try:
                eval_fn({})  # Restore rest controls.
            except Exception:
                pass

        return {
            "node_path": node_path,
            "pose_count": len(reports),
            "passed": not any_fail,
            "verdict": "pass" if not any_fail else "fail",
            "poses": reports,
        }

    # ------------------------------------------------------------------
    # PDG / TOPs Orchestration
    # ------------------------------------------------------------------

    def inspect_top_network(
        self,
        top_net_path: str,
        include_work_items: bool = True,
        max_items_per_node: int = 50,
    ) -> Dict[str, Any]:
        h = self._modern_hou()
        if h is None:
            raise RuntimeError("Houdini module 'hou' is unavailable")
        net = h.node(top_net_path)
        if net is None:
            raise ValueError(f"TOP network not found: {top_net_path}")
        nodes_out = []
        total_failed = 0
        for child in sorted(list(net.children() or []), key=lambda n: str(n.name())):
            items_raw = []
            if callable(getattr(child, "getPDGNode", None)) and child.getPDGNode() is not None:
                pdg_node = child.getPDGNode()
                items_raw = list(getattr(pdg_node, "workItems", []) or [])
            elif hasattr(child, "workItems"):
                items_raw = list(child.workItems() if callable(child.workItems) else child.workItems)
            counts = {"uncooked": 0, "waiting": 0, "cooking": 0, "cooked": 0, "failed": 0, "cancelled": 0}
            failed_logs = []
            outputs = []
            for wi in items_raw[:int(max_items_per_node)]:
                st = str(wi.state.name if hasattr(getattr(wi, "state", None), "name") else getattr(wi, "state", "uncooked")).lower()
                if "cooksuccess" in st or st == "cooked":
                    key = "cooked"
                elif "fail" in st:
                    key = "failed"
                elif "cancel" in st:
                    key = "cancelled"
                elif "cook" in st:
                    key = "cooking"
                elif "wait" in st:
                    key = "waiting"
                else:
                    key = "uncooked"
                counts[key] += 1
                if key == "failed":
                    total_failed += 1
                    failed_logs.append({
                        "name": str(getattr(wi, "name", "")),
                        "log_tail": str(getattr(wi, "logMessages", "") or "")[-400:],
                    })
                for out_res in list(getattr(wi, "resultData", []) or []):
                    if isinstance(out_res, (list, tuple)) and out_res:
                        outputs.append(str(out_res[0]))
                    else:
                        outputs.append(str(out_res))
            nodes_out.append({
                "name": str(child.name()),
                "path": str(child.path()),
                "type": str(child.type().name()) if callable(getattr(child, "type", None)) else "",
                "work_item_count": len(items_raw),
                "state_counts": counts,
                "outputs": outputs if include_work_items else [],
                "failed_items": failed_logs,
            })
        return {
            "top_net_path": top_net_path,
            "node_count": len(nodes_out),
            "total_failed_items": total_failed,
            "nodes": nodes_out,
        }

    def execute_top_network(
        self,
        top_node_path: str,
        *,
        generate_only: bool = False,
        dirty_first: bool = False,
        wait: bool = True,
        timeout_s: float = 300.0,
    ) -> Dict[str, Any]:
        h = self._modern_hou()
        if h is None:
            raise RuntimeError("Houdini module 'hou' is unavailable")
        node = h.node(top_node_path)
        if node is None:
            raise ValueError(f"TOP node not found: {top_node_path}")
        t0 = time.perf_counter()
        if dirty_first and callable(getattr(node, "dirtyAllTasks", None)):
            node.dirtyAllTasks(False)
        if generate_only:
            if callable(getattr(node, "generateStaticItems", None)):
                node.generateStaticItems(block=wait)
        else:
            if callable(getattr(node, "executeGraph", None)):
                node.executeGraph(block=wait, generate_only=False)
            elif callable(getattr(node, "cookWorkItems", None)):
                node.cookWorkItems(block=wait)

        parent_path = str(node.parent().path()) if (callable(getattr(node, "parent", None)) and node.parent() is not None) else top_node_path
        summary = self.inspect_top_network(parent_path, include_work_items=True)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "top_node_path": top_node_path,
            "generate_only": bool(generate_only),
            "dirty_first": bool(dirty_first),
            "elapsed_ms": elapsed_ms,
            "passed": summary["total_failed_items"] == 0,
            "summary": summary,
        }


__all__ = [
    "ModernHoudiniMixin",
    "_render_usda_overlay",
    "validate_usda_syntax",
    "extract_usd_material_network",
    "_default_pbr_summary",
]
