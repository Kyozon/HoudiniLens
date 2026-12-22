"""Modern Houdini 21/22 pipeline pillars for HoudiniLens v3.0:
- Solaris OpenUSD composition debugging & reversible ``.usda`` overlay authoring.
- Copernicus 2D/3D GPU COP network inspection & PBR layer validation.
- APEX packed character/rig graph inspection, type-safe patching, & pose evaluation.
- PDG / TOPs network inspection & cooperative execution telemetry.
"""

from __future__ import annotations

import contextlib
import math
import os
import struct
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import hou  # type: ignore
except ImportError:  # pragma: no cover
    hou = None  # type: ignore

try:
    from .houdinilens_contracts import failure
    from .houdinilens_vision import write_png_rgba
except ImportError:
    from houdinilens_contracts import failure
    from houdinilens_vision import write_png_rgba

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


def _render_usda_overlay(edits: Sequence[Dict[str, Any]], layer_comment: str = "HoudiniLens v3.0 Overlay") -> str:
    lines = [
        "#usda 1.0",
        "(",
        f'    doc = "{layer_comment}"',
        ")",
        "",
    ]
    for edit in edits:
        prim_path = str(edit.get("prim_path") or "")
        if not prim_path.startswith("/"):
            continue
        op = str(edit.get("op") or edit.get("type") or "").lower()
        lines.append(f'over "{prim_path}"')
        lines.append("{")
        if op == "bind_material":
            mat_path = str(edit["material_path"])
            lines.append(f'    rel material:binding = <{mat_path}>')
        elif op == "set_visibility":
            lines.append(f'    token visibility = "{edit["visibility"]}"')
        elif op == "set_purpose":
            lines.append(f'    token purpose = "{edit["purpose"]}"')
        elif op == "set_variant":
            vset = str(edit["variant_set"])
            vsel = str(edit["variant"])
            lines.append(f'    variants = {{ string {vset} = "{vsel}" }}')
        elif op in {"set_attribute", "set_material_param"}:
            attr = str(edit.get("attribute") or edit.get("param") or "value")
            val = edit.get("value")
            if isinstance(val, bool):
                lines.append(f"    bool {attr} = {'true' if val else 'false'}")
            elif isinstance(val, int):
                lines.append(f"    int {attr} = {val}")
            elif isinstance(val, float):
                lines.append(f"    float {attr} = {val}")
            elif isinstance(val, (list, tuple)) and len(val) == 3:
                lines.append(f"    float3 {attr} = ({val[0]}, {val[1]}, {val[2]})")
            else:
                lines.append(f'    string {attr} = "{val}"')
        elif op == "set_world_transform":
            m = edit["world_transform"]
            rows = ", ".join("(" + ", ".join(str(float(x)) for x in row) + ")" for row in m)
            lines.append(f"    matrix4d xformOp:transform = ( {rows} )")
            lines.append('    uniform token[] xformOpOrder = ["xformOp:transform"]')
        lines.append("}")
        lines.append("")
    return "\n".join(lines)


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
        """Write an isolated reversible ``.usda`` overlay sublayer and enforce protected-prim locks."""
        if hasattr(self, "_check_usd_edits_protection"):
            try:
                self._check_usd_edits_protection(edits, authorization=authorization)
            except PermissionError as exc:
                return failure(
                    "unauthorized_protected_edit",
                    str(exc),
                    origin="houdini.modern.author_usd_overlay_layer",
                )

        usda_text = _render_usda_overlay(edits)
        os.makedirs(os.path.dirname(os.path.abspath(layer_save_path)), exist_ok=True)
        with open(layer_save_path, "w", encoding="utf-8") as fh:
            fh.write(usda_text)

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
        }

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


__all__ = ["ModernHoudiniMixin"]
