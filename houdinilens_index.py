"""Token-efficient multi-tier inspection, deep dependency indexing, and scene auditing.

Mirrors the best patterns from Blender 5.3 Lab MCP (missing-file & library audits),
Community mcp-for-blender (token-light plain-text summaries), and nscr-houdini-mcp
(summary/standard/full detail tiers with zero unintended cooking).
"""

from __future__ import annotations

import difflib
import os
import re
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    import hou as _hou  # type: ignore
except ImportError:  # pragma: no cover
    _hou = None

try:
    from .houdinilens_contracts import paginate
except ImportError:
    from houdinilens_contracts import paginate

_CH_REF_RE = re.compile(
    r'\b(?:ch|chf|chi|chs|chv|chp|chsraw|opinputpath|opfullpath|optransform|point|prim|vertex|detail|npoints|nprims)\s*\(\s*["\']([^"\']+)["\']'
)
_OBJ_PATH_PARM_NAMES = (
    "objpath1", "objpath2", "objpath3", "objpath4",
    "soppath", "dopnode", "shop_materialpath", "instancepath",
    "camera", "candidateprimitives", "source", "target",
)


def _safe(obj: Any, method: str, default: Any = None) -> Any:
    fn = getattr(obj, method, None)
    if not callable(fn):
        return default
    try:
        return fn()
    except Exception:
        return default


def _format_compact_text(network_result: Dict[str, Any]) -> str:
    """Render a tight plain-text summary that dramatically reduces LLM token usage."""
    header = (
        f"Network {network_result['path']} ({network_result['type']}) | "
        f"children={network_result['child_count']} "
        f"showing={len(network_result['nodes'])} "
        f"detail={network_result['detail']}"
    )
    lines = [header]
    for node in network_result["nodes"]:
        flags = []
        fmap = node.get("flags") or {}
        if fmap.get("display"):
            flags.append("D")
        if fmap.get("render"):
            flags.append("R")
        if fmap.get("bypass"):
            flags.append("B")
        if fmap.get("template"):
            flags.append("T")
        flag_str = "".join(flags) or "-"
        state = node.get("cook_state", "unknown")
        in_count = len(node.get("inputs") or ()) if "inputs" in node else node.get("input_count", 0)
        out_count = len(node.get("outputs") or ()) if "outputs" in node else node.get("output_count", 0)
        parts = [f"{node['name']} | {node['type']} | [{flag_str}] | in:{in_count} out:{out_count} | {state}"]
        non_def = node.get("non_default_parms")
        if non_def:
            sample = ", ".join(f"{k}={v}" for k, v in list(non_def.items())[:6])
            if len(non_def) > 6:
                sample += f", +{len(non_def) - 6} more"
            parts.append(sample)
        if node.get("errors"):
            parts.append(f"ERR:{node['errors'][0][:60]}")
        lines.append(" | ".join(parts))
    if network_result.get("network_boxes"):
        lines.append(f"Boxes: {len(network_result['network_boxes'])}")
    if network_result.get("sticky_notes"):
        lines.append(f"Notes: {len(network_result['sticky_notes'])}")
    return "\n".join(lines)


class SceneIndexMixin:
    """Mixin providing tiered read-only inspection, dependency tracing, and scene audits."""

    def _index_hou(self) -> Any:
        return getattr(self, "hou", None) or _hou

    def _node_detail_record(self, node: Any, detail: str = "standard", evaluate: bool = False) -> Dict[str, Any]:
        node_type = _safe(_safe(node, "type"), "name", "<unknown>")
        category = _safe(_safe(_safe(node, "type"), "category"), "name", "Unknown")
        flags = {
            "display": bool(_safe(node, "isDisplayFlagSet", False)),
            "render": bool(_safe(node, "isRenderFlagSet", False)),
            "bypass": bool(_safe(node, "isBypassed", False)),
            "template": bool(_safe(node, "isTemplateFlagSet", False)),
        }
        errors = list(_safe(node, "errors", ()) or ())
        warnings = list(_safe(node, "warnings", ()) or ())
        needs_cook = _safe(node, "needsToCook")
        cook_count = _safe(node, "cookCount")

        if errors:
            cook_state = "error"
        elif cook_count == 0:
            cook_state = "not_cooked"
        elif needs_cook:
            cook_state = "stale"
        else:
            cook_state = "ok"

        inputs = list(_safe(node, "inputs", ()) or ())
        out_conns = list(_safe(node, "outputConnections", ()) or ())

        if detail == "summary":
            return {
                "name": node.name(),
                "path": node.path(),
                "type": node_type,
                "category": category,
                "flags": flags,
                "input_count": sum(1 for item in inputs if item is not None),
                "output_count": len(out_conns),
                "cook_state": cook_state,
                "error_count": len(errors),
                "warning_count": len(warnings),
            }

        input_labels = _safe(node, "inputLabels", ()) or ()
        wired_inputs = []
        for idx, src in enumerate(inputs):
            if src is None:
                continue
            label = input_labels[idx] if idx < len(input_labels) else f"input_{idx}"
            wired_inputs.append({"index": idx, "label": label, "path": src.path(), "name": src.name()})

        wired_outputs = []
        for conn in out_conns:
            out_node = _safe(conn, "outputNode")
            if out_node is not None:
                wired_outputs.append({
                    "output_index": _safe(conn, "outputIndex", 0),
                    "input_index": _safe(conn, "inputIndex", 0),
                    "path": out_node.path(),
                    "name": out_node.name(),
                })

        non_default_parms: Dict[str, Any] = {}
        all_parms: Dict[str, Any] = {}
        expressions: Dict[str, str] = {}

        for parm in (_safe(node, "parms", ()) or ()):
            pname = parm.name()
            expr = None
            try:
                expr = parm.expression()
            except Exception:
                expr = None
            if expr is not None:
                expressions[pname] = expr

            is_default = _safe(parm, "isAtDefault")
            if detail == "standard" and is_default is True and expr is None:
                continue

            if evaluate:
                val = _safe(parm, "eval")
            else:
                val = _safe(parm, "rawValue")
                if val is None:
                    val = _safe(parm, "eval")
            if not isinstance(val, (str, int, float, bool, type(None), list, tuple, dict)):
                val = str(val)

            if is_default is False or expr is not None or is_default is None:
                non_default_parms[pname] = val
            if detail == "full":
                all_parms[pname] = {
                    "value": val,
                    "is_default": is_default,
                    "expression": expr,
                    "locked": _safe(parm, "isLocked", False),
                }

        record: Dict[str, Any] = {
            "name": node.name(),
            "path": node.path(),
            "type": node_type,
            "category": category,
            "flags": flags,
            "cook_state": cook_state,
            "errors": [str(e) for e in errors],
            "warnings": [str(w) for w in warnings],
            "comment": str(_safe(node, "comment", "") or ""),
            "inputs": wired_inputs,
            "outputs": wired_outputs,
            "non_default_parms": non_default_parms,
            "expressions": expressions,
        }
        if detail == "full":
            record["parameters"] = all_parms
            record["cook_count"] = cook_count
            record["needs_to_cook"] = needs_cook
            user_data = _safe(node, "userDataDict", {})
            record["user_data"] = dict(user_data) if isinstance(user_data, dict) else {}
        return record

    def inspect_network(
        self,
        path: Optional[str] = None,
        detail: str = "standard",
        output_format: str = "json",
        limit: int = 200,
        offset: int = 0,
        evaluate: bool = False,
    ) -> Dict[str, Any]:
        """Tiered, non-cooking network read with optional compact text rendering."""
        if detail not in ("summary", "standard", "full"):
            raise ValueError("detail must be 'summary', 'standard', or 'full'")
        if output_format not in ("json", "compact_text"):
            raise ValueError("output_format must be 'json' or 'compact_text'")

        h = self._index_hou()
        target_path = path
        if not target_path and hasattr(self, "_current_network_path"):
            target_path = self._current_network_path()
        target_path = target_path or "/obj"

        network = h.node(target_path)
        if network is None:
            raise ValueError(f"Network path not found: {target_path}")

        children = sorted(list(_safe(network, "children", ()) or ()), key=lambda n: n.path())
        page = paginate(children, offset=offset, limit=limit, maximum_limit=2000)
        nodes = [
            self._node_detail_record(child, detail=detail, evaluate=evaluate)
            for child in page.pop("items")
        ]

        boxes = []
        for box in (_safe(network, "networkBoxes", ()) or ())[:200]:
            boxes.append({
                "name": _safe(box, "name", ""),
                "comment": _safe(box, "comment", ""),
                "nodes": [n.name() for n in (_safe(box, "nodes", ()) or ())],
            })
        notes = []
        for note in (_safe(network, "stickyNotes", ()) or ())[:200]:
            notes.append({
                "name": _safe(note, "name", ""),
                "text": _safe(note, "text", ""),
            })

        result: Dict[str, Any] = {
            "path": network.path(),
            "type": _safe(_safe(network, "type"), "name", "<unknown>"),
            "detail": detail,
            "evaluated": bool(evaluate),
            "child_count": len(children),
            "page": page,
            "nodes": nodes,
            "network_boxes": boxes,
            "sticky_notes": notes,
        }
        if output_format == "compact_text":
            result["text"] = _format_compact_text(result)
        return result

    def inspect_nodes(
        self,
        paths: List[str],
        detail: str = "standard",
        evaluate: bool = False,
    ) -> Dict[str, Any]:
        """Batch-inspect up to 50 nodes in one round-trip with fuzzy suggestions on miss."""
        if not isinstance(paths, list) or not paths:
            raise ValueError("paths must be a non-empty list")
        if len(paths) > 50:
            raise ValueError("inspect_nodes supports at most 50 paths per call")
        if detail not in ("summary", "standard", "full"):
            raise ValueError("detail must be 'summary', 'standard', or 'full'")

        h = self._index_hou()
        results = []
        missing_count = 0
        for p in paths:
            node = h.node(p)
            if node is None:
                missing_count += 1
                parent_path = p.rsplit("/", 1)[0] or "/"
                parent = h.node(parent_path)
                sibling_paths = [c.path() for c in (_safe(parent, "children", ()) or ())] if parent else []
                results.append({
                    "path": p,
                    "found": False,
                    "suggestions": difflib.get_close_matches(p, sibling_paths, n=3),
                })
                continue
            rec = self._node_detail_record(node, detail=detail, evaluate=evaluate)
            rec["found"] = True
            results.append(rec)
        return {
            "count": len(results),
            "missing_count": missing_count,
            "detail": detail,
            "nodes": results,
        }

    def _resolve_ref_node(self, source_node: Any, raw_ref: str) -> Optional[Any]:
        h = self._index_hou()
        ref = raw_ref.strip()
        if not ref:
            return None
        if ref.startswith("/"):
            return h.node(ref)
        parent = _safe(source_node, "parent")
        if parent is not None and callable(getattr(parent, "node", None)):
            resolved = parent.node(ref)
            if resolved is not None:
                return resolved
        if callable(getattr(source_node, "node", None)):
            return source_node.node(ref)
        return None

    def trace_dependencies(
        self,
        path: str,
        direction: str = "both",
        max_depth: int = 6,
        include_references: bool = True,
    ) -> Dict[str, Any]:
        """Trace wire AND cross-network channel/object_merge/stage/material references."""
        if direction not in ("upstream", "downstream", "both"):
            raise ValueError("direction must be 'upstream', 'downstream', or 'both'")
        depth_limit = max(1, min(int(max_depth), 32))

        h = self._index_hou()
        root = h.node(path)
        if root is None:
            raise ValueError(f"Node not found: {path}")

        visited: Set[str] = {root.path()}
        node_map: Dict[str, Dict[str, Any]] = {}
        edges: List[Dict[str, Any]] = []
        edge_keys: Set[Tuple[str, str, str]] = set()
        hda_boundaries: List[str] = []

        queue: deque[Tuple[Any, int]] = deque([(root, 0)])

        def _add_edge(src_p: str, dst_p: str, kind: str, detail_str: str = "") -> None:
            key = (src_p, dst_p, kind)
            if key not in edge_keys:
                edge_keys.add(key)
                edge: Dict[str, Any] = {"from": src_p, "to": dst_p, "kind": kind}
                if detail_str:
                    edge["detail"] = detail_str
                edges.append(edge)

        while queue:
            current, depth = queue.popleft()
            c_path = current.path()
            ntype = _safe(current, "type")
            is_hda = _safe(ntype, "definition") is not None
            node_map[c_path] = {
                "path": c_path,
                "name": current.name(),
                "type": _safe(ntype, "name", "<unknown>"),
                "depth": depth,
                "is_hda": is_hda,
            }
            if is_hda and c_path not in hda_boundaries:
                hda_boundaries.append(c_path)
            if depth >= depth_limit:
                continue

            if direction in ("upstream", "both"):
                for src in (_safe(current, "inputs", ()) or ()):
                    if src is None:
                        continue
                    _add_edge(src.path(), c_path, "wire")
                    if src.path() not in visited:
                        visited.add(src.path())
                        queue.append((src, depth + 1))

                if include_references:
                    for parm in (_safe(current, "parms", ()) or ()):
                        pname = parm.name()
                        # Check expressions for ch*()/op*() references.
                        try:
                            expr = parm.expression()
                        except Exception:
                            expr = None
                        if expr:
                            for match in _CH_REF_RE.finditer(expr):
                                raw_target = match.group(1)
                                # Strip trailing parm name on channel refs like ../ctrl/scale.
                                cand_path = raw_target
                                resolved = self._resolve_ref_node(current, cand_path)
                                if resolved is None and "/" in raw_target:
                                    resolved = self._resolve_ref_node(current, raw_target.rsplit("/", 1)[0])
                                if resolved is not None and resolved.path() != c_path:
                                    _add_edge(resolved.path(), c_path, "channel_ref", pname)
                                    if resolved.path() not in visited:
                                        visited.add(resolved.path())
                                        queue.append((resolved, depth + 1))

                        # Check path-bearing parameters (object_merge, sopimport, material, etc.).
                        if pname.lower() in _OBJ_PATH_PARM_NAMES or pname.lower().startswith("objpath"):
                            raw_val = _safe(parm, "rawValue", "")
                            if isinstance(raw_val, str) and raw_val and not raw_val.startswith("op:") and "$" not in raw_val:
                                resolved = self._resolve_ref_node(current, raw_val)
                                if resolved is not None and resolved.path() != c_path:
                                    if "material" in pname.lower():
                                        kind = "material"
                                    elif "sop" in pname.lower() or "dop" in pname.lower():
                                        kind = "stage_import"
                                    else:
                                        kind = "object_merge"
                                    _add_edge(resolved.path(), c_path, kind, pname)
                                    if resolved.path() not in visited:
                                        visited.add(resolved.path())
                                        queue.append((resolved, depth + 1))

            if direction in ("downstream", "both"):
                for conn in (_safe(current, "outputConnections", ()) or ()):
                    out_node = _safe(conn, "outputNode")
                    if out_node is None:
                        continue
                    _add_edge(c_path, out_node.path(), "wire")
                    if out_node.path() not in visited:
                        visited.add(out_node.path())
                        queue.append((out_node, depth + 1))

        return {
            "root": root.path(),
            "direction": direction,
            "max_depth": depth_limit,
            "include_references": bool(include_references),
            "node_count": len(node_map),
            "edge_count": len(edges),
            "nodes": sorted(node_map.values(), key=lambda n: (n["depth"], n["path"])),
            "edges": edges,
            "hda_boundaries": sorted(hda_boundaries),
        }

    def audit_scene(
        self,
        scope_path: str = "/",
        check_files: bool = True,
        max_nodes: int = 25000,
    ) -> Dict[str, Any]:
        """Audit a Houdini scene/branch for missing files, errors, unlocked HDAs, and dead nodes."""
        h = self._index_hou()
        root = h.node(scope_path)
        if root is None:
            raise ValueError(f"Scope path not found: {scope_path}")

        limit = max(1, int(max_nodes))
        queue: deque[Any] = deque([root])
        scanned = 0
        truncated = False

        missing_files: List[Dict[str, str]] = []
        error_nodes: List[Dict[str, Any]] = []
        warning_nodes: List[Dict[str, Any]] = []
        unlocked_hdas: List[str] = []
        unconnected_nodes: List[str] = []
        context_counts: Dict[str, int] = {}

        while queue:
            node = queue.popleft()
            scanned += 1
            if scanned > limit:
                truncated = True
                break
            if node != root:
                ntype = _safe(node, "type")
                cat_name = _safe(_safe(ntype, "category"), "name", "Unknown")
                context_counts[cat_name] = context_counts.get(cat_name, 0) + 1

                errs = list(_safe(node, "errors", ()) or ())
                if errs:
                    error_nodes.append({"path": node.path(), "errors": [str(e) for e in errs[:5]]})
                warns = list(_safe(node, "warnings", ()) or ())
                if warns:
                    warning_nodes.append({"path": node.path(), "warnings": [str(w) for w in warns[:5]]})

                if _safe(ntype, "definition") is not None:
                    locked = _safe(node, "isLockedHDA")
                    if locked is False:
                        unlocked_hdas.append(node.path())

                if cat_name == "Sop":
                    inputs = [i for i in (_safe(node, "inputs", ()) or ()) if i is not None]
                    outputs = list(_safe(node, "outputConnections", ()) or ())
                    if not inputs and not outputs and not _safe(node, "isDisplayFlagSet", False):
                        unconnected_nodes.append(node.path())

                if check_files:
                    refs = ()
                    if callable(getattr(node, "fileReferences", None)):
                        try:
                            refs = node.fileReferences(recurse=False, include_all_refs=True)
                        except TypeError:
                            try:
                                refs = node.fileReferences(False)
                            except Exception:
                                refs = ()
                        except Exception:
                            refs = ()
                    for parm, raw_file in (refs or ()):
                        if not raw_file or not isinstance(raw_file, str):
                            continue
                        expanded = raw_file
                        if callable(getattr(h, "expandString", None)):
                            try:
                                expanded = h.expandString(raw_file)
                            except Exception:
                                expanded = raw_file
                        # Skip frame-sequence expressions we cannot resolve deterministically.
                        if any(tok in expanded for tok in ("$F", "<UDIM>", "%0")):
                            continue
                        if not os.path.exists(expanded):
                            missing_files.append({
                                "node": node.path(),
                                "parameter": _safe(parm, "name", "") or str(parm),
                                "raw_path": raw_file,
                                "expanded_path": expanded,
                            })

            for child in (_safe(node, "children", ()) or ()):
                queue.append(child)

        return {
            "scope_path": scope_path,
            "nodes_scanned": min(scanned, limit),
            "truncated": truncated,
            "context_counts": context_counts,
            "missing_files": missing_files[:200],
            "missing_file_count": len(missing_files),
            "error_nodes": error_nodes[:100],
            "error_node_count": len(error_nodes),
            "warning_nodes": warning_nodes[:100],
            "warning_node_count": len(warning_nodes),
            "unlocked_hdas": unlocked_hdas[:100],
            "unlocked_hda_count": len(unlocked_hdas),
            "unconnected_nodes": unconnected_nodes[:100],
            "unconnected_node_count": len(unconnected_nodes),
        }


__all__ = [
    "SceneIndexMixin",
    "_format_compact_text",
]
