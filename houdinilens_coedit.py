"""Bidirectional human-agent co-editing, live event tracking, and subgraph
fork/diff/merge workflows for HoudiniLens v3.0.

Supports:
- ``compute_graph_diff`` between rich scope snapshots (works even without HOM
  event callbacks so human UI edits are detected reliably on poll).
- ``subscribe_live_events`` / ``poll_live_events`` with bounded event history.
- ``export_subgraph_delta`` saving portable JSON deltas (plus ``.cpio`` via
  ``saveItemsToFile`` and boundary geometry summaries when available).
- ``fork_and_benchmark_subgraph`` evaluating competing graph branches inside
  isolated worker processes or temporary sibling subnets without mutating the
  live scope revision.
- ``merge_subgraph_delta`` committing a chosen delta atomically through
  ``apply_graph_patch`` inside a single ``hou.undos.group`` block.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
import uuid
from collections import deque
from typing import Any, Dict, List, Optional

try:
    import hou  # type: ignore
except ImportError:  # pragma: no cover
    hou = None  # type: ignore


def compute_graph_diff(
    before_snapshot: Dict[str, Any],
    after_snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute a structured diff between two ``_capture_rich_scope_snapshot`` dicts."""
    before_nodes = dict((before_snapshot or {}).get("nodes") or {})
    after_nodes = dict((after_snapshot or {}).get("nodes") or {})

    before_keys = set(before_nodes)
    after_keys = set(after_nodes)
    added_nodes = sorted(after_keys - before_keys)
    deleted_nodes = sorted(before_keys - after_keys)
    modified_parameters: List[Dict[str, Any]] = []
    rewired_connections: List[Dict[str, Any]] = []
    modified_flags: List[Dict[str, Any]] = []

    for path in sorted(before_keys & after_keys):
        b = before_nodes[path]
        a = after_nodes[path]

        b_parms = dict(b.get("parms") or {})
        a_parms = dict(a.get("parms") or {})
        for pname in sorted(set(b_parms) | set(a_parms)):
            if b_parms.get(pname) != a_parms.get(pname):
                modified_parameters.append({
                    "node_path": path,
                    "parameter": pname,
                    "before": b_parms.get(pname),
                    "after": a_parms.get(pname),
                })

        b_inputs = list(b.get("inputs") or [])
        a_inputs = list(a.get("inputs") or [])
        if b_inputs != a_inputs:
            rewired_connections.append({
                "node_path": path,
                "before": b_inputs,
                "after": a_inputs,
            })

        b_flags = dict(b.get("flags") or {})
        a_flags = dict(a.get("flags") or {})
        if b_flags != a_flags:
            modified_flags.append({
                "node_path": path,
                "before": b_flags,
                "after": a_flags,
            })

    has_changes = bool(
        added_nodes
        or deleted_nodes
        or modified_parameters
        or rewired_connections
        or modified_flags
    )
    return {
        "has_changes": has_changes,
        "added_nodes": added_nodes,
        "deleted_nodes": deleted_nodes,
        "modified_parameters": modified_parameters,
        "rewired_connections": rewired_connections,
        "modified_flags": modified_flags,
    }


def _safe_json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_safe_json_scalar(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _safe_json_scalar(v) for k, v in value.items()}
    return str(value)


def _node_type_name(node: Any) -> str:
    try:
        t = node.type()
        return str(t.name()) if t is not None and hasattr(t, "name") else ""
    except Exception:
        return ""


def _read_node_flags(node: Any) -> Dict[str, bool]:
    flags: Dict[str, bool] = {}
    for key, method in (
        ("display", "isDisplayFlagSet"),
        ("render", "isRenderFlagSet"),
        ("bypass", "isBypassed"),
        ("template", "isTemplateFlagSet"),
    ):
        fn = getattr(node, method, None)
        if callable(fn):
            try:
                flags[key] = bool(fn())
            except Exception:
                pass
    return flags


def _read_node_inputs(node: Any) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    conns_fn = getattr(node, "inputConnections", None)
    if callable(conns_fn):
        try:
            for conn in conns_fn() or []:
                in_node = conn.inputNode() if callable(getattr(conn, "inputNode", None)) else None
                if in_node is None:
                    continue
                in_idx = conn.inputIndex() if callable(getattr(conn, "inputIndex", None)) else 0
                out_idx = conn.outputIndex() if callable(getattr(conn, "outputIndex", None)) else 0
                result.append({
                    "input_index": int(in_idx),
                    "source_path": str(in_node.path()),
                    "output_index": int(out_idx),
                })
            return sorted(result, key=lambda item: (item["input_index"], item["source_path"]))
        except Exception:
            pass
    inputs_fn = getattr(node, "inputs", None)
    if callable(inputs_fn):
        try:
            for idx, in_node in enumerate(inputs_fn() or []):
                if in_node is not None:
                    result.append({
                        "input_index": idx,
                        "source_path": str(in_node.path()),
                        "output_index": 0,
                    })
        except Exception:
            pass
    return result


def _read_node_parms(node: Any, *, include_expressions: bool = True) -> Tuple[Dict[str, Any], Dict[str, Dict[str, str]]]:
    values: Dict[str, Any] = {}
    expressions: Dict[str, Dict[str, str]] = {}
    parms_fn = getattr(node, "parms", None)
    if not callable(parms_fn):
        return values, expressions
    try:
        parms = list(parms_fn() or [])
    except Exception:
        return values, expressions
    for parm in parms:
        try:
            pname = str(parm.name())
            # Skip folder/button templates that are not evaluable values.
            tmpl = parm.parmTemplate() if callable(getattr(parm, "parmTemplate", None)) else None
            if tmpl is not None and callable(getattr(tmpl, "type", None)):
                ptype = str(getattr(tmpl.type(), "name", lambda: "")())
                if ptype in {"Folder", "FolderSet", "Button", "Label", "Separator"}:
                    continue
            has_expr = False
            if include_expressions:
                try:
                    raw_expr = parm.expression() if callable(getattr(parm, "expression", None)) else None
                    if raw_expr:
                        lang_obj = parm.expressionLanguage() if callable(getattr(parm, "expressionLanguage", None)) else None
                        lang_name = "python" if "python" in str(lang_obj).lower() else "hscript"
                        expressions[pname] = {"expression": str(raw_expr), "language": lang_name}
                        has_expr = True
                except Exception:
                    pass
            if not has_expr and callable(getattr(parm, "eval", None)):
                val = parm.eval()
                values[pname] = _safe_json_scalar(val)
        except Exception:
            continue
    return values, expressions


def _node_pos(node: Any) -> Optional[List[float]]:
    pos_fn = getattr(node, "position", None)
    if callable(pos_fn):
        try:
            p = pos_fn()
            return [round(float(p[0]), 4), round(float(p[1]), 4)]
        except Exception:
            return None
    return None


def _node_color(node: Any) -> Optional[List[float]]:
    col_fn = getattr(node, "color", None)
    if callable(col_fn):
        try:
            c = col_fn()
            rgb = c.rgb() if callable(getattr(c, "rgb", None)) else c
            return [round(float(rgb[0]), 4), round(float(rgb[1]), 4), round(float(rgb[2]), 4)]
        except Exception:
            return None
    return None


class CoEditMixin:
    """Mixin adding live human-agent event tracking and subgraph fork/merge."""

    _MAX_LIVE_EVENTS = 500

    def _coedit_hou(self):
        return getattr(self, "_hou_override", None) or hou

    def _ensure_coedit_state(self) -> None:
        if not hasattr(self, "_live_event_lock"):
            self._live_event_lock = threading.RLock()
        if not hasattr(self, "_live_events"):
            self._live_events = deque(maxlen=self._MAX_LIVE_EVENTS)
        if not hasattr(self, "_live_event_cursor"):
            self._live_event_cursor = 0
        if not hasattr(self, "_coedit_subscriptions"):
            self._coedit_subscriptions = {}
        if not hasattr(self, "_coedit_baselines"):
            self._coedit_baselines = {}
        if not hasattr(self, "_coedit_last_selection"):
            self._coedit_last_selection = None

    def _capture_rich_scope_snapshot(self, scope_path: str) -> Dict[str, Any]:
        h = self._coedit_hou()
        if h is None:
            raise RuntimeError("Houdini module 'hou' is unavailable")
        scope = h.node(scope_path)
        if scope is None:
            raise ValueError(f"Scope node not found: {scope_path}")
        nodes_map: Dict[str, Dict[str, Any]] = {}
        for child in sorted(list(scope.children() or []), key=lambda n: str(n.path())):
            parms, exprs = _read_node_parms(child, include_expressions=True)
            comment = ""
            if callable(getattr(child, "comment", None)):
                try:
                    comment = str(child.comment() or "")
                except Exception:
                    comment = ""
            nodes_map[str(child.path())] = {
                "name": str(child.name()),
                "path": str(child.path()),
                "type": _node_type_name(child),
                "parms": parms,
                "expressions": exprs,
                "inputs": _read_node_inputs(child),
                "flags": _read_node_flags(child),
                "position": _node_pos(child),
                "color": _node_color(child),
                "comment": comment,
            }
        return {
            "scope_path": str(scope.path()),
            "captured_at": time.time(),
            "nodes": nodes_map,
        }

    def _read_current_selection(self) -> List[str]:
        h = self._coedit_hou()
        sel_fn = getattr(h, "selectedNodes", None)
        if not callable(sel_fn):
            return []
        try:
            return sorted(str(n.path()) for n in (sel_fn() or []))
        except Exception:
            return []

    def record_live_event(self, event_type: str, details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._ensure_coedit_state()
        with self._live_event_lock:
            self._live_event_cursor += 1
            entry = {
                "cursor": self._live_event_cursor,
                "timestamp": time.time(),
                "event_type": str(event_type),
                "details": _safe_json_scalar(details or {}),
            }
            self._live_events.append(entry)
            return dict(entry)

    def get_recent_live_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        self._ensure_coedit_state()
        lim = max(1, min(int(limit), self._MAX_LIVE_EVENTS))
        with self._live_event_lock:
            items = list(self._live_events)
        return items[-lim:]

    def subscribe_live_events(
        self,
        scope_path: str = "/obj",
        track_selection: bool = True,
        track_hip: bool = True,
        track_node_changes: bool = True,
    ) -> Dict[str, Any]:
        self._ensure_coedit_state()
        h = self._coedit_hou()
        snapshot = self._capture_rich_scope_snapshot(scope_path)
        current_sel = self._read_current_selection()
        attached_callbacks: List[str] = []

        if track_node_changes:
            scope = h.node(scope_path)
            add_cb = getattr(scope, "addEventCallback", None)
            evt_enum = getattr(h, "nodeEventType", None)
            if callable(add_cb) and evt_enum is not None:
                event_types = []
                for attr in ("ChildCreated", "ChildDeleted", "ChildReordered", "ParmTupleChanged", "FlagChanged"):
                    val = getattr(evt_enum, attr, None)
                    if val is not None:
                        event_types.append(val)
                if event_types:
                    def _on_node_event(event_type=None, **kwargs):
                        self.record_live_event(
                            "node_event",
                            {"scope_path": scope_path, "event": str(event_type), "node": str(kwargs.get("node") or kwargs.get("child_node") or "")},
                        )
                    try:
                        add_cb(tuple(event_types), _on_node_event)
                        attached_callbacks.append(f"node:{scope_path}")
                    except Exception:
                        pass

        if track_hip:
            hip_file = getattr(h, "hipFile", None)
            hip_cb_fn = getattr(hip_file, "addEventCallback", None) if hip_file is not None else None
            if callable(hip_cb_fn):
                def _on_hip_event(event_type=None, **_kwargs):
                    self.record_live_event("hip_event", {"event": str(event_type)})
                try:
                    hip_cb_fn(_on_hip_event)
                    attached_callbacks.append("hipFile")
                except Exception:
                    pass

        with self._live_event_lock:
            self._coedit_baselines[scope_path] = snapshot
            self._coedit_subscriptions[scope_path] = {
                "track_selection": bool(track_selection),
                "track_hip": bool(track_hip),
                "track_node_changes": bool(track_node_changes),
                "callbacks": attached_callbacks,
            }
            self._coedit_last_selection = current_sel
            cursor = self._live_event_cursor

        return {
            "subscribed": True,
            "scope_path": scope_path,
            "cursor": cursor,
            "callbacks_attached": attached_callbacks,
            "tracked_node_count": len(snapshot["nodes"]),
            "current_selection": current_sel,
        }

    def poll_live_events(
        self,
        since_cursor: int = 0,
        include_graph_diff: bool = True,
        scope_path: Optional[str] = None,
        advance_baseline: bool = True,
    ) -> Dict[str, Any]:
        self._ensure_coedit_state()
        current_sel = self._read_current_selection()
        graph_diffs: Dict[str, Dict[str, Any]] = {}

        with self._live_event_lock:
            if self._coedit_last_selection is not None and current_sel != self._coedit_last_selection:
                self.record_live_event(
                    "selection_changed",
                    {"before": self._coedit_last_selection, "after": current_sel},
                )
            self._coedit_last_selection = current_sel

            target_scopes = [scope_path] if scope_path else list(self._coedit_baselines.keys())
            for sp in target_scopes:
                baseline = self._coedit_baselines.get(sp)
                if not include_graph_diff or baseline is None:
                    continue
                try:
                    latest = self._capture_rich_scope_snapshot(sp)
                except Exception:
                    continue
                diff = compute_graph_diff(baseline, latest)
                if diff["has_changes"]:
                    graph_diffs[sp] = diff
                    self.record_live_event("graph_edited", {"scope_path": sp, "diff": diff})
                    if advance_baseline:
                        self._coedit_baselines[sp] = latest

            events = [e for e in self._live_events if int(e["cursor"]) > int(since_cursor)]
            next_cursor = self._live_event_cursor

        return {
            "events": events,
            "event_count": len(events),
            "next_cursor": next_cursor,
            "current_selection": current_sel,
            "graph_diffs": graph_diffs,
            "graph_diff": graph_diffs.get(scope_path) if scope_path else (next(iter(graph_diffs.values())) if graph_diffs else None),
        }

    def export_subgraph_delta(
        self,
        scope_path: str,
        node_paths: Optional[List[str]] = None,
        output_dir: Optional[str] = None,
        capture_boundary_geo: bool = True,
    ) -> Dict[str, Any]:
        """Snapshot a subgraph as a portable JSON delta (plus optional ``.cpio`` and boundary geo)."""
        h = self._coedit_hou()
        if h is None:
            raise RuntimeError("Houdini module 'hou' is unavailable")
        scope = h.node(scope_path)
        if scope is None:
            raise ValueError(f"Scope node not found: {scope_path}")

        if node_paths:
            selected_nodes = []
            for p in node_paths:
                n = h.node(p)
                if n is None:
                    raise ValueError(f"Node not found: {p}")
                selected_nodes.append(n)
        else:
            selected_nodes = sorted(list(scope.children() or []), key=lambda n: str(n.name()))

        selected_paths = {str(n.path()) for n in selected_nodes}
        out_dir = output_dir or tempfile.mkdtemp(prefix="houdinilens_delta_")
        os.makedirs(out_dir, exist_ok=True)

        cpio_path: Optional[str] = None
        save_items = getattr(scope, "saveItemsToFile", None)
        if callable(save_items) and selected_nodes:
            candidate_cpio = os.path.join(out_dir, "subgraph.cpio")
            try:
                save_items(selected_nodes, candidate_cpio)
                if os.path.isfile(candidate_cpio):
                    cpio_path = candidate_cpio
            except Exception:
                cpio_path = None

        delta_nodes: List[Dict[str, Any]] = []
        boundary_inputs: List[Dict[str, Any]] = []
        boundary_geo_files: Dict[str, Dict[str, Any]] = {}

        for node in selected_nodes:
            parms, exprs = _read_node_parms(node, include_expressions=True)
            inputs = _read_node_inputs(node)
            internal_wires = []
            external_wires = []
            for conn in inputs:
                if conn["source_path"] in selected_paths:
                    internal_wires.append({
                        "input_index": conn["input_index"],
                        "source_name": conn["source_path"].rsplit("/", 1)[-1],
                        "output_index": conn["output_index"],
                    })
                else:
                    external_wires.append(conn)
                    boundary_inputs.append({
                        "target_name": str(node.name()),
                        "input_index": conn["input_index"],
                        "source_path": conn["source_path"],
                        "output_index": conn["output_index"],
                    })
                    if capture_boundary_geo and conn["source_path"] not in boundary_geo_files:
                        src_node = h.node(conn["source_path"])
                        geo = src_node.geometry() if (src_node is not None and callable(getattr(src_node, "geometry", None))) else None
                        if geo is not None:
                            bgeo_path = os.path.join(out_dir, f"boundary_{len(boundary_geo_files)}.bgeo.sc")
                            save_geo = getattr(geo, "saveToFile", None)
                            saved = False
                            if callable(save_geo):
                                try:
                                    save_geo(bgeo_path)
                                    saved = os.path.isfile(bgeo_path)
                                except Exception:
                                    saved = False
                            boundary_geo_files[conn["source_path"]] = {
                                "bgeo_path": bgeo_path if saved else None,
                                "point_count": int(geo.intrinsicValue("pointcount")) if callable(getattr(geo, "intrinsicValue", None)) else None,
                                "prim_count": int(geo.intrinsicValue("primitivecount")) if callable(getattr(geo, "intrinsicValue", None)) else None,
                            }

            delta_nodes.append({
                "name": str(node.name()),
                "type": _node_type_name(node),
                "parms": parms,
                "expressions": exprs,
                "internal_inputs": internal_wires,
                "external_inputs": external_wires,
                "flags": _read_node_flags(node),
                "position": _node_pos(node),
                "color": _node_color(node),
                "comment": str(node.comment() or "") if callable(getattr(node, "comment", None)) else "",
            })

        canonical = json.dumps(
            {"scope_path": str(scope.path()), "nodes": delta_nodes, "boundary_inputs": boundary_inputs},
            sort_keys=True,
            separators=(",", ":"),
        )
        delta_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        delta = {
            "schema_version": "1.0",
            "scope_path": str(scope.path()),
            "node_count": len(delta_nodes),
            "nodes": delta_nodes,
            "boundary_inputs": boundary_inputs,
            "boundary_geo": boundary_geo_files,
            "cpio_path": cpio_path,
            "output_dir": out_dir,
            "delta_sha256": delta_sha256,
        }
        delta_json_path = os.path.join(out_dir, "subgraph_delta.json")
        with open(delta_json_path, "w", encoding="utf-8") as fh:
            json.dump(delta, fh, indent=2, sort_keys=True)
        delta["delta_json_path"] = delta_json_path
        return delta

    def _delta_to_patch_operations(
        self,
        delta: Dict[str, Any],
        *,
        name_prefix: str = "",
        position_offset: Tuple[float, float] = (0.0, 0.0),
    ) -> List[Dict[str, Any]]:
        nodes = list(delta.get("nodes") or [])
        alias_map = {str(n["name"]): f"n_{idx}" for idx, n in enumerate(nodes)}
        ops: List[Dict[str, Any]] = []

        for idx, n in enumerate(nodes):
            raw_name = str(n["name"])
            target_name = f"{name_prefix}{raw_name}" if name_prefix else raw_name
            create_op: Dict[str, Any] = {
                "op": "create",
                "node_type": str(n["type"]),
                "name": target_name,
                "alias": alias_map[raw_name],
            }
            if n.get("position") is not None:
                create_op["position"] = [
                    float(n["position"][0]) + float(position_offset[0]),
                    float(n["position"][1]) + float(position_offset[1]),
                ]
            if n.get("color") is not None:
                create_op["color"] = list(n["color"])
            ops.append(create_op)

            parms = dict(n.get("parms") or {})
            if parms:
                ops.append({
                    "op": "set_parameters",
                    "target": f"@{alias_map[raw_name]}",
                    "values": parms,
                })
            for pname, expr_spec in dict(n.get("expressions") or {}).items():
                ops.append({
                    "op": "set_expression",
                    "target": f"@{alias_map[raw_name]}",
                    "parameter": pname,
                    "expression": str(expr_spec.get("expression", "")),
                    "language": str(expr_spec.get("language", "hscript")),
                })
            if n.get("comment"):
                ops.append({
                    "op": "set_comment",
                    "target": f"@{alias_map[raw_name]}",
                    "comment": str(n["comment"]),
                })

        for n in nodes:
            target_alias = f"@{alias_map[str(n['name'])]}"
            for conn in n.get("internal_inputs") or []:
                src_name = str(conn["source_name"])
                if src_name in alias_map:
                    ops.append({
                        "op": "connect",
                        "target": target_alias,
                        "input_index": int(conn.get("input_index", 0)),
                        "source": f"@{alias_map[src_name]}",
                        "output_index": int(conn.get("output_index", 0)),
                    })
            for conn in n.get("external_inputs") or []:
                if conn.get("source_path"):
                    ops.append({
                        "op": "connect",
                        "target": target_alias,
                        "input_index": int(conn.get("input_index", 0)),
                        "source": str(conn["source_path"]),
                        "output_index": int(conn.get("output_index", 0)),
                    })

        for n in nodes:
            flags = dict(n.get("flags") or {})
            if flags:
                ops.append({
                    "op": "set_flags",
                    "target": f"@{alias_map[str(n['name'])]}",
                    "flags": flags,
                })
        return ops

    def fork_and_benchmark_subgraph(
        self,
        scope_path: str,
        branches: List[Dict[str, Any]],
        node_paths: Optional[List[str]] = None,
        validate_node_name: Optional[str] = None,
        expectations: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Fork a subgraph into isolated temporary subnets, apply branch edits, benchmark, and rank."""
        if not branches:
            raise ValueError("branches must be a non-empty list")
        h = self._coedit_hou()
        if h is None:
            raise RuntimeError("Houdini module 'hou' is unavailable")
        scope = h.node(scope_path)
        if scope is None:
            raise ValueError(f"Scope node not found: {scope_path}")

        base_delta = self.export_subgraph_delta(scope_path, node_paths=node_paths, capture_boundary_geo=True)
        parent = scope.parent() if callable(getattr(scope, "parent", None)) else h.node("/obj")
        if parent is None:
            parent = scope
        live_rev_before = self.get_graph_revision(scope_path)["revision"]

        results: List[Dict[str, Any]] = []
        for idx, branch in enumerate(branches):
            branch_id = str(branch.get("branch_id") or f"branch_{idx:02d}")
            safe_id = "".join(c if c.isalnum() or c == "_" else "_" for c in branch_id)
            fork_name = f"__hl_fork_{safe_id}_{uuid.uuid4().hex[:6]}"
            fork_node = None
            t0 = time.perf_counter()
            try:
                fork_node = parent.createNode(
                    str(scope.type().name()) if callable(getattr(scope, "type", None)) else "geo",
                    fork_name,
                )
                fork_path = str(fork_node.path())
                fork_rev = self.get_graph_revision(fork_path)["revision"]
                base_ops = self._delta_to_patch_operations(base_delta)
                patch_res = self.apply_graph_patch(
                    fork_path,
                    base_ops,
                    expected_revision=fork_rev,
                    idempotency_key=f"fork_base_{fork_name}",
                    undo_label=f"HoudiniLens Fork Base: {branch_id}",
                )
                if patch_res.get("state") != "applied":
                    raise RuntimeError(f"Base fork patch failed: {patch_res.get('error')}")

                branch_ops = list(branch.get("operations") or [])
                if branch_ops:
                    cur_rev = patch_res["revision"]
                    rewritten_ops = []
                    for op in branch_ops:
                        op_copy = dict(op)
                        tgt = op_copy.get("target")
                        if isinstance(tgt, str) and not tgt.startswith("/") and not tgt.startswith("@"):
                            op_copy["target"] = f"{fork_path}/{tgt}"
                        src = op_copy.get("source")
                        if isinstance(src, str) and not src.startswith("/") and not src.startswith("@"):
                            op_copy["source"] = f"{fork_path}/{src}"
                        rewritten_ops.append(op_copy)
                    b_res = self.apply_graph_patch(
                        fork_path,
                        rewritten_ops,
                        expected_revision=cur_rev,
                        idempotency_key=f"fork_branch_{fork_name}",
                        undo_label=f"HoudiniLens Fork Branch: {branch_id}",
                    )
                    if b_res.get("state") != "applied":
                        raise RuntimeError(f"Branch patch failed: {b_res.get('error')}")

                for edit in branch.get("code_edits") or []:
                    if hasattr(self, "author_node_code"):
                        edit_kw = dict(edit)
                        edit_kw["parent_path"] = fork_path
                        self.author_node_code(**edit_kw)

                target_name = validate_node_name or (
                    base_delta["nodes"][-1]["name"] if base_delta["nodes"] else None
                )
                target_node = h.node(f"{fork_path}/{target_name}") if target_name else None
                cook_t0 = time.perf_counter()
                if target_node is not None and callable(getattr(target_node, "cook", None)):
                    target_node.cook(force=True)
                cook_ms = round((time.perf_counter() - cook_t0) * 1000.0, 3)

                verdict = "pass"
                validation_report = None
                if target_node is not None and expectations and hasattr(self, "validate_node"):
                    validation_report = self.validate_node(str(target_node.path()), expectations)
                    verdict = str(validation_report.get("verdict") or ("pass" if validation_report.get("passed") else "fail"))

                branch_delta = self.export_subgraph_delta(fork_path, capture_boundary_geo=False)
                results.append({
                    "branch_id": branch_id,
                    "verdict": verdict,
                    "cook_elapsed_ms": cook_ms,
                    "total_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    "validation": validation_report,
                    "delta": branch_delta,
                })
            except Exception as exc:
                results.append({
                    "branch_id": branch_id,
                    "verdict": "error",
                    "cook_elapsed_ms": None,
                    "total_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    "error": str(exc),
                    "delta": None,
                })
            finally:
                if fork_node is not None:
                    try:
                        fork_node.destroy()
                    except Exception:
                        pass

        verdict_rank = {"pass": 0, "inconclusive": 1, "fail": 2, "error": 3}
        ranked = sorted(
            results,
            key=lambda r: (
                verdict_rank.get(r["verdict"], 4),
                float(r["cook_elapsed_ms"]) if r["cook_elapsed_ms"] is not None else float("inf"),
            ),
        )
        live_rev_after = self.get_graph_revision(scope_path)["revision"]
        return {
            "scope_path": scope_path,
            "live_revision_before": live_rev_before,
            "live_revision_after": live_rev_after,
            "live_scope_untouched": live_rev_before == live_rev_after,
            "winner_branch_id": ranked[0]["branch_id"] if ranked else None,
            "branches": ranked,
            "base_delta_sha256": base_delta["delta_sha256"],
        }

    def merge_subgraph_delta(
        self,
        scope_path: str,
        delta: Dict[str, Any],
        expected_revision: str,
        clear_existing_targets: bool = True,
        undo_label: str = "HoudiniLens: Merge Subgraph",
        authorization: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Atomically merge a portable subgraph delta into ``scope_path`` inside an undo group."""
        h = self._coedit_hou()
        if h is None:
            raise RuntimeError("Houdini module 'hou' is unavailable")
        scope = h.node(scope_path)
        if scope is None:
            raise ValueError(f"Scope node not found: {scope_path}")

        ops: List[Dict[str, Any]] = []
        if clear_existing_targets:
            target_names = {str(n["name"]) for n in (delta.get("nodes") or [])}
            for child in sorted(list(scope.children() or []), key=lambda c: str(c.name())):
                if str(child.name()) in target_names:
                    ops.append({"op": "delete", "target": str(child.path())})

        ops.extend(self._delta_to_patch_operations(delta))
        if not ops:
            raise ValueError("Delta contains no operations to merge")

        patch_res = self.apply_graph_patch(
            scope_path,
            ops,
            expected_revision=expected_revision,
            idempotency_key=f"merge_{delta.get('delta_sha256', '')[:12]}_{uuid.uuid4().hex[:6]}",
            undo_label=undo_label,
            authorization=authorization,
        )
        return patch_res


__all__ = ["CoEditMixin", "compute_graph_diff"]
