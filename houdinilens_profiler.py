"""Performance profiling mixin for HoudiniLens v2.0.

Uses ``hou.perfMon`` when available (recording exact node cook times and memory
estimates), with a portable wall-clock + recursive upstream ``cookCount()``
delta fallback for minimal or mocked Houdini builds.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Dict, List, Optional

try:
    import hou as _hou  # type: ignore
except ImportError:  # pragma: no cover
    _hou = None


def _safe(obj: Any, method: str, default: Any = None) -> Any:
    fn = getattr(obj, method, None)
    if not callable(fn):
        return default
    try:
        return fn()
    except Exception:
        return default


def _collect_upstream(root: Any, max_nodes: int = 500) -> List[Any]:
    seen = {root.path()}
    nodes = [root]
    queue: deque[Any] = deque([root])
    while queue and len(nodes) < max_nodes:
        cur = queue.popleft()
        for src in (_safe(cur, "inputs", ()) or ()):
            if src is None:
                continue
            sp = src.path()
            if sp not in seen:
                seen.add(sp)
                nodes.append(src)
                queue.append(src)
    return nodes


def _build_optimization_hints(hotspots: List[Dict[str, Any]]) -> List[str]:
    hints: List[str] = []
    seen = set()
    for item in hotspots:
        ntype = str(item.get("type") or "").lower()
        cook_ms = float(item.get("cook_ms") or 0.0)
        if ntype in ("attribwrangle", "pointwrangle", "primwrangle") and cook_ms > 50.0 and "opencl" not in seen:
            hints.append(
                f"Consider migrating heavy wrangle '{item['path']}' ({cook_ms:.1f}ms) to an OpenCL GPU SOP."
            )
            seen.add("opencl")
        elif ntype in ("python", "pythonscript") and "python" not in seen:
            hints.append(
                f"Python SOP '{item['path']}' runs single-threaded; rewrite hot loops in VEX or OpenCL."
            )
            seen.add("python")
        elif "foreach" in ntype or ntype == "block_end":
            if "compile" not in seen:
                hints.append(
                    f"Wrap For-Each block '{item['path']}' in compile_begin/compile_end to unlock multi-core cooking."
                )
                seen.add("compile")
        elif ntype in ("pyrosim", "vellumsolver", "dopnet", "flipsolver") and cook_ms > 100.0 and "cache" not in seen:
            hints.append(
                f"Cache heavy solver '{item['path']}' via filecache SOP or offload sweep renders to hython workers."
            )
            seen.add("cache")
    return hints


class ProfilerMixin:
    """Mixin exposing ``profile_network`` for cook-time and memory bottleneck detection."""

    def _profiler_hou(self) -> Any:
        return getattr(self, "hou", None) or _hou

    def profile_network(
        self,
        path: str,
        frames: Optional[List[float]] = None,
        top_n: int = 15,
        force_cook: bool = True,
    ) -> Dict[str, Any]:
        """Cook ``path`` (across optional frames) and report hotspots + hints."""
        h = self._profiler_hou()
        node = h.node(path)
        if node is None:
            raise ValueError(f"Node not found: {path}")

        target_frames = [float(f) for f in frames] if frames else [float(_safe(h, "frame", 1.0) or 1.0)]
        original_frame = _safe(h, "frame")
        upstream = _collect_upstream(node)
        before_counts = {n.path(): int(_safe(n, "cookCount", 0) or 0) for n in upstream}

        perf_mon = getattr(h, "perfMon", None)
        profile_obj = None
        used_perf_mon = False
        if perf_mon is not None and callable(getattr(perf_mon, "startProfile", None)):
            try:
                profile_obj = perf_mon.startProfile("HoudiniLens Profile")
                used_perf_mon = True
            except Exception:
                profile_obj = None

        t0 = time.perf_counter()
        try:
            for frame_val in target_frames:
                if len(target_frames) > 1 and callable(getattr(h, "setFrame", None)):
                    h.setFrame(frame_val)
                node.cook(force=bool(force_cook))
        finally:
            total_wall_ms = (time.perf_counter() - t0) * 1000.0
            if profile_obj is not None and callable(getattr(profile_obj, "stop", None)):
                try:
                    profile_obj.stop()
                except Exception:
                    pass
            if len(target_frames) > 1 and original_frame is not None and callable(getattr(h, "setFrame", None)):
                try:
                    h.setFrame(original_frame)
                except Exception:
                    pass

        hotspots: List[Dict[str, Any]] = []
        if used_perf_mon and profile_obj is not None and callable(getattr(profile_obj, "stats", None)):
            try:
                raw_stats = profile_obj.stats()
                node_times = _safe(raw_stats, "nodeCookTimes") or {}
                for npath, secs in node_times.items():
                    n_obj = h.node(npath)
                    hotspots.append({
                        "path": str(npath),
                        "type": _safe(_safe(n_obj, "type"), "name", "unknown") if n_obj else "unknown",
                        "cook_ms": round(float(secs) * 1000.0, 3),
                        "cook_count_delta": (
                            int(_safe(n_obj, "cookCount", 0) or 0) - before_counts.get(str(npath), 0)
                            if n_obj else 0
                        ),
                    })
            except Exception:
                hotspots = []

        if not hotspots:
            for n in upstream:
                delta = int(_safe(n, "cookCount", 0) or 0) - before_counts.get(n.path(), 0)
                if delta > 0 or n is node:
                    mem_bytes = None
                    geo = _safe(n, "geometry")
                    if geo is not None:
                        mem_bytes = _safe(geo, "intrinsicValue")
                        if callable(getattr(geo, "intrinsicValue", None)):
                            try:
                                mem_bytes = int(geo.intrinsicValue("memoryusage"))
                            except Exception:
                                mem_bytes = None
                    hotspots.append({
                        "path": n.path(),
                        "type": _safe(_safe(n, "type"), "name", "unknown"),
                        "cook_ms": round(total_wall_ms, 3) if n is node else 0.0,
                        "cook_count_delta": delta,
                        "geometry_memory_bytes": mem_bytes,
                    })

        hotspots.sort(key=lambda item: (-float(item.get("cook_ms") or 0.0), -int(item.get("cook_count_delta") or 0)))
        top_hotspots = hotspots[:max(1, int(top_n))]
        hints = _build_optimization_hints(top_hotspots)

        return {
            "path": node.path(),
            "frames": target_frames,
            "used_perf_mon": used_perf_mon,
            "total_wall_ms": round(total_wall_ms, 3),
            "nodes_inspected": len(upstream),
            "top_hotspots": top_hotspots,
            "optimization_hints": hints,
        }


__all__ = [
    "ProfilerMixin",
]
