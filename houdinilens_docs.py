"""Local Houdini documentation search, curated H21/H22 idioms, and live ``hou`` introspection.

Inspired by Official Blender Lab MCP's ``search_api_docs``/``search_manual_docs``
and SideFX's Apex Script MCP curated token-light library. Works offline without
network access and enriches results with live ``hou`` docstrings and local
``$HFS/houdini/help/*.zip`` cards whenever Houdini is installed.
"""

from __future__ import annotations

import inspect
import os
import re
import zipfile
from typing import Any, Dict, List, Optional

_CURATED_CARDS: List[Dict[str, Any]] = [
    {
        "id": "vex_point_wrangle_basics",
        "domain": "vex",
        "title": "VEX Point Wrangle: attributes, channels, and normals",
        "keywords": ["vex", "wrangle", "chf", "chi", "chramp", "normal", "@P", "@N", "attribwrangle"],
        "summary": "Use explicit channel types (chf/chi/chv/chs/chramp) and typed attribute prefixes (f@, i@, v@, s@).",
        "snippet": (
            'float amp = chf("amp");\n'
            'float freq = chf("freq");\n'
            'v@P += normalize(@N) * amp * noise(@P * freq);\n'
            'f@mask = clamp(chramp("profile", relbbox(0, @P).y), 0.0, 1.0);'
        ),
    },
    {
        "id": "vex_pcfind_neighbors",
        "domain": "vex",
        "title": "VEX Spatial Query: pcfind vs nearpoints",
        "keywords": ["vex", "pcfind", "nearpoints", "point cloud", "radius", "neighbor", "scatter"],
        "summary": "Prefer nearpoints() for simple radius lookups; use pcfind() when filtering by distance/maxpts in attribute wrangles.",
        "snippet": (
            'int pts[] = pcfind(0, "P", @P, chf("radius"), chi("maxpts"));\n'
            'vector avg = {0, 0, 0};\n'
            'foreach (int pt; pts) avg += point(0, "P", pt);\n'
            'if (len(pts) > 0) @P = lerp(@P, avg / len(pts), chf("blend"));'
        ),
    },
    {
        "id": "vex_packed_instancing",
        "domain": "vex",
        "title": "VEX Packed Instancing Attributes",
        "keywords": ["vex", "copytopoints", "instance", "pscale", "orient", "quaternion", "variant"],
        "summary": "copytopoints honors @pscale, @scale, @orient (vector4 quaternion), @N+@up, and @variant/@name piece attribute.",
        "snippet": (
            'f@pscale = fit01(rand(@ptnum + chi("seed")), chf("min_s"), chf("max_s"));\n'
            'float angle = rand(@ptnum * 17 + chi("seed")) * 6.2831853;\n'
            'p@orient = quaternion(angle, {0, 1, 0});\n'
            'i@variant = int(rand(@ptnum * 31) * chi("num_variants"));'
        ),
    },
    {
        "id": "opencl_gpu_sop",
        "domain": "opencl",
        "title": "OpenCL GPU SOP Kernel Pattern",
        "keywords": ["opencl", "gpu", "kernel", "sop", "performance", "parallel", "workitem"],
        "summary": "Bind geometry attributes as OpenCL bindings and process elements in parallel via get_global_id(0).",
        "snippet": (
            "kernel void displace(int P_length, global float *P, global const float *N, float amp) {\n"
            "    int idx = get_global_id(0);\n"
            "    if (idx >= P_length) return;\n"
            "    vstore3(vload3(idx, P) + vload3(idx, N) * amp, idx, P);\n"
            "}"
        ),
    },
    {
        "id": "foreach_block_setup",
        "domain": "sop",
        "title": "For-Each Connected Piece / Named Primitive Block",
        "keywords": ["foreach", "block_begin", "block_end", "compile_begin", "compile_end", "multithreaded", "piece"],
        "summary": "Pair block_begin (method=fetch) with block_end (itermethod=pieces, class=primitive, attrib=name) and wrap with compile_begin/compile_end for CPU parallelism.",
        "snippet": (
            "compile_begin -> block_begin (fetch) -> [per-piece SOPs] -> block_end (feedback/merge) -> compile_end\n"
            "Link block_begin.blockpath -> ../block_end and block_end.templatepath -> ../block_begin."
        ),
    },
    {
        "id": "solver_sop_pattern",
        "domain": "sop",
        "title": "Solver SOP Temporal Accumulation Pattern",
        "keywords": ["solver", "sop", "prev_frame", "feedback", "simulation", "growth"],
        "summary": "Inside solver1/d/s, input 0 is Prev_Frame and input 1 is Input_1 (initial/live source). Always guard frame resets.",
        "snippet": (
            "if (@Frame <= 1) {\n"
            "    f@age = 0;\n"
            "} else {\n"
            "    f@age += @TimeInc;\n"
            "}"
        ),
    },
    {
        "id": "solaris_materialx_karma",
        "domain": "solaris",
        "title": "Solaris MaterialX + Karma XPU Lookdev Pattern",
        "keywords": ["solaris", "usd", "materialx", "mtlx", "karma", "xpu", "lop", "materiallibrary", "rendervar", "aov"],
        "summary": "Build shaders inside a materiallibrary LOP using mtlxstandard_surface + mtlxsurface (named port 'surfaceshader'). Render with husk --renderer BRAY_HdKarmaXPU when GPU is XPU-capable.",
        "snippet": (
            "sopimport -> materiallibrary (subnet: mtlximage -> mtlxstandard_surface.base_color -> collect.surface) "
            "-> assignmaterial -> karmarenderproperties -> usdrender_rop (or render_solaris_preview with engine='xpu')."
        ),
    },
    {
        "id": "copernicus_gpu_cops",
        "domain": "cop",
        "title": "Copernicus (COP2/COP) GPU Image & Heightfield Pattern",
        "keywords": ["copernicus", "cop", "texture", "heightfield", "gpu", "slapcomp", "noise"],
        "summary": "Houdini 20.5+/22 Copernicus nodes run on GPU OpenCL layers (RGBA, Mono, Vector). Author inside /obj/copnet1 or /img using explicit layer input/output names.",
        "snippet": (
            "Use list_node_types(category='Cop') to inspect installed Copernicus operators; "
            "connect named layer sockets with connect_vop_named / connect_named."
        ),
    },
    {
        "id": "apex_rigging_graph",
        "domain": "apex",
        "title": "APEX Procedural Rigging Script & Graph",
        "keywords": ["apex", "rigging", "kinefx", "character", "autorig", "script", "graph"],
        "summary": "APEX represents rigs as evaluated USD/geo data-flow graphs. Use connect_named with exact port names discovered via get_node_type_schema.",
        "snippet": (
            "Use author_node_code(node_type='apex::script', ...) or inspect existing APEX graphs via "
            "inspect_network(..., detail='standard') before modifying named ports."
        ),
    },
    {
        "id": "hda_authoring_rules",
        "domain": "hda",
        "title": "Production HDA Authoring & Versioning Rules",
        "keywords": ["hda", "otl", "digital asset", "version", "promote", "portability", "pythonmodule"],
        "summary": "Always namespace & version HDAs (studio::asset::1.0), promote artist controls via configure_hda_interface, avoid $HIP//tmp leaks, and test in a clean hython worker.",
        "snippet": (
            "1. create_hda_from_subnet(source, '/assets/my_tool.hda', 'studio::my_tool::1.0')\n"
            "2. configure_hda_interface(instance_path, parameters=[...], bind_children=True)\n"
            "3. verify_hda_portability(instance_path)"
        ),
    },
]


def _score_text(tokens: List[str], haystack: str) -> int:
    lower = haystack.lower()
    score = 0
    for tok in tokens:
        if tok in lower:
            score += 2 if re.search(rf"\b{re.escape(tok)}\b", lower) else 1
    return score


def _search_curated(tokens: List[str], domain: str) -> List[Dict[str, Any]]:
    hits = []
    for card in _CURATED_CARDS:
        if domain != "all" and card["domain"] != domain:
            continue
        blob = " ".join([card["title"], card["summary"], " ".join(card["keywords"]), card["snippet"]])
        score = _score_text(tokens, blob)
        if score > 0:
            hits.append({
                "source": "curated_card",
                "domain": card["domain"],
                "title": card["title"],
                "summary": card["summary"],
                "snippet": card["snippet"],
                "score": score,
            })
    return hits


def _search_hou_api(tokens: List[str], hou_module: Any, max_hits: int = 8) -> List[Dict[str, Any]]:
    if hou_module is None or not tokens:
        return []
    hits: List[Dict[str, Any]] = []
    for name in sorted(dir(hou_module)):
        if name.startswith("_"):
            continue
        lower_name = name.lower()
        name_score = sum(3 for tok in tokens if tok in lower_name)
        if name_score == 0:
            continue
        attr = getattr(hou_module, name, None)
        doc = inspect.getdoc(attr) or ""
        sig = ""
        if callable(attr):
            try:
                sig = str(inspect.signature(attr))
            except (TypeError, ValueError):
                sig = "()"
        score = name_score + _score_text(tokens, doc[:400])
        hits.append({
            "source": "hou_api",
            "domain": "hom",
            "title": f"hou.{name}{sig}",
            "summary": (doc.splitlines()[0] if doc else "")[:240],
            "snippet": doc[:600],
            "score": score,
        })
        if len(hits) >= max_hits * 3:
            break
    hits.sort(key=lambda h: (-h["score"], h["title"]))
    return hits[:max_hits]


def _search_hfs_help_zips(tokens: List[str], domain: str, max_hits: int = 6) -> List[Dict[str, Any]]:
    hfs = os.environ.get("HFS")
    if not hfs or not tokens:
        return []
    help_dir = os.path.join(hfs, "houdini", "help")
    if not os.path.isdir(help_dir):
        return []
    hits: List[Dict[str, Any]] = []
    for zip_name in ("vex.zip", "hom.zip", "nodes.zip"):
        zip_path = os.path.join(help_dir, zip_name)
        if not os.path.isfile(zip_path):
            continue
        card_domain = zip_name.replace(".zip", "")
        if domain != "all" and domain != card_domain:
            continue
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.namelist():
                    if not member.endswith(".txt"):
                        continue
                    score = _score_text(tokens, member)
                    if score <= 0:
                        continue
                    try:
                        raw = zf.read(member).decode("utf-8", errors="ignore")
                    except Exception:
                        continue
                    first_lines = " ".join(l.strip() for l in raw.splitlines()[:8] if l.strip())
                    hits.append({
                        "source": f"hfs_help:{zip_name}",
                        "domain": card_domain,
                        "title": member,
                        "summary": first_lines[:240],
                        "snippet": raw[:700],
                        "score": score + _score_text(tokens, first_lines),
                    })
                    if len(hits) >= max_hits * 3:
                        break
        except (OSError, zipfile.BadZipFile):
            continue
    hits.sort(key=lambda h: (-h["score"], h["title"]))
    return hits[:max_hits]


def list_doc_topics() -> List[Dict[str, str]]:
    """Return all curated doc topic titles and domains for MCP resources."""
    return [
        {"id": c["id"], "domain": c["domain"], "title": c["title"]}
        for c in _CURATED_CARDS
    ]


def search_houdini_docs(
    query: str,
    domain: str = "all",
    limit: int = 8,
    hou_module: Any = None,
) -> Dict[str, Any]:
    """Search curated Houdini 21/22 idioms, live ``hou`` docstrings, and local help ZIPs."""
    clean_query = (query or "").strip()
    if not clean_query:
        raise ValueError("query must be non-empty")
    clean_domain = (domain or "all").strip().lower()
    max_results = max(1, min(int(limit), 30))
    tokens = [t for t in re.findall(r"[A-Za-z0-9_@]+", clean_query.lower()) if len(t) >= 2]
    if not tokens:
        tokens = [clean_query.lower()]

    combined: List[Dict[str, Any]] = []
    combined.extend(_search_curated(tokens, clean_domain))
    if clean_domain in ("all", "hom", "python"):
        combined.extend(_search_hou_api(tokens, hou_module, max_hits=max_results))
    combined.extend(_search_hfs_help_zips(tokens, clean_domain, max_hits=max_results))

    combined.sort(key=lambda item: (-int(item.get("score") or 0), item.get("title", "")))
    return {
        "query": clean_query,
        "domain": clean_domain,
        "total_matches": len(combined),
        "results": combined[:max_results],
    }


__all__ = [
    "search_houdini_docs",
    "list_doc_topics",
]
