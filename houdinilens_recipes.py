"""Local HDA & reusable procedural Recipe catalog for HoudiniLens v3.0.

Indexes built-in Houdini 21/22 idioms, saved studio JSON recipes under
``~/.houdinilens/recipes`` (or ``HOUDINILENS_RECIPES_DIR``), and loaded
``hou.hda`` / ``$HOUDINI_PATH/otls`` definitions for fast keyword discovery
and one-shot transactional subgraph insertion.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import hou  # type: ignore
except ImportError:  # pragma: no cover
    hou = None  # type: ignore


BUILTIN_RECIPES: List[Dict[str, Any]] = [
    {
        "recipe_id": "sop_compiled_foreach",
        "title": "Compiled For-Each Primitive Block",
        "context": "Sop",
        "tags": ["compile", "foreach", "multithread", "performance", "loop"],
        "description": "Multithreaded compile_begin / foreach_begin / foreach_end / compile_end pattern for per-piece SOP processing.",
        "node_types": ["compile_begin", "foreach_begin", "foreach_end", "compile_end"],
        "operations": [
            {"op": "create", "node_type": "compile_begin", "name": "compile_begin1", "alias": "cb", "position": [0, 0]},
            {"op": "create", "node_type": "foreach_begin", "name": "foreach_begin1", "alias": "fb", "position": [0, -1.2]},
            {"op": "create", "node_type": "foreach_end", "name": "foreach_end1", "alias": "fe", "position": [0, -3.0]},
            {"op": "create", "node_type": "compile_end", "name": "compile_end1", "alias": "ce", "position": [0, -4.2]},
            {"op": "connect", "target": "@fb", "input_index": 0, "source": "@cb", "output_index": 0},
            {"op": "connect", "target": "@fe", "input_index": 0, "source": "@fb", "output_index": 0},
            {"op": "connect", "target": "@ce", "input_index": 0, "source": "@fe", "output_index": 0},
        ],
    },
    {
        "recipe_id": "sop_vdb_boolean_bevel",
        "title": "VDB Smooth Boolean & Remesh",
        "context": "Sop",
        "tags": ["vdb", "boolean", "sdf", "hard-surface", "remesh", "bevel"],
        "description": "Robust watertight VDB conversion -> smooth combine -> convertvdb polygons with normal recalculation.",
        "node_types": ["vdbfrompolygons", "vdbcombine", "convertvdb", "normal"],
        "operations": [
            {"op": "create", "node_type": "vdbfrompolygons", "name": "vdb_a", "alias": "va", "position": [-1.5, 0]},
            {"op": "create", "node_type": "vdbfrompolygons", "name": "vdb_b", "alias": "vb", "position": [1.5, 0]},
            {"op": "create", "node_type": "vdbcombine", "name": "vdb_union", "alias": "vc", "position": [0, -1.5]},
            {"op": "create", "node_type": "convertvdb", "name": "to_poly", "alias": "cp", "position": [0, -3.0]},
            {"op": "create", "node_type": "normal", "name": "normals", "alias": "nm", "position": [0, -4.2]},
            {"op": "connect", "target": "@vc", "input_index": 0, "source": "@va", "output_index": 0},
            {"op": "connect", "target": "@vc", "input_index": 1, "source": "@vb", "output_index": 0},
            {"op": "connect", "target": "@cp", "input_index": 0, "source": "@vc", "output_index": 0},
            {"op": "connect", "target": "@nm", "input_index": 0, "source": "@cp", "output_index": 0},
        ],
    },
    {
        "recipe_id": "sop_opencl_deformer",
        "title": "OpenCL GPU Point Deformer",
        "context": "Sop",
        "tags": ["opencl", "gpu", "deform", "fast", "parallel"],
        "description": "GPU-accelerated OpenCL SOP wired to a clean output null for high-density point deformation.",
        "node_types": ["opencl", "null"],
        "operations": [
            {"op": "create", "node_type": "opencl", "name": "deform_ocl", "alias": "oc", "position": [0, 0]},
            {"op": "create", "node_type": "null", "name": "OUT_DEFORM", "alias": "out", "position": [0, -1.5]},
            {"op": "connect", "target": "@out", "input_index": 0, "source": "@oc", "output_index": 0},
        ],
    },
    {
        "recipe_id": "solaris_component_materialx_variants",
        "title": "Solaris Component Builder MaterialX Variants",
        "context": "Lop",
        "tags": ["solaris", "usd", "materialx", "variants", "lookdev", "component"],
        "description": "Component geometry -> MaterialX library -> material assignment -> component output scaffold.",
        "node_types": ["componentgeometry", "materiallibrary", "componentmaterial", "componentoutput"],
        "operations": [
            {"op": "create", "node_type": "componentgeometry", "name": "comp_geo", "alias": "cg", "position": [0, 0]},
            {"op": "create", "node_type": "materiallibrary", "name": "mat_lib", "alias": "ml", "position": [2.2, -0.8]},
            {"op": "create", "node_type": "componentmaterial", "name": "comp_mat", "alias": "cm", "position": [0, -1.8]},
            {"op": "create", "node_type": "componentoutput", "name": "comp_out", "alias": "co", "position": [0, -3.2]},
            {"op": "connect", "target": "@cm", "input_index": 0, "source": "@cg", "output_index": 0},
            {"op": "connect", "target": "@cm", "input_index": 1, "source": "@ml", "output_index": 0},
            {"op": "connect", "target": "@co", "input_index": 0, "source": "@cm", "output_index": 0},
        ],
    },
    {
        "recipe_id": "solaris_karma_inspection_aovs",
        "title": "Solaris Karma Metrology AOV Stack",
        "context": "Lop",
        "tags": ["solaris", "karma", "aov", "exr", "albedo", "depth", "normal", "cryptomatte", "metrology"],
        "description": "Karma render settings wired to linear beauty, albedo, depth, world P/N, and ID inspection render vars.",
        "node_types": ["karmarenderproperties", "renderproduct", "usdrender_rop"],
        "operations": [
            {"op": "create", "node_type": "karmarenderproperties", "name": "karma_props", "alias": "kp", "position": [0, 0]},
            {"op": "create", "node_type": "renderproduct", "name": "inspect_exr", "alias": "rp", "position": [0, -1.5]},
            {"op": "create", "node_type": "usdrender_rop", "name": "render_inspect", "alias": "rr", "position": [0, -3.0]},
            {"op": "connect", "target": "@rp", "input_index": 0, "source": "@kp", "output_index": 0},
            {"op": "connect", "target": "@rr", "input_index": 0, "source": "@rp", "output_index": 0},
        ],
    },
    {
        "recipe_id": "copernicus_pbr_texture_pack",
        "title": "Copernicus PBR Texture Channel Pack",
        "context": "Cop",
        "tags": ["copernicus", "cop", "pbr", "albedo", "normal", "roughness", "texture", "gpu"],
        "description": "Noise heightfield -> height to normal -> albedo/roughness range normalization -> ROP image output.",
        "node_types": ["fractalnoise", "heighttonormal", "remap", "rop_image"],
        "operations": [
            {"op": "create", "node_type": "fractalnoise", "name": "height_src", "alias": "hn", "position": [0, 0]},
            {"op": "create", "node_type": "heighttonormal", "name": "tangent_n", "alias": "tn", "position": [-1.5, -1.5]},
            {"op": "create", "node_type": "remap", "name": "roughness_remap", "alias": "rm", "position": [1.5, -1.5]},
            {"op": "create", "node_type": "rop_image", "name": "export_pbr", "alias": "ro", "position": [0, -3.0]},
            {"op": "connect", "target": "@tn", "input_index": 0, "source": "@hn", "output_index": 0},
            {"op": "connect", "target": "@rm", "input_index": 0, "source": "@hn", "output_index": 0},
            {"op": "connect", "target": "@ro", "input_index": 0, "source": "@tn", "output_index": 0},
        ],
    },
    {
        "recipe_id": "apex_rig_control_layer",
        "title": "APEX Autorig Component Layer",
        "context": "Apex",
        "tags": ["apex", "rig", "animation", "character", "packed"],
        "description": "Pack character geometry folder -> APEX autorig component -> APEX scene invoke evaluation scaffold.",
        "node_types": ["apex::packcharacter", "apex::autorigcomponent", "apex::sceneinvoke"],
        "operations": [
            {"op": "create", "node_type": "apex::packcharacter", "name": "pack_char", "alias": "pc", "position": [0, 0]},
            {"op": "create", "node_type": "apex::autorigcomponent", "name": "rig_ctrl", "alias": "rc", "position": [0, -1.5]},
            {"op": "create", "node_type": "apex::sceneinvoke", "name": "eval_rig", "alias": "ev", "position": [0, -3.0]},
            {"op": "connect", "target": "@rc", "input_index": 0, "source": "@pc", "output_index": 0},
            {"op": "connect", "target": "@ev", "input_index": 0, "source": "@rc", "output_index": 0},
        ],
    },
    {
        "recipe_id": "vellum_drape_sim_setup",
        "title": "Vellum Cloth Drape & Cache",
        "context": "Dop",
        "tags": ["vellum", "cloth", "simulation", "solver", "cache", "temporal"],
        "description": "Vellum cloth constraints -> Vellum solver -> File Cache output for temporal validation.",
        "node_types": ["vellumconstraints", "vellumsolver", "filecache"],
        "operations": [
            {"op": "create", "node_type": "vellumconstraints", "name": "cloth_cfg", "alias": "vc", "position": [0, 0]},
            {"op": "create", "node_type": "vellumsolver", "name": "cloth_sim", "alias": "vs", "position": [0, -1.5]},
            {"op": "create", "node_type": "filecache", "name": "cache_sim", "alias": "fc", "position": [0, -3.0]},
            {"op": "connect", "target": "@vs", "input_index": 0, "source": "@vc", "output_index": 0},
            {"op": "connect", "target": "@fc", "input_index": 0, "source": "@vs", "output_index": 0},
        ],
    },
]


def get_recipes_dir() -> Path:
    env_dir = os.getenv("HOUDINILENS_RECIPES_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".houdinilens" / "recipes"


def _tokenize(text: str) -> List[str]:
    return [t for t in re.split(r"[^a-z0-9_]+", str(text or "").lower()) if t]


def _load_saved_recipes() -> List[Dict[str, Any]]:
    rdir = get_recipes_dir()
    if not rdir.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for path in sorted(rdir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("recipe_id"):
                data["_source_path"] = str(path)
                data.setdefault("kind", "recipe_saved")
                out.append(data)
        except Exception:
            continue
    return out


def search_recipes_and_hdas_local(
    query: str,
    *,
    context: Optional[str] = None,
    limit: int = 10,
    extra_entries: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Keyword-weighted search across built-in recipes, saved JSON recipes, and indexed HDAs."""
    q_tokens = _tokenize(query)
    ctx_filter = str(context or "").strip().lower()
    pool: List[Dict[str, Any]] = []
    for rec in BUILTIN_RECIPES:
        item = dict(rec)
        item["kind"] = "recipe_builtin"
        pool.append(item)
    pool.extend(_load_saved_recipes())
    if extra_entries:
        pool.extend(extra_entries)

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for entry in pool:
        if ctx_filter and str(entry.get("context") or "").lower() != ctx_filter:
            continue
        if not q_tokens:
            scored.append((1.0, entry))
            continue
        title_t = set(_tokenize(entry.get("title", "")))
        tags_t = set(_tokenize(" ".join(entry.get("tags") or [])))
        types_t = set(_tokenize(" ".join(entry.get("node_types") or [])))
        desc_t = set(_tokenize(entry.get("description", "")))
        rid_t = set(_tokenize(entry.get("recipe_id", "")))
        score = 0.0
        for tok in q_tokens:
            if tok in rid_t:
                score += 4.0
            if tok in title_t:
                score += 3.5
            if tok in tags_t:
                score += 3.0
            if tok in types_t:
                score += 2.5
            if tok in desc_t:
                score += 1.0
        if score > 0.0:
            scored.append((score, entry))

    scored.sort(key=lambda pair: (-pair[0], str(pair[1].get("recipe_id") or "")))
    matches = []
    for s, item in scored[:max(1, int(limit))]:
        matches.append({
            "score": round(s, 3),
            "recipe_id": item.get("recipe_id"),
            "kind": item.get("kind", "recipe"),
            "title": item.get("title"),
            "context": item.get("context"),
            "tags": list(item.get("tags") or []),
            "node_types": list(item.get("node_types") or []),
            "description": item.get("description", ""),
            "operation_count": len(item.get("operations") or []),
        })
    return {
        "query": query,
        "context": context,
        "total_matches": len(scored),
        "matches": matches,
    }


class RecipeCatalogMixin:
    """Mixin for indexing studio HDAs and saving/applying reusable subgraph recipes."""

    def _recipe_hou(self):
        return getattr(self, "_hou_override", None) or hou

    def _ensure_recipe_state(self) -> None:
        if not hasattr(self, "_indexed_hda_entries"):
            self._indexed_hda_entries = []

    def index_hda_catalog(self, extra_dirs: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """Index loaded ``hou.hda`` files and ``.hda``/``.otl`` directories."""
        self._ensure_recipe_state()
        entries: List[Dict[str, Any]] = []
        seen_ids = set()
        h = self._recipe_hou()
        hda_mod = getattr(h, "hda", None) if h is not None else None
        if hda_mod is not None and callable(getattr(hda_mod, "loadedFiles", None)):
            for fpath in list(hda_mod.loadedFiles() or []):
                try:
                    defs = hda_mod.definitionsInFile(fpath) if callable(getattr(hda_mod, "definitionsInFile", None)) else []
                except Exception:
                    defs = []
                for d in defs:
                    tname = str(d.nodeTypeName()) if callable(getattr(d, "nodeTypeName", None)) else ""
                    if not tname or tname in seen_ids:
                        continue
                    seen_ids.add(tname)
                    cat = str(d.nodeTypeCategory().name()) if callable(getattr(d, "nodeTypeCategory", None)) else ""
                    desc = str(d.description() if callable(getattr(d, "description", None)) else tname)
                    entries.append({
                        "recipe_id": f"hda::{tname}",
                        "kind": "hda",
                        "title": desc,
                        "context": cat,
                        "tags": ["hda", cat.lower(), tname.lower()],
                        "node_types": [tname],
                        "description": f"Installed HDA from {fpath}",
                        "library_path": str(fpath),
                    })

        scan_dirs: List[Path] = [Path(d) for d in (extra_dirs or [])]
        for env_part in str(os.getenv("HOUDINI_PATH") or "").split(os.pathsep):
            if env_part and env_part != "&":
                scan_dirs.append(Path(env_part) / "otls")
        scanned_files = 0
        for sdir in scan_dirs:
            if not sdir.is_dir():
                continue
            for fpath in sorted(sdir.iterdir()):
                if fpath.suffix.lower() in {".hda", ".hdanc", ".hdalc", ".otl"}:
                    scanned_files += 1
                    rid = f"hda_file::{fpath.stem}"
                    if rid not in seen_ids:
                        seen_ids.add(rid)
                        entries.append({
                            "recipe_id": rid,
                            "kind": "hda_file",
                            "title": fpath.stem,
                            "context": "Sop",
                            "tags": ["hda", "otl", fpath.stem.lower()],
                            "node_types": [fpath.stem],
                            "description": f"Studio HDA library file: {fpath}",
                            "library_path": str(fpath),
                        })

        self._indexed_hda_entries = entries
        return {
            "indexed_hda_count": len(entries),
            "scanned_hda_files": scanned_files,
            "builtin_recipe_count": len(BUILTIN_RECIPES),
            "saved_recipe_count": len(_load_saved_recipes()),
            "recipes_dir": str(get_recipes_dir()),
        }

    def search_recipes_and_hdas(
        self,
        query: str,
        context: Optional[str] = None,
        limit: int = 10,
    ) -> Dict[str, Any]:
        self._ensure_recipe_state()
        return search_recipes_and_hdas_local(
            query,
            context=context,
            limit=limit,
            extra_entries=self._indexed_hda_entries,
        )

    def save_subgraph_recipe(
        self,
        recipe_id: str,
        title: str,
        scope_path: str,
        *,
        node_paths: Optional[Sequence[str]] = None,
        description: str = "",
        tags: Optional[Sequence[str]] = None,
        context: str = "Sop",
    ) -> Dict[str, Any]:
        """Extract a normalized, portable JSON recipe from live nodes and save to recipes dir."""
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(recipe_id)).strip("_")
        if not safe_id:
            raise ValueError("recipe_id must contain alphanumeric characters")

        if hasattr(self, "export_subgraph_delta"):
            delta = self.export_subgraph_delta(scope_path, node_paths=list(node_paths) if node_paths else None, capture_boundary_geo=False)
            nodes = list(delta.get("nodes") or [])
        else:
            raise RuntimeError("export_subgraph_delta is required to save a subgraph recipe")

        # Normalize positions around (0, 0) and scrub /tmp machine-local string parms.
        positions = [n["position"] for n in nodes if n.get("position") is not None]
        origin_x = positions[0][0] if positions else 0.0
        origin_y = positions[0][1] if positions else 0.0
        alias_map = {str(n["name"]): f"r_{i}" for i, n in enumerate(nodes)}
        ops: List[Dict[str, Any]] = []
        node_types = sorted({str(n["type"]) for n in nodes})

        for i, n in enumerate(nodes):
            pos = n.get("position")
            norm_pos = [round(pos[0] - origin_x, 3), round(pos[1] - origin_y, 3)] if pos is not None else [0.0, float(-i * 1.2)]
            c_op: Dict[str, Any] = {
                "op": "create",
                "node_type": str(n["type"]),
                "name": str(n["name"]),
                "alias": alias_map[str(n["name"])],
                "position": norm_pos,
            }
            if n.get("color") is not None:
                c_op["color"] = list(n["color"])
            ops.append(c_op)
            clean_parms = {
                k: v for k, v in dict(n.get("parms") or {}).items()
                if not (isinstance(v, str) and (v.startswith("/tmp/") or "\\Temp\\" in v))
            }
            if clean_parms:
                ops.append({"op": "set_parameters", "target": f"@{alias_map[str(n['name'])]}", "values": clean_parms})
            for pname, expr_spec in dict(n.get("expressions") or {}).items():
                ops.append({
                    "op": "set_expression",
                    "target": f"@{alias_map[str(n['name'])]}",
                    "parameter": pname,
                    "expression": str(expr_spec.get("expression", "")),
                    "language": str(expr_spec.get("language", "hscript")),
                })
        for n in nodes:
            for conn in n.get("internal_inputs") or []:
                src = str(conn["source_name"])
                if src in alias_map:
                    ops.append({
                        "op": "connect",
                        "target": f"@{alias_map[str(n['name'])]}",
                        "input_index": int(conn.get("input_index", 0)),
                        "source": f"@{alias_map[src]}",
                        "output_index": int(conn.get("output_index", 0)),
                    })
        for n in nodes:
            flags = dict(n.get("flags") or {})
            if flags:
                ops.append({"op": "set_flags", "target": f"@{alias_map[str(n['name'])]}", "flags": flags})

        recipe = {
            "recipe_id": safe_id,
            "title": str(title),
            "context": str(context),
            "tags": list(tags or []),
            "description": str(description),
            "node_types": node_types,
            "operations": ops,
        }
        rdir = get_recipes_dir()
        rdir.mkdir(parents=True, exist_ok=True)
        out_path = rdir / f"{safe_id}.json"
        out_path.write_text(json.dumps(recipe, indent=2, sort_keys=True), encoding="utf-8")
        return {"recipe_id": safe_id, "saved_path": str(out_path), "operation_count": len(ops), "node_types": node_types}

    def apply_subgraph_recipe(
        self,
        recipe_id: str,
        target_scope_path: str,
        expected_revision: str,
        *,
        name_prefix: str = "",
        position_offset: Sequence[float] = (0.0, 0.0),
        parameter_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
        undo_label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Instantiate a built-in or saved recipe atomically through ``apply_graph_patch``."""
        found = None
        for r in BUILTIN_RECIPES + _load_saved_recipes():
            if str(r.get("recipe_id")) == str(recipe_id):
                found = r
                break
        if found is None:
            raise ValueError(f"Recipe not found: {recipe_id}")

        ox, oy = float(position_offset[0]), float(position_offset[1])
        overrides = dict(parameter_overrides or {})
        ops: List[Dict[str, Any]] = []
        alias_to_name: Dict[str, str] = {}

        for raw_op in found.get("operations") or []:
            op = dict(raw_op)
            if op.get("op") == "create":
                raw_name = str(op.get("name") or op["type"])
                final_name = f"{name_prefix}{raw_name}" if name_prefix else raw_name
                op["name"] = final_name
                if op.get("alias"):
                    alias_to_name[str(op["alias"])] = raw_name
                if op.get("position") is not None:
                    op["position"] = [float(op["position"][0]) + ox, float(op["position"][1]) + oy]
                ops.append(op)
                if raw_name in overrides:
                    tgt_ref = f"@{op['alias']}" if op.get("alias") else f"{target_scope_path.rstrip('/')}/{final_name}"
                    ops.append({"op": "set_parameters", "target": tgt_ref, "values": dict(overrides[raw_name])})
            else:
                ops.append(op)

        return self.apply_graph_patch(
            target_scope_path,
            ops,
            expected_revision=expected_revision,
            undo_label=undo_label or f"HoudiniLens Recipe: {recipe_id}",
        )


__all__ = [
    "BUILTIN_RECIPES",
    "RecipeCatalogMixin",
    "get_recipes_dir",
    "search_recipes_and_hdas_local",
]
