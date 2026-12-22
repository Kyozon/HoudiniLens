# HoudiniLens v3.0.0 Usage Guide

## Transports & Client Setup

```bash
# Default stdio MCP (compact mode keeps 27 high-leverage tools exposed; discover all others via list_toolsets / describe_tools / call_toolset_tool)
houdinilens generate-config --client claude-code --tool-mode compact

# Streamable HTTP MCP endpoint (http://127.0.0.1:8765/mcp, /events SSE, /health)
uv run python houdini_mcp_server.py --transport streamable-http --http-port 8765
houdinilens generate-config --client cursor --transport streamable-http --http-port 8765

# Pluggable external CV worker self-test
uv run houdinilens-cv-worker --self-test
```

## Authority & Safety Defaults

- **Protected manifests:** Lock reference geometry with `protect_scene_prims(lop_path, prim_paths, manifest_path=...)`. Subsequent `verify_scene_invariants` calls check exact prim fingerprints **and** scan the entire stage for volumetric/raycast intrusions (duplicate bridges, proxy shells, holdout masks) introduced under unrelated prim paths.
- **Non-authorizing findings:** Every inspection finding returns `decision.automatic_approval = false` and `decision.scene_edit_authorized = false`. Empty or temporally withheld reports yield `INCONCLUSIVE_WITHHELD`, never `PASS_VERIFIED`.
- **Reversible overlays:** Authorized edits run through `validate_revision` / `author_usd_overlay_layer` on isolated `.usda` overlay sublayers with automatic rollback if protected invariants fail.
- **Native `Ctrl+Z`:** Every `apply_graph_patch`, `merge_subgraph_delta`, `apply_subgraph_recipe`, and `patch_apex_graph` wraps changes inside `hou.undos.group(...)` when Houdini UI undos are active.

## New Toolsets in v3.0.0

| Toolset | Tools |
| --- | --- |
| `coedit` | `subscribe_live_events`, `poll_live_events`, `export_subgraph_delta`, `fork_and_benchmark_subgraph`, `merge_subgraph_delta` |
| `metrology` | `inventory_reference_images`, `extract_video_frames`, `segment_reference_images`, `recognize_architectural_text`, `extract_composed_stage`, `index_scene_cameras`, `match_reference_cameras`, `generate_camera_candidates`, `solve_reference_camera`, `render_inspection_passes`, `pick_viewport_pixel`, `reconstruct_reference_cloud`, `register_point_cloud`, `compare_scene_geometry`, `protect_scene_prims`, `verify_scene_invariants`, `inspect_pedestrian_routes`, `extract_scene_section`, `compare_scene_appearance`, `classify_discrepancies`, `generate_inspection_report`, `validate_revision` |
| `solaris` (extended) | `inspect_usd_composition`, `author_usd_overlay_layer` |
| `copernicus` | `inspect_copernicus_network`, `validate_copernicus_layer` |
| `apex` | `inspect_apex_graph`, `patch_apex_graph`, `evaluate_apex_rig_poses` |
| `tops` | `inspect_top_network`, `execute_top_network` |
| `temporal` | `import_walk_trajectory_camera`, `validate_simulation`, `render_temporal_strip` |
| `recipes` | `index_hda_catalog`, `search_recipes_and_hdas`, `save_subgraph_recipe`, `apply_subgraph_recipe` |

## New Resources & Prompts

- **Resources:** `houdini://events/recent`, `houdini://protection/manifests`, `houdini://recipes/catalog` (plus 6 v2.0 resources including 7 skills at `houdini://skills/{skill_name}`).
- **Prompts:** `reality_metrology_audit`, `simulation_guardrail`, `copernicus_pbr_lookdev` (plus 4 v2.0 prompts).
