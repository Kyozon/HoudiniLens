# HoudiniLens v3.2.0 Usage Guide

## Transports & Client Setup

```bash
# 1. Install zero-clobber Houdini GUI autostart package (--autostart defaults to true in v3.2.0)
houdinilens install-package --houdini-version 22.0

# 2. Default stdio MCP (compact mode keeps 27 core tools exposed; discover all 108 non-OPUS / 114 total tools via list_toolsets / describe_tools / call_toolset_tool)
# Default port 9877 is omitted from env so the bridge auto-latches via ~/.houdinilens/sessions.
houdinilens generate-config --client claude-code --tool-mode compact

# 3. Streamable HTTP MCP endpoint (http://127.0.0.1:8765/mcp, /events SSE, /health)
uv run python houdini_mcp_server.py --transport streamable-http --http-host 127.0.0.1 --http-port 8765
houdinilens generate-config --client cursor --transport streamable-http --http-port 8765

# 4. Pluggable external CV worker self-test
uv run houdinilens-cv-worker --self-test
```

## Live-GUI Latching & Authority Defaults

- **Single live source of truth:** HoudiniLens v3.2.0 (protocol `6`) connects strictly to an interactive SideFX Houdini GUI session (`hou.isUIAvailable()`). Headless `hython` daemons, `manage_worker_pool`, and `run_in_worker` are removed. Multiple Houdini GUI windows auto-step ports (`9877`, `9879`, ...) and are routable via `list_sessions(probe_live=True)` and `select_session(hip_file="...")`.
- **Non-clobbering scene load & save:** `manage_scene(action="load", filepath=...)` latches without reloading if the `.hip` is already open in the GUI (`force_reload=True` overrides). Save through the live GUI with `manage_scene(action="save")` or `"save_incremental"`.
- **In-process parameter sweeps:** `sweep_variants` runs sequentially inside the latched GUI (`concurrency_used: 1`, `execution_mode: "live_gui_in_process"`), blocks `hip_file` reloads, and restores touched node parameters in `finally:`.
- **Protected manifests:** Lock reference geometry with `protect_scene_prims(lop_path, prim_paths, manifest_path=...)`. Subsequent `verify_scene_invariants` calls check exact prim fingerprints **and** scan the entire stage via `UsdGeom.BBoxCache` for volumetric/raycast intrusions introduced under unrelated prim paths.
- **Non-authorizing findings:** Every inspection finding returns `decision.automatic_approval = false` and `decision.scene_edit_authorized = false`. Empty or temporally withheld reports yield `INCONCLUSIVE_WITHHELD`, never `PASS_VERIFIED`. Explicit render-to-render benchmarks pass `reference={"kind": "benchmark_render"}`.
- **Validated reversible overlays:** Authorized edits run through `validate_revision` / `author_usd_overlay_layer` on hierarchical, `pxr.Sdf`-validated `.usda` overlay sublayers (supporting `bind_subset_material`, `define_prim`, `set_shader_input`, `connect_shader_input`, `connect_output`, and USD row-vector `matrix4d` transforms) with automatic rollback if protected invariants fail.
- **Native `Ctrl+Z`:** Every `apply_graph_patch`, `merge_subgraph_delta`, `apply_subgraph_recipe`, and `patch_apex_graph` wraps changes inside `hou.undos.group(...)` when Houdini UI undos are active.

## Toolsets (v3.0–v3.2 Summary)

| Toolset | Tools |
| --- | --- |
| `session` | `get_session_capabilities`, `get_hardware_profile`, `list_sessions`, `select_session` *(+ `hip_file`)*, `sweep_variants` *(in-process, restores parms)*, `list_toolsets`, `describe_tools`, `call_toolset_tool` |
| `coedit` | `subscribe_live_events`, `poll_live_events`, `export_subgraph_delta`, `fork_and_benchmark_subgraph`, `merge_subgraph_delta` |
| `metrology` | `inventory_reference_images` *(+ `sidecar_json`, `parent_capture_date`, PNG `tEXt`, `sources.csv` globs)*, `extract_video_frames` *(+ `capture_date`, `valid_from`, `construction_state`)*, `segment_reference_images`, `recognize_architectural_text`, `extract_composed_stage`, `index_scene_cameras`, `match_reference_cameras`, `generate_camera_candidates`, `solve_reference_camera`, `render_inspection_passes` *(+ `renderer="auto"\|"karma"\|"diagnostic"`, `samples`, `karma_engine`)*, `pick_viewport_pixel` *(+ `width`, `height`, `geom_subset`, `material_source`, `material_summary`)*, `reconstruct_reference_cloud`, `register_point_cloud`, `compare_scene_geometry`, `protect_scene_prims`, `verify_scene_invariants`, `inspect_pedestrian_routes`, `extract_scene_section`, `compare_scene_appearance`, `classify_discrepancies`, `generate_inspection_report`, `validate_revision` |
| `solaris` (extended) | `inspect_usd_composition`, `author_usd_overlay_layer`, `inspect_material_network` |
| `copernicus` | `inspect_copernicus_network`, `validate_copernicus_layer` |
| `apex` | `inspect_apex_graph`, `patch_apex_graph`, `evaluate_apex_rig_poses` |
| `tops` | `inspect_top_network`, `execute_top_network` |
| `temporal` | `import_walk_trajectory_camera`, `validate_simulation`, `render_temporal_strip` |
| `recipes` | `index_hda_catalog`, `search_recipes_and_hdas`, `save_subgraph_recipe`, `apply_subgraph_recipe` |

## Resources & Prompts

- **Resources:** `houdini://events/recent`, `houdini://protection/manifests`, `houdini://recipes/catalog` (plus 6 v2.0 resources including 7 skills at `houdini://skills/{skill_name}`).
- **Prompts:** `reality_metrology_audit`, `simulation_guardrail`, `copernicus_pbr_lookdev` (plus 4 v2.0 prompts).
