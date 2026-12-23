# HoudiniLens v3.2 Architecture

HoudiniLens **v3.2.1** (protocol version **6**) provides a **standalone auto-latching MCP server (`houdinilens serve`)** paired with a **pure live-GUI-latching** Houdini `uiready.py` plugin (dropping headless `hython` daemons to eliminate split-brain `.hip` file conflicts), while preserving all 6 v3.0 architectural pillars and the Pass 9I district-scale production upgrades. It remains 100% general-purpose (zero hardcoded project paths) and stdlib-clean.

## What's New in v3.2.1 (Standalone Auto-Latching & Zero-Touch `uiready.py`)

- **Post-UI `uiready.py` Autostart Package (`houdini_package/`):** Replaces `scripts/pythonrc.py` (which ran before Qt UI initialization) with `houdinilens_bootstrap.py` and shims under `python3.9libs`–`python3.13libs/uiready.py` and `scripts/python/uiready.py`, plus an optional `toolbar/houdinilens.shelf` button.
- **Process-Lifetime `_ACTIVE_SERVER` Singleton (`__init__.py`, `server.py`):** Prevents `File -> Open` / `File -> New` resets of `hou.session` from orphaning the listener; `_on_hip_file_event` automatically re-attaches `hou.session.houdinimcp_server = self` and updates the session registry.
- **Standalone Auto-Latching Server (`houdinilens serve`, `houdini_mcp_server.py`):** Automatically discovers Houdini preference directories (`>= 19.5`) and installs `packages/HoudiniLens.json` on startup, runs a 2s Starlette lifespan watcher (`poll_and_latch_live_sessions`), probes default loopback ports (`9877, 9879, 9881, 9883`) to recover unregistered GUI windows (using `pid` reported by `get_session_capabilities()`), enriches `GET /health` with `live_gui_session_count`, `latched_session`, and `active_target`, and transparently re-latches once on non-mutating stale-socket failures.

## What's New in v3.2.0 (Pure Live-GUI Latching)

- **Headless `hython` Daemon Support Removed:** `HythonWorkerPool`, `_WorkerHandle`, `manage_worker_pool`, `run_in_worker`, `budget_headless_only`, and `run_headless_forever` are removed. Executing `houdinilens_workers.py` directly exits with status `2` and instructs the user to open Houdini GUI.
- **GUI-Only Enforcement & Auto-Port-Stepping (`server.py`):** `_ensure_interactive_gui_session(hou)` refuses to start when `hou.isUIAvailable()` is `False` (unless `HOUDINILENS_ALLOW_NON_UI_TEST=1` is set for smoke tests). On port conflicts, `start()` auto-steps up to 16 port pairs (`9877`, `9879`, ...) and exports the bound port via `HOUDINILENS_PORT`.
- **Live `.hip` Sync & Registry-First Auto-Latching (`houdinilens_sessions.py`, `houdini_mcp_server.py`):** `SessionRegistry` accepts only `kind="gui"` and auto-prunes legacy non-GUI JSON files when `prune_dead=True`. `server.py` syncs open `.hip` paths via `hou.hipFile.addEventCallback` (cleanly removed on `stop()`). `_active_target()` resets dead pinned PIDs and prefers live reachable GUI windows from `SessionRegistry` unless `HOUDINILENS_STRICT_PORT=1` is explicitly set. `select_session` supports `hip_file=` full-path or basename matching.
- **Non-Clobbering Scene Management:** `manage_scene(action="load")` returns `loaded: false, already_open_in_gui: true` instead of reloading from disk when the requested `.hip` is already open (unless `force_reload=True`). `save` and `save_incremental` annotate `saved_in_live_gui: true`.
- **In-Process `sweep_variants`:** Runs sequentially inside the latched live GUI (`concurrency_used: 1`, `execution_mode: "live_gui_in_process"`), refuses `hip_file` reloads (`hip_reload_disallowed_in_live_gui`), pre-snapshots touched node parameters via `inspect_nodes` (fallback `get_node_info` + `set_parameters` `changed[].old`), and restores them in `finally:`.
- **Off-Thread Render Subprocesses Preserved:** `BackgroundSubprocessRunner` remains solely for cancellable `husk`/`hoiiotool` render subprocesses that never open `.hip` files, sized by `recommended_bg_render_threads` in `houdinilens_hardware.py`. `SocketLoopServerRunner` (aliased as `HeadlessServerRunner`) remains strictly for Qt-less unit tests.

## The Six Pillars

1. **Streamable HTTP MCP & Zero-Copy IPC (`houdini_mcp_server.py`, `houdinilens_ipc.py`)**
   - Native Starlette ASGI router (`build_http_asgi_app()`) serving `POST /mcp` (JSON-RPC 2.0 with `isError: true` preserved), `GET /events` (SSE live events), and `GET /health`, alongside `stdio` and `sse` transports.
   - `SharedBufferStore` backed by `multiprocessing.shared_memory` (with temp-file `mmap` fallback and SHA-256 verification).
   - Pure-Python multi-channel OpenEXR v2 scanline reader/writer (`UINT`, `HALF`, `FLOAT`, `NONE`/`ZIPS`/`ZIP` with byte reorder + delta predictor, embedded JSON metadata).
2. **Bidirectional Human–Agent Co-Editing & Subgraph Fork/Merge (`houdinilens_coedit.py`, `houdinilens_graph.py`)**
   - Every `apply_graph_patch` executes inside `hou.undos.group(undo_label)` when available (preserving full inverse rollback journaling inside the group).
   - `subscribe_live_events`, `poll_live_events`, and `compute_graph_diff` track selection changes and human graph edits automatically.
   - `export_subgraph_delta` (portable JSON + `.cpio` + boundary geo), `fork_and_benchmark_subgraph` (isolated temporary subnets, live scope untouched), and `merge_subgraph_delta` (atomic, revision-guarded, undo-fused).
3. **Pluggable CV Worker & Reality-to-USD Spatial Metrology (`houdinilens_cv_worker.py`, `houdinilens_metrology.py`)**
   - Pure-Python header/EXIF + PNG `tEXt` capture parser, SHA-256 reference inventory (with `sources.csv` globs, auto-loaded `frames_manifest.json`/`manifest.json`/`<stem>.json` sidecars, and `parent_capture_date`), and strict temporal policy (`recent_candidate`, `context_only`, `review`, `quarantine` — never substitutes `published` date for `capture` date).
   - External persistent CV worker bridge (MLX SAM 3.1 / DINOv2 / Apple Vision OCR) with strict `incomplete_worker` / `stale_evidence` SHA-256 receipt gates.
   - Configurable composed-stage extraction with `Usd.TraverseInstanceProxies()`, `UsdGeom.BBoxCache` spatial pre-culling, fast file-layer hashing (`realPath:size:mtime_ns:dirty`), vectorized NumPy transforms, `UsdGeom.Subset` per-face material bindings, `missing_coverage` refusal, and double coordinate-frame transform guard.
   - 4-tier auto-cascade raycaster (`embree` -> `hou_cpp` -> `numpy_bvh` -> `python_bvh`) with `raycast_batch`, BVH-pruned `closest_surface_distance` & `slice_plane`, LRU caching, native Karma `husk` multi-AOV harness + GGX PBR fallback (`Beauty`, `Clay`, `Albedo`, `DirectLight`, `Specular`, `Roughness`, `Metallic`, `depth.Z`, `P`, `N`, `Emission`, `PrimID`, `InstanceID`, `MaterialID`, `SubsetID`, `FaceID`), `pick_viewport_pixel(x, y)` with `geom_subset` & `material_source` & `material_summary`, Umeyama/Kabsch 3D similarity registration, volumetric + raycast protected-region invariants, full-width pedestrian corridor checks, and causal Finding Schema v1.0 reporting (including explicit `benchmark_render` mode).
4. **Modern Houdini 21/22 Pillars (`houdinilens_modern.py`)**
   - Solaris OpenUSD composition arc debugging (`inspect_usd_composition`), OpenUSD-valid hierarchical `.usda` overlay sublayers (`author_usd_overlay_layer` validated structurally + via `pxr.Sdf.Layer.ImportFromString` & `FindOrOpen`), and MaterialX / UsdPreviewSurface / Karma graph inspection (`inspect_material_network`).
   - Copernicus 2D/3D GPU COP network inspection and PBR layer validation (albedo energy range, tangent-space normal unit/Z checks, NaN/Inf, flat-buffer detection).
   - Packed APEX rig graph inspection, port-type-checked atomic patching with rollback, and pose deformation evaluation.
   - PDG / TOPs inspection and cooperative execution diagnostics.
5. **4D Temporal & Simulation Guardrails (`houdinilens_temporal.py`)**
   - Time-sampled walk-trajectory camera import with tracking-gap detection and double-transform protection.
   - Strided simulation validation catching NaNs, velocity spikes, bbox explosions, volume drift, VDB RAM blowups, and ground tunneling with early abort and playbar frame restoration.
   - Temporal motion-strip contact-sheet rendering with frozen-simulation detection.
6. **Local HDA & Reusable Recipe Catalog (`houdinilens_recipes.py`)**
   - 8 built-in H21/H22 procedural recipes, `$HOUDINI_PATH/otls` + `hou.hda` indexing, weighted keyword search, normalized JSON recipe saving, and transactional recipe instantiation.

## What's New in v3.1.0 (Pass 9I Production Fixes)

- **Valid Hierarchical `.usda` Overlays:** Nested `over`/`def` blocks with identifier validation, `prepend apiSchemas = ["MaterialBindingAPI"]`, `bind_subset_material`, `define_prim`, `set_shader_input`, `connect_shader_input`, `connect_output`, `asset` & `color3f` type inference, column-vector to USD row-vector `matrix4d` transpose, and mandatory `pxr.Sdf` validation before/after writing.
- **`UsdGeom.Subset` & Native Instance Proxy Attribution:** Stage traversal walks `Usd.TraverseInstanceProxies()`, extracts per-face `materialBind` subsets, and populates `material_path`, `geom_subset`, `material_source`, `SubsetID`, and `material_summary` across both `pick_viewport_pixel` and `render_inspection_passes`.
- **MaterialX Graph Inspection (`inspect_material_network`):** Extracts shader graphs, connected textures, disk existence (incl. `<UDIM>` -> `1001`), mean RGB fallback sampling for `.png`/`.exr`, and canonical `pbr_summary` directly or via `(prim_path, face_id)`.
- **Native Karma (`husk`) Inspection AOVs + GGX PBR Diagnostic:** `render_inspection_passes(..., renderer="auto"|"karma"|"diagnostic", samples=16, karma_engine="auto"|"xpu"|"cpu")` executes a validated hierarchical `.usda` render harness with `husk` and fuses Karma shading with subset-aware IDs, falling back cleanly to GGX/Schlick/coat/transmission PBR shading.
- **District-Scale 4-Tier Acceleration:** Auto-cascades `embree` (`embreex`/`pyembree` + `numpy`) -> `hou_cpp` (`hou.Geometry.intersect`) -> `numpy_bvh` -> `python_bvh` (flat stdlib `array`), paired with C++ `UsdGeom.BBoxCache` pre-culling across `extract_composed_stage`, `pick_viewport_pixel`, `verify_scene_invariants`, `inspect_pedestrian_routes`, and `extract_scene_section`.
- **Verified Walk-Frame Sidecar Provenance & Benchmark Mode:** Adds PNG `tEXt` explicit capture-date parsing, `sources.csv` glob rules, auto-loaded `frames_manifest.json`/`manifest.json`/`<stem>.json` sidecars, `parent_capture_date`, and explicit `kind="benchmark_render"` discrepancy mode while never treating `published` date as `capture` date.
