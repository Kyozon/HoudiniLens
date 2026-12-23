# HoudiniLens v3.2.0 — Agent Operating Playbook

This playbook defines how an autonomous scene-building agent should upgrade to, connect to, and operate **HoudiniLens v3.2.0** (protocol version **6**) safely and efficiently. Keep all workflows grounded exclusively in the **artist's running interactive SideFX Houdini GUI session** — headless `hython` daemons are removed in v3.2.0 to prevent split-brain `.hip` file conflicts.

---

## 1. One-Time Upgrade (`v3.0/v3.1` -> `v3.2.0`) & Live-GUI Connection Setup

### 1.1 Stop any legacy headless `hython` daemon, pull, and sync
```bash
# Stop any lingering v3.0/v3.1 headless HoudiniLens process (never restart it)
pkill -f "houdinilens_workers.py" || true

cd /path/to/HoudiniLens
git pull origin main
uv sync
uv run houdinilens sessions --prune
uv run houdinilens doctor --json
uv run houdinilens-cv-worker --self-test
```

Confirm:
- `houdinilens_version` is `"3.2.0"`.
- `mcp_package_installed` is `true`.
- Inspect `hardware.houdini_binaries` (`hfs`, `hython`, `husk`, `hoiiotool`) and `hardware.budget_gui_active` (`recommended_bg_render_threads`, `recommended_karma_engine`).

### 1.2 Install GUI autostart and hot-reload inside the artist's open Houdini window
- **Autostart package (enabled by default in v3.2.0):**
  ```bash
  uv run houdinilens install-package --houdini-version 22.0
  ```
- **Already-open Houdini GUI window:** Run `start_houdinilens_in_houdini.py` via the HoudiniLens shelf tool to hot-reload `v3.2.0` in-place. Existing `_protected_manifests`, `_live_events`, `_live_event_cursor`, idempotency ledgers, and completed job snapshots are preserved across reload.
- **Multiple GUI windows:** Each window auto-steps its listening port pair (`9877`, `9879`, ...) and updates `~/.houdinilens/sessions` whenever a `.hip` file is opened or saved.
- **Verify live handshake:** Call `get_session_capabilities()` and assert:
  - `extension_version == [3, 2, 0]`
  - `protocol_version == 6`
  - `session_kind == "gui"`
  - `execution_mode == "live_gui_only"`
  - `headless_supported == false`

### 1.3 Regenerate MCP config (auto-latching enabled)
- **`stdio` (`compact` recommended — 27 core tools + on-demand discovery across all 108 non-OPUS / 114 total tools):**
  ```bash
  uv run houdinilens generate-config --client claude-code --tool-mode compact
  ```
  Default port `9877` is intentionally omitted so `houdini_mcp_server.py` auto-latches to the live GUI window recorded in `~/.houdinilens/sessions`. Use `select_session(hip_file="...")` if multiple Houdini GUI windows are open.
- **Native Streamable HTTP + SSE (`POST /mcp`, `GET /events`, `GET /health`):**
  ```bash
  uv run python houdini_mcp_server.py --transport streamable-http --http-host 127.0.0.1 --http-port 8765
  uv run houdinilens generate-config --client cursor --transport streamable-http --http-port 8765
  ```
- **Never run headless `hython` daemons against `.hip` files:** `houdinilens_workers.py` refuses CLI execution (exit code `2`), and `HoudiniMCPServer.start()` refuses non-UI sessions. Save edits directly in the live GUI via `manage_scene(action="save" | "save_incremental")`.

---

## 2. Optional Persistent External CV Worker Protocol

Keep heavyweight vision/reconstruction models (e.g., MLX SAM 3.1, PyTorch DINOv2, Swift Apple Vision OCR, COLMAP/VGGT) resident in a separate persistent process outside Houdini's UI thread and Python environment.

Set `HOUDINILENS_CV_WORKER_PORT` in the MCP server's `env` block **before** starting `houdini_mcp_server.py` (it is read at bridge startup).

### JSON-line TCP wire contract (`127.0.0.1:$HOUDINILENS_CV_WORKER_PORT`)
Each call opens a connection, sends one newline-terminated JSON object, and reads one newline-terminated JSON response.

**Segmentation request (`segment_reference_images`):**
```json
{"method": "segment", "params": {"image_path": "/abs/path.png", "sha256": "<hex>", "vocabulary": ["building", "..."], "threshold": 0.5}, "id": "<hex>"}
```
**Segmentation response:**
```json
{"input_sha256": "<must match request sha256>", "worker_version": "sam31-mlx@...", "detections": [...], "descriptor": {"width": 1600, "height": 900, "palette": [0.3, 0.3, 0.4, 0.5], "edges": [0.25, 0.25, 0.25, 0.25], "edge_density": 0.12}}
```

**OCR request (`recognize_architectural_text`):**
```json
{"method": "ocr", "params": {"image_path": "/abs/path.png", "sha256": "<hex>", "languages": ["zh-Hans", "en"]}, "id": "<hex>"}
```
**OCR response:**
```json
{"input_sha256": "<must match request sha256>", "worker_version": "apple-vision@...", "items": [{"text": "...", "confidence": 0.96, "box": [x1, y1, x2, y2]}]}
```

### Mandatory completeness & digest rules
- If you pass `worker_mode="external_required"` without a reachable worker (or omit entries from `cached_replies`), HoudiniLens returns `state: "incomplete_worker"`, `complete: false`.
- If a returned `input_sha256` does not match the image's current SHA-256 on disk, HoudiniLens returns `state: "stale_evidence"`, `complete: false`.
- **Never treat missing, empty, or stale worker output as a pass.**

---

## 3. Scene Authority & Protected-Geometry Boundary

1. **Inspection findings never authorize edits.** Every Finding Schema v1.0 record emitted by `compare_scene_appearance`, `classify_discrepancies`, and `generate_inspection_report` carries:
   - `decision.automatic_approval: false`
   - `decision.scene_edit_authorized: false`
2. **Freeze protected landmarks explicitly:**
   ```text
   protect_scene_prims(
     lop_path="/stage/OUT",
     prim_paths=["/World/Protected/Landmark"],
     manifest_path="/path/to/locks/landmark_lock.json",
     allow_material_edits=true,
     clearance_margin_m=0.05
   )
   ```
   - Attempting to overwrite an existing manifest file without `replace_existing=true` **and** `authorization={"allow_baseline_replace": true}` fails with `baseline_refresh_refused`. **Never refresh a baseline to silence a violation.**
3. **Whole-stage volumetric + raycast verification:** Always run `verify_scene_invariants(lop_path, manifest_path=...)` before saving or delivering. It checks:
   - Exact vertex/face counts, `position_sha256`, `topology_sha256`, `winding_sha256`, visibility, purpose, and displacement bounds on every named protected prim.
   - **Volumetric intrusion** across **every** non-protected prim in the composed stage (catches duplicate bridges or proxy shells introduced under unrelated prim paths even when 2D silhouette IoU exceeds `0.99`).
   - **Primary-ray occlusion & depth shift** from locked review cameras (catches holdout masks and occluding façades).
4. **Authorized Solaris changes go on reversible overlays only:**
   - Use `author_usd_overlay_layer(lop_path, layer_save_path, edits, authorization=...)` or `validate_revision(lop_path, expected_scene_revision, proposed_overlay_edits, authorization={"authorized": true, "allow_protected_geometry": false}, manifest_path=...)`.
   - Protected geometry/transform/visibility edits fail with `unauthorized_protected_edit` unless `authorization.allow_protected_geometry=true` is explicitly supplied by the human.
   - If post-overlay invariants fail, `validate_revision` rolls back and reports `revision_invariant_failed`.

---

## 4. Reality-to-USD Spatial Metrology Workflow (No Static Folder Diffing)

Follow this exact sequence instead of comparing disconnected 2D image folders:

1. **Inventory & temporal gate:**
   - Call `inventory_reference_images(photo_root, sources_csv=..., study_date="YYYY-MM-DD", max_age_days=730)`.
   - Drawings (`kind="Drawing"`) are excluded explicitly. Surface all `catalog_errors`, `missing_files`, `decode_errors`, and `digest_mismatches`.
   - **Temporal rule:** A `published` date is **never** substituted for a `capture` date.
     - `construction` or `capture < valid_from` -> `quarantine` (withheld).
     - `uncertain` or conflicting metadata -> `review` (withheld).
     - Undated or older than `max_age_days` (`built`) -> `context_only` (stable context only; appearance/branding comparisons withheld).
     - Verified `capture` within `max_age_days` (`built`) -> `recent_candidate`.
   - For video archives, use `extract_video_frames(video_path_or_dir, output_dir, ...)` to preserve native dimensions, monotonic timestamps, and SHA-256 receipts.
2. **Extract composed USD stage safely:**
   - Call `extract_composed_stage(lop_path, prim_patterns=[...], purposes=..., include_instances=true, time_code=...)`.
   - Supply explicit `prim_patterns` matching the active hierarchy (never assume legacy hardcoded paths). An empty match fails with `missing_coverage`.
   - Double coordinate-frame transforms are rejected with `coordinate_frame_double_transform`.
3. **Import 4D solved trajectories or solve/match cameras in 3D:**
   - For solved photogrammetry poses, call `import_walk_trajectory_camera(target_parent_path, poses, max_gap_s=1.0, parent_has_frame_transform=...)` to author a time-sampled camera while surfacing `unregistered_gaps` explicitly.
   - Call `index_scene_cameras(lop_path)` and track `fingerprint` separately from `render_digest` — changing focal length or transform under the same USD path invalidates cached calibration (`stale_calibration`).
   - Call `match_reference_cameras(lop_path, references, min_edge_score=0.70, min_margin=0.04)` — deterministic 1-to-1 matching with **no batch-dependent hubness penalty**, backed by 3D projected depth/normal edges. Never promote `camera_proposal` when `view` is `null` (`abstained` / `ambiguous`).
   - On misses, call `generate_camera_candidates` and refine correspondences via `solve_reference_camera(correspondences_3d_2d, width, height, seed_camera=..., refine_focal=true)`. Accept `calibrated` only when held-out reprojection RMS passes (`<= 4.0 px`).
4. **Render synchronized linear multi-AOV EXRs & attribute pixels to USD:**
   - Call `render_inspection_passes(lop_path, camera_path, width=..., height=...)` producing linear multi-channel EXR (`R/G/B/A`, `Clay`, `Albedo`, `DirectLight`, `Emission`, `depth.Z`, `P.x/y/z`, `N.x/y/z`, `UINT` `PrimID`, `InstanceID`, `MaterialID`, `FaceID`), display-transformed sRGB PNG, and a revision-pinned `id_lookup_table`.
   - Call `pick_viewport_pixel(x, y, inspection_exr_path=...)` (or live `lop_path` + `camera_path`) to map a 2D pixel to `{world_pos, world_normal, usd_prim, instance_path, material_path, face_id}`.
   - For dense clouds, use `reconstruct_reference_cloud` (keeping `local_only` reliefs out of world datum), `register_point_cloud` (Umeyama 3D similarity), and `compare_scene_geometry` (metric residuals per USD prim).
5. **Circulation & cross-sections:**
   - Call `inspect_pedestrian_routes(lop_path, waypoints, route_width_m=3.0, lateral_samples=7, ...)` to catch partial-lane rails, curbs, elevation drops, and headroom clearance violations across the full corridor width.
   - Call `extract_scene_section(lop_path, plane_origin, plane_normal, output_png_path=...)` for metric 2D polylines and annotated section PNGs.
6. **Causal classification & epistemic reporting:**
   - Call `classify_discrepancies` / `compare_scene_appearance`. Causes are evaluated strictly in causal order:
     `completeness/hash` -> `temporal policy` -> `camera_mismatch` -> `occlusion/visibility` -> `ocr_loss / missing_physical_lettering / missing_display_artwork` -> `geometry_mismatch` -> `material_mismatch` -> `illumination_mismatch`.
   - Aggregate with `generate_inspection_report(findings, failed_jobs=..., abstained_cameras=..., total_references=..., invariant_result=...)`.
   - Treat epistemic verdicts explicitly:
     - `FAIL_INCOMPLETE`: worker/job failed or hashes stale.
     - `REVIEW_DISCREPANCIES`: discrepancies or invariant violations present.
     - `INCONCLUSIVE_WITHHELD`: zero verified clean comparisons (e.g., all items `context_only` or `abstained`) — **never report this as a pass**.
     - `PASS_VERIFIED`: verified clean comparisons `> 0`, zero discrepancies, zero incomplete/failed items, and invariants passed.

---

## 5. Co-Editing, Undo Fusion & Subgraph Fork/Merge

- **Live UI awareness:** Call `subscribe_live_events(scope_path="/obj")` once, then call `poll_live_events(since_cursor=..., scope_path=...)` before making structural edits so human selections, parameter tweaks, new nodes, and flag toggles are never clobbered.
- **Canonical `apply_graph_patch` rules:**
  - Read `get_graph_revision(scope_path, depth="recursive")` first and pass `expected_revision` + a unique `idempotency_key` + a descriptive `undo_label` (wraps mutations in one native `Ctrl+Z` `hou.undos.group(...)`).
  - Use canonical fields: `node_type` on `create`, `input_index`/`output_index` on `connect`, `values` on `set_parameters`.
  - Use `allow_nested=true` for edits inside subnets. Reserve `execute_houdini_code` strictly as a last resort.
- **Parallel branch exploration:** Call `fork_and_benchmark_subgraph(scope_path, branches=[...], expectations=...)` to test competing architectures inside isolated temporary subnets without touching the live scope revision, then commit the winner atomically with `merge_subgraph_delta(scope_path, delta, expected_revision=..., undo_label=...)`.
- **In-process live-GUI sweeps:** Call `sweep_variants` to evaluate parameter/seed variants sequentially inside the latched Houdini GUI (`concurrency_used: 1`, `execution_mode: "live_gui_in_process"`). Touched parameters are snapshotted and restored in `finally:`, and `hip_file` reloads are rejected (`hip_reload_disallowed_in_live_gui`) so open GUI work is never clobbered.
- **Safe scene load & save:** `manage_scene(action="load", filepath=...)` latches without reloading if the requested `.hip` is already open in the GUI (`force_reload=True` overrides). Save through the live GUI using `manage_scene(action="save" | "save_incremental")`.

---

## 6. Modern Houdini 21/22 Contexts, Temporal Sims & Recipes

- **Solaris USD composition:** Run `inspect_usd_composition(lop_path, prim_path, attribute_name)` before modifying materials or variants to confirm which layer/arc owns the winning opinion.
- **Copernicus GPU COPs:** Call `inspect_copernicus_network`, then `validate_copernicus_layer` for `albedo` (`0.02..0.90`), `normal_tangent` (`|2*rgb-1| ≈ 1`, `z > 0`), and `roughness`/`metallic`/`mask` (`0..1`, non-constant).
- **APEX packed rigs:** Call `inspect_apex_graph` for dangling or type-mismatched ports, mutate safely with `patch_apex_graph` (preflight type-checked with rollback), and test deformations with `evaluate_apex_rig_poses`.
- **PDG / TOPs:** Call `inspect_top_network` for work-item state counts and failed log tails; run graphs with `execute_top_network(top_node_path, generate_only=..., dirty_first=...)`.
- **4D simulation guardrails:** Before caching heavy sims, run `validate_simulation(node_path, start_frame=1, end_frame=48, stride=8, abort_on_blowup=true)` (checks NaNs, velocity spikes, bbox blowup, volume drift, VDB RAM, and ground tunneling while restoring the original frame). Visually check motion with `render_temporal_strip` and confirm `frozen_simulation_detected == false`.
- **HDA & recipe reuse:** Run `index_hda_catalog()` once per project, search before rebuilding from scratch via `search_recipes_and_hdas(query, context=...)`, insert atomically with `apply_subgraph_recipe`, and persist newly validated subgraphs with `save_subgraph_recipe`.

---

## 7. Quick Reference: Toolsets, Resources, Prompts & Skills

- **19 Toolsets (114 total tools / 108 non-OPUS; 27 exposed in `compact` mode; discover hidden tools via `list_toolsets` -> `describe_tools` -> `call_toolset_tool`):**
  `apex`, `code`, `coedit`, `copernicus`, `escape`, `graph`, `hda`, `inspect`, `jobs`, `metrology`, `opus`, `recipes`, `scene_ui`, `session`, `solaris`, `temporal`, `tops`, `validation`, `vision`.
- **9 MCP Resources:**
  - `houdini://session/capabilities`
  - `houdini://hardware/profile`
  - `houdini://sessions/list`
  - `houdini://context/current`
  - `houdini://events/recent`
  - `houdini://protection/manifests`
  - `houdini://recipes/catalog`
  - `houdini://docs/topics`
  - `houdini://skills/{skill_name}`
- **7 MCP Prompts:**
  `procedural_build`, `vex_opencl_kernel`, `solaris_lookdev`, `hda_release`, `reality_metrology_audit`, `simulation_guardrail`, `copernicus_pbr_lookdev`.
- **7 Bundled Skills (`skills/*/SKILL.md` & `houdini://skills/{skill_name}`):**
  `houdini-procedural-architect`, `houdini-vex-opencl`, `houdini-solaris-karma`, `houdini-hda-engineering`, `houdini-reality-metrology`, `houdini-copernicus-apex-tops`, `houdini-temporal-simulation`.
