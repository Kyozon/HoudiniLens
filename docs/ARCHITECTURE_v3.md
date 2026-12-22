# HoudiniLens v3.0 Architecture

HoudiniLens **v3.0.0** (protocol version **4**) completes all 6 v3.0 architectural pillars and integrates the reality-to-USD spatial metrology design from the Astra v18 handoff while remaining 100% general-purpose (zero hardcoded project paths) and stdlib-clean.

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
   - Pure-Python header/EXIF parser, SHA-256 reference inventory, and strict temporal policy (`recent_candidate`, `context_only`, `review`, `quarantine` — never substitutes `published` date for `capture` date).
   - External persistent CV worker bridge (MLX SAM 3.1 / DINOv2 / Apple Vision OCR) with strict `incomplete_worker` / `stale_evidence` SHA-256 receipt gates.
   - Configurable composed-stage extraction (`missing_coverage` refusal + double coordinate-frame transform guard).
   - Pure-Python median-split AABB BVH raycaster & plane slicer, camera calibration fingerprints (distinct from render digests), batch-independent 1-to-1 camera matching, Levenberg–Marquardt PnP camera solver with held-out RMS validation, synchronized multi-AOV EXR passes (`Beauty`, `Clay`, `Albedo`, `depth.Z`, `P`, `N`, `DirectLight`, `Emission`, `PrimID`, `InstanceID`, `MaterialID`, `FaceID`), `pick_viewport_pixel(x, y)`, Umeyama/Kabsch 3D similarity registration, volumetric + raycast protected-region invariants, full-width pedestrian corridor checks, and causal Finding Schema v1.0 reporting (`INCONCLUSIVE_WITHHELD` never masquerades as `PASS_VERIFIED`).
4. **Modern Houdini 21/22 Pillars (`houdinilens_modern.py`)**
   - Solaris OpenUSD composition arc debugging (`inspect_usd_composition`) and protected-prim-checked reversible `.usda` overlay sublayers (`author_usd_overlay_layer`).
   - Copernicus 2D/3D GPU COP network inspection and PBR layer validation (albedo energy range, tangent-space normal unit/Z checks, NaN/Inf, flat-buffer detection).
   - Packed APEX rig graph inspection, port-type-checked atomic patching with rollback, and pose deformation evaluation.
   - PDG / TOPs inspection and cooperative execution diagnostics.
5. **4D Temporal & Simulation Guardrails (`houdinilens_temporal.py`)**
   - Time-sampled walk-trajectory camera import with tracking-gap detection and double-transform protection.
   - Strided simulation validation catching NaNs, velocity spikes, bbox explosions, volume drift, VDB RAM blowups, and ground tunneling with early abort and playbar frame restoration.
   - Temporal motion-strip contact-sheet rendering with frozen-simulation detection.
6. **Local HDA & Reusable Recipe Catalog (`houdinilens_recipes.py`)**
   - 8 built-in H21/H22 procedural recipes, `$HOUDINI_PATH/otls` + `hou.hda` indexing, weighted keyword search, normalized JSON recipe saving, and transactional recipe instantiation.
