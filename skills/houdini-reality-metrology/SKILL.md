---
name: houdini-reality-metrology
description: Calibrate reference photos to a live Solaris USD stage, inspect multi-AOV EXRs, enforce protected-geometry volumetric locks, and produce non-authorizing causal reports with HoudiniLens v3.0.
---

# Houdini Reality-to-USD Metrology Workflow

1. **Inventory & temporal gate first:** Run `inventory_reference_images` (never substitute `published` date for `capture` date; keep `quarantine`, `review`, and `context_only` explicit).
2. **Verify completeness:** If `segment_reference_images` or `recognize_architectural_text` returns `incomplete_worker` or `stale_evidence`, stop and report incomplete coverage — never treat empty output as a pass.
3. **Extract composed stage safely:** Call `extract_composed_stage` with explicit `prim_patterns`; reject `missing_coverage` and `coordinate_frame_double_transform`.
4. **Lock & check protected regions:** Call `verify_scene_invariants` to check both named protected prim fingerprints AND volumetric/raycast intrusions from unrelated prims across the whole stage.
5. **Solve & attribute in 3D:** Use `match_reference_cameras` (batch-independent) or `solve_reference_camera` (held-out RMS < 4 px), then `render_inspection_passes` + `pick_viewport_pixel(x, y)` for exact `(usd_prim, instance_path, face_id)` attribution.
6. **Classify causally:** Emit Finding Schema v1.0 via `classify_discrepancies` (`completeness -> temporal -> camera -> occlusion -> lettering/geometry -> albedo/lighting`) and aggregate via `generate_inspection_report`. Never treat `INCONCLUSIVE_WITHHELD` as `PASS_VERIFIED`.
7. **Authority boundary:** Keep `automatic_approval: false`. Apply explicitly authorized Solaris edits solely through `author_usd_overlay_layer` / `validate_revision`, rolling back automatically on invariant failure.
