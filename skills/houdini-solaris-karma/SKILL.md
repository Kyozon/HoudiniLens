---
name: houdini-solaris-karma
description: Inspect Solaris USD stages, author MaterialX shader networks, and run non-blocking Karma XPU/CPU previews with visual diffing.
---

# Solaris & Karma XPU Lookdev Workflow

1. **Inspect the stage:** Call `inspect_solaris_stage(lop_path)` and `get_hardware_profile` to check cameras, lights, materials, `RenderVar`s/AOVs, and whether Karma XPU is recommended.
2. **Edit MaterialX safely:** Batch parameter edits with `set_material_parameters` (atomic, preserves Manual update mode) and wire named shader ports with `connect_vop_named`.
3. **Render off-thread:** Queue `render_solaris_preview(lop_path=..., engine='auto', queued=True)`. Stage export finishes quickly on the main thread while `husk` executes in a cancellable background subprocess — keeping Houdini's UI responsive.
4. **Compare objectively:** Pass before/after renders to `compare_renders` to inspect MAE, RMSE, PSNR, SSIM, silhouette IoU, and the red/cyan diff heatmap.
5. **Inspect AOVs:** Request `render_var='N'`, `'P'`, or custom AOV names to isolate shading vs. geometry issues.
