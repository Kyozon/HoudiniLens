---
name: houdini-temporal-simulation
description: Import 4D walk-trajectory cameras, guard simulations with strided blowup checks, and render temporal motion strips using HoudiniLens v3.0.
---

# Houdini 4D Temporal & Simulation Workflow

1. **Walk trajectories:** Load solved photogrammetry poses via `import_walk_trajectory_camera`. Inspect `unregistered_gaps` and never double-apply a parent frame transform.
2. **Early blowup guardrails:** Before caching heavy sims, run `validate_simulation(node_path, start_frame=1, end_frame=48, stride=8, abort_on_blowup=True)` to detect NaNs, velocity spikes, bbox explosions, volume drift, VDB RAM blowups, and ground tunneling while restoring the artist's playbar frame.
3. **Motion verification:** Render a labeled strip via `render_temporal_strip` and confirm `frozen_simulation_detected` is `false`.
