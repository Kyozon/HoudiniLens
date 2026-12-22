---
name: houdini-copernicus-apex-tops
description: Debug OpenUSD composition stacks, validate Copernicus PBR GPU layers, patch packed APEX rig graphs safely, and orchestrate PDG/TOPs in HoudiniLens v3.0.
---

# Houdini Copernicus, APEX & TOPs Workflow

1. **Solaris USD composition:** Call `inspect_usd_composition(lop_path, prim_path, attribute_name)` before editing materials or variants to see which layer/arc won. Write changes to reversible sublayers via `author_usd_overlay_layer`.
2. **Copernicus GPU COPs:** Call `inspect_copernicus_network`, then `validate_copernicus_layer` for `albedo` (`0.02..0.90`), `normal_tangent` (`|2*rgb-1| ≈ 1`, `z > 0`), and `roughness`/`metallic` (`0..1`, non-constant).
3. **APEX packed rigs:** Call `inspect_apex_graph` to spot dangling or type-mismatched wires, mutate with `patch_apex_graph` (preflight type-checked with rollback), and test deformations with `evaluate_apex_rig_poses`.
4. **PDG / TOPs:** Call `inspect_top_network` for state tallies and failed work-item logs; trigger cooks via `execute_top_network(generate_only=..., dirty_first=...)`.
