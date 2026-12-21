---
name: houdini-procedural-architect
description: Build, modify, validate, and visually review SideFX Houdini SOP/OBJ procedural networks safely using HoudiniLens v2.0.
---

# Houdini Procedural Architect Workflow

1. **Orient without cooking:** Call `get_session_capabilities`, `get_hardware_profile`, and `inspect_network(path=..., detail='summary', output_format='compact_text')`.
2. **Trace real dependencies:** Before modifying an existing asset, run `trace_dependencies(path, direction='both', include_references=True)` so channel expressions, `object_merge` nodes, and HDA boundaries are never broken.
3. **Discover, don't guess:** Use `list_node_types`, `get_node_type_schema`, and `search_houdini_docs` for exact parameter names and H21/H22 idioms.
4. **Apply transactional patches:** Read `get_graph_revision(scope_path)` (use `depth='recursive'` for nested subnets) and submit one `apply_graph_patch` with a unique `idempotency_key`. Set `allow_nested=True` when authoring inside subnets.
5. **Use rich typed ops:** Use `set_expression`, `set_ramp`, `set_multiparm`, `connect_named`, `set_color`, `create_network_box`, and `create_sticky_note` instead of falling back to `execute_houdini_code`.
6. **Verify and visually inspect:** Run `validate_node` (with `min_nonzero_axes`, `require_normals`, `unit_normals`, `require_uvs`, `no_degenerate_primitives`, `no_invalid_numbers`) and `capture_viewport_screenshot` / `render_contact_sheet`. Remember `passed=null` (`inconclusive`) is not a clean pass.
7. **Profile heavy graphs:** Run `profile_network` and follow OpenCL / compile-block hints.
