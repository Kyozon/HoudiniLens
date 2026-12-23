---
name: houdini-hda-engineering
description: Package, promote interfaces, version, and clean-room verify production Houdini Digital Assets using HoudiniLens v2.0.
---

# Production HDA Engineering Workflow

1. **Pre-audit the subnet:** Run `audit_scene(scope_path=subnet_path)` and `trace_dependencies(subnet_path)` to eliminate external links, errors, and stray nodes.
2. **Package safely:** Call `create_hda_from_subnet(source_path, library_path, 'studio::asset::1.0')`. Refuses overwrites and preserves the source subnet.
3. **Promote artist controls:** Use `configure_hda_interface(instance_path, parameters=[...], bind_children=True)` to expose folders, floats, ints, toggles, menus, vectors, colors, and files linked via `ch("../<parm>")`.
4. **Version updates cleanly:** Use `update_hda_definition(instance_path, new_version='1.1', python_module=..., help_text=...)` for atomic version bumps with backup/rollback.
5. **Portability audit:** Call `verify_hda_portability(instance_path)` in the live Houdini GUI session to catch `$HIP` or `/tmp` leaks.
6. **Boundary sweep:** Run `sweep_variants` across default/min/max parameter extremes (runs in-process in the live GUI and restores initial parameter values) with `build_contact_sheet=True` and visually review the resulting contact sheet.
