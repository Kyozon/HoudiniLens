# HoudiniLens v2.0 Usage Guide

## Tool Modes (Token Optimization)

Set `HOUDINILENS_TOOL_MODE` in your MCP client config:
- `full` (default): Exposes all core v1.1 + v2.0 tools (OPUS tools remain hidden unless `HOUDINILENS_ENABLE_OPUS=1` or RapidAPI credentials are configured).
- `compact`: Exposes 26 high-leverage tools covering inspection, patch v2, code authoring, validation, profiling, vision, Solaris, sweeps, and meta-discovery.
- `tool_search`: Exposes only 4 UE 5.9-style meta-tools (`list_toolsets`, `describe_tools`, `call_toolset_tool`, `get_session_capabilities`) for minimal initial context overhead.

## Core Workflows

### 1. Hardware-Aware Orientation
1. Call `get_session_capabilities()` and `get_hardware_profile()`.
2. Read `inspect_network(path="/obj/asset", detail="standard", output_format="compact_text")` — zero cooking, ~80% smaller than raw JSON dumps.
3. Run `trace_dependencies(path="/obj/asset/OUT", direction="both", include_references=True)` to see wire edges, `ch*()` expressions, `object_merge` targets, material links, and HDA boundaries.

### 2. Transactional Graph Patch v2
Use `get_graph_revision(path, depth="recursive")` followed by `apply_graph_patch(..., allow_nested=True)`:
- `create` (accepts `parent="@subnet_alias"` and `color=[r, g, b]`)
- `set_parameters` (scalars and tuples; preserves conservative refusal of animated/referenced parms)
- `set_expression` (`hscript` or `python`)
- `set_ramp` (float or color ramps)
- `set_multiparm` (expands `#` templates across `1..N` instances)
- `connect` / `disconnect` & `connect_named` / `disconnect_named` (MaterialX/VOP/APEX/COP ports)
- `delete` (full state snapshot restored automatically on later-op rollback)
- `set_flags`, `set_comment`, `set_position`, `set_color`, `create_network_box`, `create_sticky_note`

### 3. VEX / OpenCL GPU / Python / APEX Authoring
```json
{
  "parent_path": "/obj/asset",
  "node_type": "attribwrangle",
  "name": "erode_mask",
  "run_over": "points",
  "code": "float amp = chf(\"amp\");\n@P.y -= amp * f@mask;",
  "auto_create_ch_parms": true,
  "verify": true
}
```
Returns line/column parsed `diagnostics` and `attribute_diff` (`added`, `modified_types`). Iterate using `search_replace` blocks.

### 4. Non-Blocking Solaris Karma XPU & Visual Diffing
- `render_solaris_preview(lop_path="/stage/lookdev", engine="auto", queued=True)` exports USD quickly on the main thread and runs `husk` + `hoiiotool` in a cancellable background subprocess (`cancel_job` terminates the OS process).
- Pass before/after paths to `compare_renders(image_a, image_b)` to get MAE, RMSE, PSNR, SSIM, silhouette IoU, and a native MCP diff heatmap image.

### 5. Parallel Sweeps & Clean-Room HDA Verification
- `manage_worker_pool(action="scale", target_count=2)` starts warm Qt-free `hython` workers sized to your CPU/RAM budget.
- `sweep_variants(base_setup=..., variants=[...], build_contact_sheet=True)` executes variants concurrently and returns a single labeled contact-sheet PNG with green/red/amber status bars.
- `verify_hda_portability(path="/obj/asset/my_hda", use_worker=True)` catches `$HIP`/`/tmp` leaks, missing files, unlocked instances, and cook errors cleanly off the GUI session.

## CLI Reference

```bash
houdinilens doctor [--json] [--port 9877]
houdinilens install-package [--autostart] [--houdini-version 22.0] [--pref-dir PATH] [--dry-run] [--uninstall]
houdinilens generate-config --client <claude-code|claude-desktop|cursor|codex|vscode|gemini|antigravity> [--tool-mode full|compact|tool_search] [--write PATH]
houdinilens sessions [--list | --prune]
```
