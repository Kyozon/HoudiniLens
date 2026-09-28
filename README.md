# HoudiniLens

HoudiniLens is a local [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) bridge for inspecting, editing, validating, and visually reviewing a live [SideFX Houdini](https://www.sidefx.com/) session from an MCP-capable AI client.

It works against the `.hip` file already open in Houdini, so an agent can focus on the active network instead of repeatedly loading and scanning the whole scene with `hython`.

```text
MCP client <-- stdio --> houdini_mcp_server.py
                              |
                    localhost TCP/JSON
                       9877 commands
                       9878 job status
                              |
                    Live Houdini session
```

## What it can do

| Area | MCP tools |
| --- | --- |
| Live inspection | `get_session_capabilities`, `get_scene_info`, `get_current_context`, `get_selection`, `get_node`, `get_network` |
| Graph changes | `get_graph_revision`, `apply_graph_patch`, `get_patch_status`, `get_operation_status` |
| Discovery | `list_node_types`, `get_node_type_schema`, `list_parameters`, `list_hdas` |
| HDA development | `inspect_hda`, `create_hda_from_subnet` |
| Editing | `create_node`, `modify_node`, `delete_node`, `set_parameters`, `connect_nodes`, `layout_children`, `layout_graph`, `set_flags`, `set_material` |
| Validation | `get_cook_diagnostics`, `get_geometry_summary`, `validate_node` |
| Visual review | `capture_viewport_screenshot`, `render_single_view`, `render_quad_views`, `render_specific_camera` |
| Background work | `start_houdini_job`, `get_job_status`, `get_job_result`, `cancel_job`, `list_jobs` |
| Optional OPUS | model discovery, generation, variation, job polling, and GLTF/USD import |
| Escape hatch | `execute_houdini_code` for operations not covered by typed tools |

Routine edits are grouped in Houdini's undo stack. Results use structured success/error envelopes, large listings are paginated, screenshots and renders return native MCP image content, and geometry checks can report topology, bounds, attributes, groups, cook messages, and non-finite numeric values.

## Requirements

- An interactive Houdini session using Python 3. Houdini 22.0.429 on macOS is the tested build for v1.1; other versions need their own integration checks.
- Python 3.12 or newer for the external MCP bridge.
- [`uv`](https://docs.astral.sh/uv/) for the commands below, or an equivalent Python environment.
- An MCP client that supports stdio servers.

## Quick start

Clone the repository and install the bridge dependencies:

```powershell
git clone https://github.com/Kyozon/HoudiniLens.git
cd HoudiniLens
uv sync --frozen
```

In Houdini, create a shelf tool with the following script. Replace the path with your clone's path:

```python
import runpy
runpy.run_path(r"C:\path\to\HoudiniLens\start_houdinilens_in_houdini.py")
```

This loads a replacement before stopping the old bridge and restores the old instance if startup fails. Finish or cancel pending jobs before reloading. Reconnect the MCP client after upgrading to refresh its tool schemas. To stop it manually:

```python
import HoudiniLens
HoudiniLens.stop_server()
```

Configure your MCP client to launch the bridge. Most clients accept the same JSON shape:

```json
{
  "mcpServers": {
    "houdinilens": {
      "command": "uv",
      "args": [
        "--directory",
        "C:/path/to/HoudiniLens",
        "run",
        "python",
        "houdini_mcp_server.py"
      ]
    }
  }
}
```

Restart the MCP client after changing its configuration. Houdini must be open and the shelf tool must be running before the bridge can execute tools.

### Custom ports

The default command port is `9877`; job status uses the next port, `9878`. Set `HOUDINILENS_PORT` to the same value in both Houdini and the MCP server configuration to override the command port.

## Recommended agent workflow

1. Read `get_session_capabilities`, then `get_current_context`, `get_selection`, or the relevant `get_network` page.
2. Use the discovery tools before creating unfamiliar nodes or setting unfamiliar parameters.
3. For a coherent build, read `get_graph_revision(path)` and submit `apply_graph_patch` with that revision, a unique idempotency key, and up to 200 operations on direct children. Legacy create/modify/parameter/connect/flag tools use the same recovery kernel.
4. Edits return cached diagnostics and avoid intermediate explicit cooks. Queue `validate_node`, `get_geometry_summary`, or `get_cook_diagnostics` (`cook=true`) through `start_houdini_job` for costly checks. Numeric scans report pass/fail/inconclusive with coverage; `passed=null` is not proof of clean geometry.
5. `capture_viewport_screenshot` queues by default. Poll and retrieve the native image through `get_job_result`. Set `queued=false` only for deliberate synchronous capture. Overlay capture remains the default; use `beauty_pass=true` for clean images.
6. Reconcile a lost mutation response with `get_operation_status(request_id)`. Reuse a graph idempotency key only for an identical request. A new edit or revised precondition needs a new key.

See [the v1.1 workflow and limits](docs/USAGE_v1.1.md) for a graph patch example and HDA export instructions.

The status service stays responsive while a long operation occupies Houdini's main thread. Queued jobs can be cancelled; a job already running in Houdini cannot be interrupted safely.

## Rendering notes

Single- and quad-view renders use uniquely named temporary 512 x 512 camera/ROP resources and remove them on completion or failure. Existing `MCP_CAMERA`, `MCP_CAM_CENTER`, and render nodes are preserved. Optional `target_paths` scope previews to objects (or their displayed SOPs). Quad previews include three orthographic views and a perspective view.

The legacy `opengl` engine option now selects the Flipbook ROP where available, with an older-operator fallback. Karma CPU/XPU and Mantra paths remain available where their operators exist; operator presence alone does not certify renderer/platform support.

Viewport capture is non-destructive and removes its temporary PNG after encoding it into the MCP response.

## Optional OPUS integration

Copy `urls.env.example` to `urls.env`, add your RapidAPI key, and subscribe to the OPUS API. `urls.env` is ignored by Git. Without these values, the core Houdini tools still work and the bridge reports that OPUS is disabled.

```dotenv
RAPIDAPI_HOST_URL=https://opus5.p.rapidapi.com/
RAPIDAPI_HOST=opus5.p.rapidapi.com
RAPIDAPI_KEY=your_key_here
```

Imported archives are unpacked under the system temporary directory. Houdini keeps the extracted files because the created `gltf_hierarchy` node references them.

## Development

The pure-Python contract, bridge, queue, and validation behavior can be tested without Houdini:

```powershell
uv run --with pytest python -m pytest -q
```

Run `tests/houdini_smoke.py`, `tests/houdini_hda_smoke.py`, `tests/houdini_reload_smoke.py`, and `tests/houdini_render_smoke.py` with the installed `hython` for real-Houdini tests in separate empty processes. They do not load the artist's HIP. Viewport capture still requires an interactive session; headless rendering also requires a supported graphics device. On macOS Houdini 22.0.429, the render smoke currently detects clipped Flipbook output, reproduced with native Houdini nodes. Use live viewport capture for verified visual review; targeted camera previews remain unverified on this build.

## Security

HoudiniLens binds to `localhost` by default, but any local process that reaches its command port can modify the open scene and invoke `execute_houdini_code`. Start the server only when needed, keep it loopback-only, and stop it when the session is finished.

## Credits and license

HoudiniLens is derived from [capoomgit/houdini-mcp](https://github.com/capoomgit/houdini-mcp), which was inspired by [ahujasid/blender-mcp](https://github.com/ahujasid/blender-mcp). Released under the [MIT License](LICENSE).
