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
| Live inspection | `get_scene_info`, `get_current_context`, `get_selection`, `get_node`, `get_network` |
| Discovery | `list_node_types`, `get_node_type_schema`, `list_parameters`, `list_hdas` |
| Editing | `create_node`, `modify_node`, `delete_node`, `set_parameters`, `connect_nodes`, `layout_children`, `layout_graph`, `set_flags`, `set_material` |
| Validation | `get_cook_diagnostics`, `get_geometry_summary`, `validate_node` |
| Visual review | `capture_viewport_screenshot`, `render_single_view`, `render_quad_views`, `render_specific_camera` |
| Background work | `start_houdini_job`, `get_job_status`, `get_job_result`, `cancel_job`, `list_jobs` |
| Optional OPUS | model discovery, generation, variation, job polling, and GLTF/USD import |
| Escape hatch | `execute_houdini_code` for operations not covered by typed tools |

Routine edits are grouped in Houdini's undo stack. Results use structured success/error envelopes, large listings are paginated, screenshots and renders return native MCP image content, and geometry checks can report topology, bounds, attributes, groups, cook messages, and non-finite numeric values.

## Requirements

- An interactive Houdini session using Python 3. Houdini 18.5 users must launch its Python 3 build.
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
exec(open(r"C:\path\to\HoudiniLens\start_houdinilens_in_houdini.py").read())
```

This reloads the package, stops an older instance if necessary, and starts the local command and status listeners. To stop it manually:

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

1. Read `get_current_context`, `get_selection`, or the relevant `get_network` page.
2. Use the discovery tools before creating unfamiliar nodes or setting unfamiliar parameters.
3. Prefer typed edit tools so changes are validated and undoable.
4. Check `get_cook_diagnostics` or `validate_node` after meaningful edits.
5. Use `capture_viewport_screenshot` for a compact visual checkpoint. Its default keeps viewport overlays; set `beauty_pass=true` for a clean image.
6. Poll long render/import jobs through `get_job_status`, then retrieve them with `get_job_result`.

The status service stays responsive while a long operation occupies Houdini's main thread. Queued jobs can be cancelled; a job already running in Houdini cannot be interrupted safely.

## Rendering notes

Single- and quad-view renders frame the displayed geometry with a generated 512 x 512 camera and support OpenGL, Karma CPU/XPU, and Mantra where those render nodes are available in the installed Houdini version. The render helpers recreate these reserved node names, so do not use them for production nodes:

- `/obj/MCP_CAM_CENTER`
- `/obj/MCP_CAMERA`
- `/out/MCP_OGL_RENDER`, `/out/MCP_CPU_KARMA`, `/out/MCP_GPU_KARMA`, or `/out/MCP_MANTRA`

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

The remaining rendering and `hou` integration paths require an interactive Houdini session.

## Security

HoudiniLens binds to `localhost` by default, but any local process that reaches its command port can modify the open scene and invoke `execute_houdini_code`. Start the server only when needed, keep it loopback-only, and stop it when the session is finished.

## Credits and license

HoudiniLens is derived from [capoomgit/houdini-mcp](https://github.com/capoomgit/houdini-mcp), which was inspired by [ahujasid/blender-mcp](https://github.com/ahujasid/blender-mcp). Released under the [MIT License](LICENSE).
