# HoudiniLens v3.1

HoudiniLens **v3.1.0** (protocol version **5**) builds on the **Hybrid Dual-Engine** [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) architecture with all 6 v3.0 pillars plus the **Pass 9I production upgrades** (OpenUSD-valid hierarchical `.usda` overlays, `UsdGeom.Subset` + instance-proxy binding resolution, MaterialX graph extraction, native Karma `husk` multi-AOV inspection, 4-tier Embree/C++/`numpy` acceleration, and verified sidecar/video capture-date provenance) — see [ARCHITECTURE_v3.md](docs/ARCHITECTURE_v3.md), [USAGE_v3.0.md](docs/USAGE_v3.0.md), and [AGENT_PLAYBOOK_v3.0.md](docs/AGENT_PLAYBOOK_v3.0.md).

```text
MCP Client (Claude / Codex / Cursor / Gemini / Antigravity)
        │  stdio · SSE · Streamable HTTP (POST /mcp · GET /events · GET /health)
        ▼
houdini_mcp_server.py (ToolsetRegistry · Wire isError · 9 Resources · 7 Prompts)
   ├──▶ Shared-Memory IPC & Pure-Python Multi-Channel OpenEXR v2 (UINT/HALF/FLOAT + ZIPS/ZIP)
   ├──▶ Live Houdini GUI (QSocketNotifier + hou.undos.group + live co-edit event diffs)
   │       ├── Subgraph Fork / Benchmark / Undo-Fused Merge (.cpio + JSON deltas)
   │       ├── Reality-to-USD Metrology (Embree/hou C++/NumPy BVH, GeomSubset, Karma/GGX AOVs, BBoxCache)
   │       ├── Modern H22 (OpenUSD-validated .usda overlays, MaterialX inspector, Copernicus, APEX, TOPs)
   │       ├── 4D Temporal (walk cameras, strided sim blowup guardrails, motion strips)
   │       └── Local HDA & Procedural Recipe Catalog (8 built-in + studio JSON recipes)
   ├──▶ Pluggable Persistent CV Worker (MLX SAM 3.1 / DINOv2 / OCR + PNG/sidecar/video provenance)
   └──▶ Warm Headless hython Worker Pool (Qt-free selectors event loop)
```

## Quick Start

### 1. Install dependencies & inspect hardware

```bash
git clone https://github.com/Kyozon/HoudiniLens.git
cd HoudiniLens
uv sync --frozen
uv run python houdinilens_cli.py doctor
```

### 2. Zero-clobber Houdini autostart package

Instead of editing your own `scripts/pythonrc.py`, install a self-contained Houdini package manifest:

```bash
uv run python houdinilens_cli.py install-package --autostart --houdini-version 22.0
```

You can also still launch/hot-reload interactively from a shelf tool:

```python
import runpy
runpy.run_path(r"/path/to/HoudiniLens/start_houdinilens_in_houdini.py")
```

### 3. Generate MCP client configuration

```bash
uv run python houdinilens_cli.py generate-config --client claude-code --tool-mode full
# Supported clients: claude-code, claude-desktop, cursor, codex, vscode, gemini, antigravity
# Supported modes:   full (default), compact (26 core tools), tool_search (4 UE5.9-style meta-tools)
```

## What's New in v2.0

| Area | Highlights |
| --- | --- |
| **Execution Topology** | Hybrid Dual-Engine: live GUI (`QSocketNotifier`) + warm `hython` worker pool (`selectors` loop) + off-thread cancellable `husk` subprocesses. |
| **Hardware Awareness** | `get_hardware_profile` detects CPU, RAM, NVIDIA/Apple/DRM GPUs, OpenCL, and Houdini binaries to auto-select Karma `xpu`/`cpu` and safe worker budgets. |
| **Multi-Session Routing** | Atomic session registry (`~/.houdinilens/sessions`) + `list_sessions` / `select_session` to route across multiple GUI windows and workers. |
| **Graph Patch Kernel v2** | Nested subnet authoring (`allow_nested=True`), `set_expression`, `set_ramp`, `set_multiparm`, `connect_named`/`disconnect_named`, journaled `delete`, `set_color`, `create_network_box`, `create_sticky_note`. |
| **Code Authoring** | `author_node_code` for VEX/OpenCL GPU/Python/APEX with `search_replace`, auto `ch*()` spare-parameter creation, line/col diagnostics, and attribute diffs. |
| **Inspection, Index & Docs** | `inspect_network` (`summary`/`standard`/`full` + `compact_text`), `inspect_nodes` batching, `trace_dependencies` (wires + `ch*()` + `object_merge` + stage/material), `audit_scene`, and offline `search_houdini_docs`. |
| **Validation & Profiling** | C-speed vectorized bulk float buffer NaN/Inf scanning (`numpy` or stdlib `array`), modeling assertions (`min_nonzero_axes`, `require_normals`, `unit_normals`, `require_uvs`, `uv_nonzero_bounds`, `no_degenerate_primitives`), and `profile_network`. |
| **HDA Engineering** | Full lifecycle: `inspect_hda`, `create_hda_from_subnet`, `configure_hda_interface`, `update_hda_definition` (atomic backup/rollback), and `verify_hda_portability`. |
| **Visual Intelligence** | Pure-Python PNG diffing (`compare_renders`: MAE, RMSE, PSNR, SSIM, silhouette IoU + heatmap), labeled `render_contact_sheet`, and `render_turntable`. |
| **MCP Protocol Hygiene** | Wire-level `isError: true` on structured error envelopes, `ToolsetRegistry` with safety hints, `tool_search` meta-tools, 6 live MCP Resources, 4 MCP Prompts, and 4 `SKILL.md` guides. |

OPUS generative tools are preserved and gated behind `HOUDINILENS_ENABLE_OPUS=1` or configured RapidAPI credentials in `urls.env` so default schemas stay clean.

## Documentation

- [Architecture & Competitive Benchmark (vs Blender 5.3 MCP & UE 5.9 MCP)](docs/ARCHITECTURE_v2.md)
- [v2.0 Usage Guide](docs/USAGE_v2.0.md)
- [Legacy v1.1 Usage Guide](docs/USAGE_v1.1.md)

## Development & Tests

```bash
.venv/bin/python -m pytest -v
.venv/bin/python houdinilens_cli.py doctor --json
```

HoudiniLens ships standalone pure-Python unit & integration tests (including live loopback TCP + MCP wire protocol tests) that run without Houdini, plus `tests/houdini_*_smoke.py` scripts for real `hython` verification.

## Security

HoudiniLens binds strictly to loopback (`127.0.0.1` / `localhost`). Arbitrary Python execution (`execute_houdini_code`) is exposed to local clients that can reach the port. Keep it loopback-only and disable autostart on untrusted machines.

## Credits and License

Derived from [capoomgit/houdini-mcp](https://github.com/capoomgit/houdini-mcp). Released under the [MIT License](LICENSE).
