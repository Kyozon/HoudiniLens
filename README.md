# HoudiniLens v3.2

HoudiniLens **v3.2.0** (protocol version **6**) is a **pure live-GUI-latching** [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) interface for SideFX Houdini. It latches exclusively onto the artist's running interactive Houdini GUI window (dropping headless `hython` daemons to eliminate split-brain `.hip` conflicts), while keeping all 6 v3.0 pillars and the Pass 9I production upgrades — see [ARCHITECTURE_v3.md](docs/ARCHITECTURE_v3.md), [USAGE_v3.0.md](docs/USAGE_v3.0.md), and [AGENT_PLAYBOOK_v3.0.md](docs/AGENT_PLAYBOOK_v3.0.md).

```text
MCP Client (Claude / Codex / Cursor / Gemini / Antigravity)
        │  stdio · SSE · Streamable HTTP (POST /mcp · GET /events · GET /health)
        ▼
houdini_mcp_server.py (Registry-First Auto-Latch · 114 Tools / 27 Compact · 9 Resources · 7 Prompts)
   ├──▶ Shared-Memory IPC & Pure-Python Multi-Channel OpenEXR v2 (UINT/HALF/FLOAT + ZIPS/ZIP)
   ├──▶ Live Houdini GUI Only (QSocketNotifier + hou.isUIAvailable() + auto-port-stepping 9877/9879/...)
   │       ├── Live hou.hipFile Sync & Non-Clobbering manage_scene(action="load")
   │       ├── In-Process sweep_variants (parameter snapshot/restore, blocks hip_file reloads)
   │       ├── Subgraph Fork / Benchmark / Undo-Fused Merge (.cpio + JSON deltas)
   │       ├── Reality-to-USD Metrology (Embree/hou C++/NumPy BVH, GeomSubset, Karma/GGX AOVs, BBoxCache)
   │       ├── Modern H22 (OpenUSD-validated .usda overlays, MaterialX inspector, Copernicus, APEX, TOPs)
   │       ├── 4D Temporal (walk cameras, strided sim blowup guardrails, motion strips)
   │       └── Local HDA & Procedural Recipe Catalog (8 built-in + studio JSON recipes)
   ├──▶ Off-Thread Cancellable Render Subprocesses (husk / hoiiotool — never open .hip files)
   └──▶ Pluggable Persistent CV Worker (MLX SAM 3.1 / DINOv2 / OCR + PNG/sidecar/video provenance)
```

## Quick Start

### 1. Install dependencies & inspect hardware

```bash
git clone https://github.com/Kyozon/HoudiniLens.git
cd HoudiniLens
uv sync --frozen
uv run python houdinilens_cli.py doctor
```

### 2. Zero-clobber Houdini GUI autostart package

Instead of editing your own `scripts/pythonrc.py`, install a self-contained Houdini package manifest (`--autostart` is enabled by default in v3.2.0; pass `--no-autostart` to opt out):

```bash
uv run python houdinilens_cli.py install-package --houdini-version 22.0
```

You can also launch or hot-reload interactively inside your open Houdini GUI window from a shelf tool:

```python
import runpy
runpy.run_path(r"/path/to/HoudiniLens/start_houdinilens_in_houdini.py")
```

### 3. Generate MCP client configuration

Default port `9877` is intentionally omitted from generated client configs so the MCP bridge auto-latches via `~/.houdinilens/sessions` even when multiple Houdini GUI windows auto-step to `9879`, `9881`, etc.

```bash
uv run python houdinilens_cli.py generate-config --client claude-code --tool-mode compact
# Supported clients: claude-code, claude-desktop, cursor, codex, vscode, gemini, antigravity
# Supported modes:   full (108 non-OPUS / 114 total), compact (27 core tools), tool_search (4 meta-tools)
```

## Key Capabilities (v3.2.0)

| Area | Highlights |
| --- | --- |
| **Execution Topology** | Pure live-GUI latching (`QSocketNotifier`, `hou.isUIAvailable()` enforced) + off-thread cancellable `husk`/`hoiiotool` render subprocesses (headless `hython` daemons removed). |
| **Auto-Port & Multi-Window Routing** | Auto-steps port pairs (`9877`, `9879`, ...) on conflict, syncs open `.hip` paths via `hou.hipFile` event callbacks, prunes legacy non-GUI entries, and latches via `select_session(hip_file=...)`. |
| **Safe Scene Persistence** | `manage_scene(action="load")` latches without clobbering when the requested `.hip` is already open in the GUI (`force_reload=True` overrides); `save`/`save_incremental` report `saved_in_live_gui: true`. |
| **In-Process Sweeps** | `sweep_variants` runs sequentially inside the live GUI (`concurrency_used: 1`), blocks `hip_file` reloads, snapshots & restores touched parameters in `finally:`, and returns PNG contact sheets. |
| **Hardware Awareness** | `get_hardware_profile` detects CPU, RAM, GPUs, OpenCL, and Houdini binaries to select Karma `xpu`/`cpu` and `recommended_bg_render_threads` while reserving GUI headroom. |
| **Graph Patch Kernel v2 & Co-Edit** | `hou.undos.group` native `Ctrl+Z`, live UI event tracking, subgraph fork/benchmark/merge, nested subnets, expressions, ramps, multiparms, and journaled rollback. |
| **Reality-to-USD & Solaris** | Hierarchical `pxr.Sdf`-validated `.usda` overlays, `UsdGeom.Subset` + instance-proxy picking, `inspect_material_network`, Karma `husk` multi-AOV fusion + GGX fallback, and 4-tier Embree/C++/`numpy` raycasting. |
| **MCP Protocol Hygiene** | Wire-level `isError: true` on structured error envelopes, `ToolsetRegistry`, `tool_search` meta-tools, 9 MCP Resources, 7 MCP Prompts, and 7 `SKILL.md` guides. |

OPUS generative tools are preserved and gated behind `HOUDINILENS_ENABLE_OPUS=1` or configured RapidAPI credentials in `urls.env` so default schemas stay clean.

## Documentation

- [v3.2.0 Architecture](docs/ARCHITECTURE_v3.md)
- [v3.2.0 Usage Guide](docs/USAGE_v3.0.md)
- [v3.2.0 Agent Operating Playbook](docs/AGENT_PLAYBOOK_v3.0.md)
- [Legacy v2.0 Benchmark](docs/ARCHITECTURE_v2.md) · [Legacy v1.1 Usage Guide](docs/USAGE_v1.1.md)

## Development & Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
uv run --with pytest --with numpy --with usd-core --with embreex python -m pytest tests -v
.venv/bin/python houdinilens_cli.py doctor --json
```

HoudiniLens ships standalone pure-Python unit & integration tests (including live loopback TCP + MCP wire protocol tests) that run without Houdini, plus `tests/houdini_*_smoke.py` scripts (which opt into non-UI testing explicitly via `HOUDINILENS_ALLOW_NON_UI_TEST=1`).

## Security

HoudiniLens binds strictly to loopback (`127.0.0.1` / `localhost`). Arbitrary Python execution (`execute_houdini_code`) is exposed to local clients that can reach the port. Keep it loopback-only and pass `--no-autostart` to `install-package` on untrusted machines.

## Credits and License

Derived from [capoomgit/houdini-mcp](https://github.com/capoomgit/houdini-mcp). Released under the [MIT License](LICENSE).
