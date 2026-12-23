# HoudiniLens v3.2.1

HoudiniLens **v3.2.1** (protocol version **6**) is a **pure live-GUI-latching** [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) server for SideFX Houdini. Run `uv run houdinilens serve` once as a standalone local server — it automatically installs Houdini's post-UI `uiready.py` autostart package, passively watches for any live interactive Houdini GUI window (auto-latching and re-latching across opens/restarts), and serves MCP over Streamable HTTP with **zero Python Shell scripts and zero agent desktop takeover**. See [ARCHITECTURE_v3.md](docs/ARCHITECTURE_v3.md), [USAGE_v3.0.md](docs/USAGE_v3.0.md), and [AGENT_PLAYBOOK_v3.0.md](docs/AGENT_PLAYBOOK_v3.0.md).

```text
MCP Client (Claude / Codex / Cursor / Gemini / Antigravity)
        │  Streamable HTTP (http://127.0.0.1:8765/mcp · /events · /health) · SSE · stdio
        ▼
houdinilens serve  ──▶  houdini_mcp_server.py (2s Auto-Latch Watcher · Port Recovery · Read Retry)
   ├──▶ Shared-Memory IPC & Pure-Python Multi-Channel OpenEXR v2 (UINT/HALF/FLOAT + ZIPS/ZIP)
   ├──▶ Live Houdini GUI Only (pythonX.Ylibs/uiready.py autostart + _ACTIVE_SERVER singleton + QSocketNotifier)
   │       ├── Auto-Port-Stepping (9877/9879/...) & Live hou.hipFile Sync (File->Open safe)
   │       ├── Non-Clobbering manage_scene(action="load") & In-Process sweep_variants
   │       ├── Subgraph Fork / Benchmark / Undo-Fused Merge (.cpio + JSON deltas)
   │       ├── Reality-to-USD Metrology (Embree/hou C++/NumPy BVH, GeomSubset, Karma/GGX AOVs, BBoxCache)
   │       ├── Modern H22 (OpenUSD-validated .usda overlays, MaterialX inspector, Copernicus, APEX, TOPs)
   │       ├── 4D Temporal (walk cameras, strided sim blowup guardrails, motion strips)
   │       └── Local HDA & Procedural Recipe Catalog (8 built-in + studio JSON recipes)
   ├──▶ Off-Thread Cancellable Render Subprocesses (husk / hoiiotool — never open .hip files)
   └──▶ Pluggable Persistent CV Worker (MLX SAM 3.1 / DINOv2 / OCR + PNG/sidecar/video provenance)
```

## Quick Start (Zero-Touch Standalone Server)

### 1. Install dependencies

```bash
git clone https://github.com/Kyozon/HoudiniLens.git
cd HoudiniLens
uv sync --frozen
```

### 2. Start the standalone auto-latching HoudiniLens Server

```bash
uv run houdinilens serve
```

On startup, `houdinilens serve`:
1. Automatically discovers your Houdini user preference directories (`>= 19.5`) and installs a zero-clobber `packages/HoudiniLens.json` pointing to `houdini_package/` (`python3.13libs/uiready.py`, `python3.11libs/uiready.py`, `scripts/python/uiready.py`, plus an optional **HoudiniLens** shelf button).
2. Starts the local MCP server at `http://127.0.0.1:8765/mcp` (live status at `http://127.0.0.1:8765/health`).
3. Passively polls every 2 seconds (plus fallback scan of `9877, 9879, 9881, 9883`) to detect, latch, and re-latch onto any live interactive Houdini GUI window — whether you open Houdini before or after launching `houdinilens serve`.

Restart Houdini once after the first install so its `uiready.py` hook loads automatically on every launch thereafter.

*(Optional manual install without starting the server: `uv run houdinilens install-package --houdini-version auto` — pass `--no-autostart` to opt out.)*

### 3. Connect your MCP client

```bash
uv run houdinilens generate-config --client claude-code --transport streamable-http --http-port 8765
# Supported clients: claude-code, claude-desktop, cursor, codex, vscode, gemini, antigravity
# Optional stdio mode: omit --transport streamable-http (auto-latches via ~/.houdinilens/sessions)
# Supported modes:   full (108 non-OPUS / 114 total), compact (27 core tools), tool_search (4 meta-tools)
```

## Key Capabilities (v3.2.1)

| Area | Highlights |
| --- | --- |
| **Standalone Auto-Latching** | `houdinilens serve` installs `uiready.py` autostart automatically, watches live GUI windows every 2s, recovers unregistered ports, exposes live latch status on `/health`, and retries non-mutating reads once after reconnects. |
| **Execution Topology** | Pure live-GUI latching (`QSocketNotifier`, `hou.isUIAvailable()` enforced, process-lifetime `_ACTIVE_SERVER` singleton surviving `File -> Open`) + off-thread cancellable `husk`/`hoiiotool` render subprocesses (headless `hython` daemons removed). |
| **Auto-Port & Multi-Window Routing** | Auto-steps port pairs (`9877`, `9879`, ...) on conflict, syncs open `.hip` paths via `hou.hipFile` event callbacks, prunes legacy non-GUI entries, and latches via `select_session(hip_file=...)`. |
| **Safe Scene Persistence** | `manage_scene(action="load")` latches without clobbering when the requested `.hip` is already open in the GUI (`force_reload=True` overrides); `save`/`save_incremental` report `saved_in_live_gui: true`. |
| **In-Process Sweeps** | `sweep_variants` runs sequentially inside the live GUI (`concurrency_used: 1`), blocks `hip_file` reloads, snapshots & restores touched parameters in `finally:`, and returns PNG contact sheets. |
| **Hardware Awareness** | `get_hardware_profile` detects CPU, RAM, GPUs, OpenCL, and Houdini binaries to select Karma `xpu`/`cpu` and `recommended_bg_render_threads` while reserving GUI headroom. |
| **Graph Patch Kernel v2 & Co-Edit** | `hou.undos.group` native `Ctrl+Z`, live UI event tracking, subgraph fork/benchmark/merge, nested subnets, expressions, ramps, multiparms, and journaled rollback. |
| **Reality-to-USD & Solaris** | Hierarchical `pxr.Sdf`-validated `.usda` overlays, `UsdGeom.Subset` + instance-proxy picking, `inspect_material_network`, Karma `husk` multi-AOV fusion + GGX fallback, and 4-tier Embree/C++/`numpy` raycasting. |
| **MCP Protocol Hygiene** | Wire-level `isError: true` on structured error envelopes, `ToolsetRegistry`, `tool_search` meta-tools, 9 MCP Resources, 7 MCP Prompts, and 7 `SKILL.md` guides. |

OPUS generative tools are preserved and gated behind `HOUDINILENS_ENABLE_OPUS=1` or configured RapidAPI credentials in `urls.env` so default schemas stay clean.

## Documentation

- [v3.2.1 Architecture](docs/ARCHITECTURE_v3.md)
- [v3.2.1 Usage Guide](docs/USAGE_v3.0.md)
- [v3.2.1 Agent Operating Playbook](docs/AGENT_PLAYBOOK_v3.0.md)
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
