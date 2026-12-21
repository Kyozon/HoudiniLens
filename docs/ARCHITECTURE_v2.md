# HoudiniLens v2.0 Architecture

## Competitive Position (Dec 2026)

| Dimension | HoudiniLens v2.0 | Blender 5.3 MCP (Lab `1.0.3` / Comm `2.3.1`) | Unreal Engine 5.9 MCP | Houdini 22 Peers (Apex MCP / `nscr`) |
| --- | --- | --- | --- | --- |
| **Transactional Safety** | Optimistic revisions (`direct_children` & `recursive`), idempotency ledger, inverse rollback journal incl. `delete`, ramps, multiparms, named ports. | Raw `bpy` execution; no revisions or rollback. | Game-thread serialized toolsets + editor transactions. | Single undo-step `hou_python`; Apex syntax validation. |
| **Command Latency** | `<2ms` event-driven `QSocketNotifier` (GUI) and `selectors` (headless workers); non-blocking off-thread `husk` subprocesses with OS cancellation. | `8.6ms–48ms` warm calls; `83ms` viewport capture. | Embedded Streamable HTTP (`127.0.0.1:8000/mcp`). | Multi-session GUI + `hython` routing. |
| **Hardware Utilization** | `houdinilens_hardware` auto-budgets CPU/RAM workers, threads/worker, OpenCL, and Karma XPU (`engine='auto'`); bulk float buffer NaN/Inf scanning. | Multi-GPU Cycles + DLSS viewport. | Insights/CSV/GPU Performance toolsets. | Emerging H22 Karma XPU/Vulkan/Copernicus. |
| **Schema & Token Efficiency** | `full` / `compact` / `tool_search` modes (`list_toolsets`, `describe_tools`, `call_toolset_tool`), `compact_text` summaries, OPUS gating. | 10 compact tools (Comm) / 26 JSON tools (Lab). | Tool Search meta-tools + `readOnlyHint` + Resources. | 11 tools with `summary`/`standard`/`full` tiers. |
| **Docs, Auditing & Skills** | `search_houdini_docs` (curated + `hou` + `$HFS` help ZIPs), `trace_dependencies`, `audit_scene`, 6 Resources, 4 Prompts, 4 `SKILL.md` guides. | API/manual docs search + `.blend` audits (Lab). | Project `SKILL.md` registry + Server Instructions. | Curated Apex docs; `hou_docs` + `SKILL.md`. |
| **Lifecycle & Onboarding** | `houdinilens install-package --autostart` (zero-clobber), `generate-config` (7 clients), `doctor`, `sessions`, atomic hot-reload continuity. | Preference toggle. | Built-in auto-start + `GenerateClientConfig`. | `bridge install --autostart`. |

## Hybrid Dual-Engine Architecture

```mermaid
flowchart LR
    Agent["MCP Client"] -->|stdio JSON-RPC| Bridge["houdini_mcp_server.py"]
    Bridge -->|"wire isError / ToolsetRegistry"| Router{"Session Router"}
    Router -->|"Interactive edits / viewport"| GUI["Live Houdini GUI (server.py)"]
    GUI -->|"QSocketNotifier (<2ms)"| MainThread["HOM Main Thread"]
    GUI -->|"Off-thread Popen + cancel"| Subproc["BackgroundSubprocessRunner (husk / hoiiotool)"]
    Router -->|"Heavy sweeps / clean-room HDA"| Pool["HythonWorkerPool"]
    Pool -->|"selectors loop (no Qt)"| W1["Warm Worker 1"]
    Pool -->|"selectors loop (no Qt)"| W2["Warm Worker N"]
    Registry["SessionRegistry (~/.houdinilens/sessions)"] --- GUI
    Registry --- W1
    Registry --- W2
```

## Module Map

- `houdinilens_hardware.py` — CPU/RAM/GPU/OpenCL/binary probing and conservative worker/Karma XPU budgeting.
- `houdinilens_sessions.py` — Atomic file-backed session registry with cross-platform PID liveness and priority sorting (`gui` > `headless_primary` > `headless_worker`).
- `houdinilens_workers.py` — `BackgroundSubprocessRunner`, Qt-free `HeadlessServerRunner`, and `HythonWorkerPool` (including parallel `sweep_variants`).
- `houdinilens_tool_models.py` / `houdinilens_graph.py` — Graph Patch Kernel v2 with nested subnets, expressions, ramps, multiparms, named ports, journaled delete, colors, network boxes, and sticky notes.
- `houdinilens_code.py` — VEX/OpenCL/Python/APEX authoring with `search_replace`, `ch*()` auto-spare creation, line diagnostics, and attribute diffs.
- `houdinilens_index.py` — Multi-tier `inspect_network`, batched `inspect_nodes`, cross-network `trace_dependencies`, and `audit_scene`.
- `houdinilens_docs.py` — Offline curated H21/H22 cards, live `hou` introspection, and `$HFS/houdini/help/*.zip` search.
- `houdinilens_hda.py` — Full HDA lifecycle: inspect, copy-package, `configure_hda_interface`, `update_hda_definition`, and `audit_hda_portability`.
- `houdinilens_vision.py` — Zero-dependency pure-Python PNG I/O, framing checks, MAE/RMSE/PSNR/SSIM/IoU diff heatmaps, and contact-sheet composition.
- `houdinilens_profiler.py` — `hou.perfMon` cook profiling with wall-clock + `cookCount()` fallback and optimization hints.
- `houdinilens_cli.py` — `doctor`, `install-package`, `generate-config`, and `sessions` CLI.
- `server.py` — In-process server (v2.0.0, protocol 3) unifying all mixins, `QSocketNotifier`, vectorized `_numeric_integrity`, dynamic `get_session_capabilities`, and async `husk` jobs.
- `houdini_mcp_server.py` — Stdio MCP bridge with `ToolsetRegistry`, `HOUDINILENS_TOOL_MODE`, wire `isError: true`, Resources, Prompts, and worker pool integration.
