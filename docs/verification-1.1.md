**HoudiniLens 1.1 verification — 28 September 2026**

The core upgrade is active in the existing Houdini 22.0.429 session (Python 3.13.10, Qt 6.8.3, bridge protocol 2). It is a first usable implementation of the assessment's core workflow, not a claim that the full roadmap is finished.

| Check | Result |
| --- | --- |
| Python unit suite | 61 tests passed |
| Isolated real-Houdini graph workflow | Passed: graph construction, tuple edits, duplicate suppression, rollback, artist-edit conflicts, geometry validation, and queued validation |
| Isolated HDA workflow | Passed: new-library export, inspection, instantiation, uninstall/reinstall, and geometry verification; source preserved |
| Isolated server reload | Passed: listener replacement, scene/selection/frame preservation, request and patch replay, completed-job retention, refusal during queued work |
| Live graph preflight | Passed with `dry_run=true`; no graph edits applied |
| Live queued viewport capture | Passed: native 640 × 360 image returned and visually checked |
| Live scene state | HIP remained clean; selected output, frame 2, top-level objects, and update mode preserved |
| Headless camera previews | **Failed framing check** on this macOS build; see below |

The headless Flipbook renderer produced clipped images even in a minimal reproduction using only native Houdini nodes. Camera transforms and output files alone were insufficient evidence of correctness. `tests/houdini_render_smoke.py` now checks the image foreground against its borders and reports the clipping rather than a false pass. Targeted camera previews remain unverified on this build; queued live viewport capture is the verified visual-review path. No production performance benchmark or Karma/Mantra certification is claimed.

The new code exposes 44 MCP tools, including HDA inspection and new-library packaging. An MCP client that connected before the final additions needs one reconnect/reset to refresh those schemas; Houdini and its HIP can remain open. The shelf reload preserves bounded, in-memory retry history and completed jobs, but a full Houdini restart does not.

See [the workflow guide](USAGE_v1.1.md) for supported graph edits, recovery boundaries, HDA packaging, and the remaining roadmap.
