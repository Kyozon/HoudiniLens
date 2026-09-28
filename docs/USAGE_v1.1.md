**HoudiniLens 1.1: live collaboration workflow**

This release adds recoverable graph patches, bounded request reconciliation, accurate parameter components, explicit validation coverage, queued checks/captures, temporary preview rigs, and new-library HDA packaging.

Use `runpy.run_path("/absolute/path/HoudiniLens/start_houdinilens_in_houdini.py")` in the Houdini shelf to reload the in-process server. Finish or cancel queued jobs first. Reconnect the MCP server after a code upgrade so the client loads the new schemas. No HIP reopen is required.

**Build and verify a branch**

1. Call `get_session_capabilities`, then inspect the selected network and discover the exact node types/parameter names you need.
2. Call `get_graph_revision` on a small network such as `/obj/work_asset`. Keep the returned `revision` string.
3. Submit a patch using a new idempotency key. The following is an example; the scope must already exist and names must be unused:

```json
{
  "scope_path": "/obj/work_asset",
  "expected_revision": "<revision returned by get_graph_revision>",
  "idempotency_key": "work-asset-box-001",
  "operations": [
    {"op":"create","alias":"base","node_type":"box","name":"base","parameters":{"size":[2,3,4]}},
    {"op":"create","alias":"move","node_type":"xform","name":"move"},
    {"op":"set_parameters","target":"@move","values":{"t":[0,1,0]}},
    {"op":"connect","source":"@base","target":"@move","input_index":0},
    {"op":"set_comment","target":"@move","comment":"Raise the block above its base."}
  ]
}
```

4. Queue `start_houdini_job` with `operation="validate_node"` and parameters such as `{"path":"/obj/work_asset/move","expectations":{"no_errors":true,"require_geometry":true,"no_invalid_numbers":true}}`. Poll the job and inspect its result.
5. Call `capture_viewport_screenshot`, poll its job ID, and retrieve native image content with `get_job_result`. Use a targeted single/quad render when you need controlled views instead of the current viewport framing.

**Failure and retry semantics**

- Every graph patch has an operation ID. Failed patches report `preflight_failed`, `conflict`, `rolled_back`, or `partial` in the structured error details. `partial` requires inspection; it is never a successful edit.
- The revision fingerprints the scope and direct children, including parameter/channel state and wiring. A conflicting artist edit rejects the patch. It is not a deep dependency revision or a persistent scene identity.
- An idempotency key identifies the entire request, including its expected revision. An identical retry returns the recorded outcome. A changed request must use a new key. Expired keys are conservatively refused rather than reapplied.
- A transport error on a mutation returns `outcome_unknown`, a request ID, and `retryable=false`. Read `get_operation_status` before deciding what to do. Records are bounded and session-local; reconnecting the bridge or reloading it with the Houdini shelf script preserves retained outcomes. Fully restarting Houdini clears this in-memory history.
- Recovery is verified for the supported graph state. External side effects of Houdini callbacks and arbitrary Python are outside that guarantee. No automatic deletion or HDA-definition overwrite is included in the patch language.

**Supported patch operations**

Create, scalar/tuple parameter edits, connect/disconnect, rename, flags, comment, and network position. At most 200 operations per patch; targets must be direct children of the scope. Temporary node aliases start with `@`.

Animated parameters, channel references, ramps, multiparm structure edits, and button presses are deliberately rejected by this initial kernel. Existing expressions are preserved by refusal to overwrite them through this path. Use an explicitly scoped advanced operation only when its effects are understood; broader rich-parameter editing remains future work.

Preflight validates existing-node edits. Some new-node parameter validation happens when the node is instantiated; failures trigger recovery. `dry_run=true` therefore validates structure and existing targets, not every possible new-node cook or callback.

**Validation and performance**

Routine typed edits return cached diagnostics, avoiding an explicit cook after each small action. Cached diagnostics describe the last cooked state, not proof that the changed graph is valid. Use a queued cook/validation at the meaningful output.

Numeric validation returns `verdict` (`pass`, `fail`, or `inconclusive`), `passed` (`true`, `false`, or `null`), and scan coverage. A truncated clean scan is inconclusive. Attribute expectations can be names or records such as `{"name":"P","data_type":"Float","size":3}` under the appropriate attribute-class key.

`get_scene_info` skips the full descendant count unless `include_node_count=true`. Keep queries focused on the branch you are working on.

Jobs still execute live HOM work on Houdini's main thread. The status service remains available, but a long native cook can occupy the UI. Cancellation is supported while queued; running work is not forcibly interrupted. Running progress is indeterminate rather than a fabricated percentage.

**Package an HDA**

Call `create_hda_from_subnet` with a source subnet path, an absolute destination in an existing writable directory, and a namespaced versioned type such as `studio::masonry::1.0`. The destination must be a new `.hda` or `.otl` file. The operation packages a temporary copy, installs the resulting library, and preserves the source subnet. It refuses existing files and type collisions.

Use `inspect_hda` on an instance to examine its interface, definition, and external file references. Export does not automatically promote parameters, copy referenced files, or certify portability of all dependencies. Test the asset in a fresh process and review its controls before publishing it into a shared library.

**Upgrade limits**

On the tested macOS Houdini 22.0.429 installation, headless Flipbook ROP images were clipped, including a minimal native Houdini reproduction with no HoudiniLens code. Targeted camera previews therefore remain unverified on this build. Use queued live viewport capture for visual review. The render smoke test checks image framing and fails when it detects this defect; file creation alone is not a render pass.

This is the first usable implementation of the assessment's core workflow. Full event subscriptions, persistent cross-session operation journals, rich ramp/multiparm/expression authoring, automated HDA parameter promotion, variant scoring, and production performance benchmarks are not included. Rendering operator availability is reported separately from tested renderer support.
