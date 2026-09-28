**HoudiniLens: assessment and proposed agent interface roadmap**

Assessment date: September 28, 2026. Repository baseline: `9656c47` (v1.0.0). Priority: procedural modeling, environments, and Houdini Digital Assets.

**Verdict**

HoudiniLens is a useful foundation for supervised collaboration. It already exposes much more than arbitrary Python execution: focused scene inspection, installed-node discovery, typed edits, undo groups, geometry assertions, native image responses, and a job status service. Keep that foundation.

It is not yet a dependable interface for sustained, complex agent builds. Its main weakness is the gap between individual tool success and a known, correct scene state. Partial edits, ambiguous timeouts, repeated cooking, incomplete validation, and missing change tracking make an agent spend effort recovering its understanding of the scene. These issues directly affect speed and output quality.

The next major version should make **a scoped, recoverable graph change with evidence** the unit of work. An agent should be able to inspect a relevant branch, apply a coherent change, verify it, compare the result, and recover without losing your work. Adding more node wrappers alone will not achieve that.

“SOTA” here is a proposed engineering target, not a demonstrated competitive ranking. There is no comparative evaluation in this review proving superiority to other Houdini integrations.

**What was actually checked**

- Read the bridge, in-process server, render helpers, contracts, startup code, README, and tests; obtained independent reliability and interface reviews.
- Ran all 16 existing unit tests successfully. The initial socket test was blocked by the execution sandbox; it passed with local loopback access.
- Queried the running Houdini session: **22.0.429, Python 3.13.10, macOS**. Scene inventory reported **78,009 nodes**. The active plaza network had 23 direct children. Whole-scene node counts include nested contents and are not a measurement of active-network complexity.
- Confirmed context and paginated network inspection work in that session.
- Confirmed a live discovery bug: a Transform SOP’s Translate components were returned as three entries named `t`; direct HOM inspection identified `tx`, `ty`, and `tz`.
- A direct 960×540 viewport capture returned `houdini_timeout`. A subsequent queued 640×360 capture completed and returned a usable native image. Resolution, cache state, and execution route differed; this does not isolate the timeout’s cause or establish capture latency statistics. The session remained responsive afterward.
- Mocked failure reproductions confirmed partial parameter mutation, an incomplete numeric scan returning `passed: true`, and failure to parse coalesced JSON requests.
- Consulted current official SideFX documentation. No intentional node, parameter, HDA-definition, or saved-HIP edits were made. Capture probes generated temporary images and a job record. At the time of this baseline assessment, the report was the only repository change.

**Capability assessment**

| Area | Assessment today | Meaning for collaboration |
| --- | --- | --- |
| Local inspection | Useful | I can orient around your selection and network without loading another HIP. |
| Discovery | Good foundation, important correctness gaps | Runtime schemas reduce guessing, but tuple/component identities and richer parameter types need repair. |
| Small SOP edits | Useful under supervision | Simple edits are accessible and usually undoable. |
| Larger graph construction | Inefficient and fragile | Per-node/per-wire calls, intermediate cooking, and partial failure complicate builds. |
| Geometry validation | Useful preliminary checks | Counts, bounds, attributes, groups, and NaN checks do not establish overall procedural or visual correctness. |
| Visual feedback | Functional, inconsistent execution | Queued capture worked live; synchronous capture timed out; generated render rigs need better isolation. |
| Human–agent co-editing | Weak | No revision preconditions, stable handles, edit conflict detection, or precise pane targeting. |
| HDA development | Mostly an escape-hatch workflow | Assets can be listed; creating, versioning, testing, and packaging them lack dedicated contracts. |
| H22 support | Partially observed | The bridge and selected inspections/capture work on one H22 build; broader compatibility is unverified. |
| Reliability evidence | Early | Passing unit tests are useful, but most HOM behavior and rendering are mocked. |

**Problems to address first**

1. **A failed edit can leave changes behind.** `set_parameters` checks that names exist, then assigns values sequentially. If a later value is invalid or a parameter is locked, earlier changes remain. Creation and modification have similar exception paths. One mocked reproduction returned an error while the first parameter retained its new value. [Parameter mutation](https://github.com/Kyozon/HoudiniLens/blob/9656c47/server.py#L1517), [creation](https://github.com/Kyozon/HoudiniLens/blob/9656c47/server.py#L1399), [modification](https://github.com/Kyozon/HoudiniLens/blob/9656c47/server.py#L1454).

2. **Timeouts leave mutation outcomes ambiguous.** The bridge uses a 10-second response deadline and marks timeout errors retryable. Requests have no operation identity or completion ledger. An edit can finish changing the scene and then spend too long cooking or returning its result. Retrying creation can duplicate effects. Report `outcome_unknown` and reconcile by operation ID instead of suggesting an unqualified retry. [Transport](https://github.com/Kyozon/HoudiniLens/blob/9656c47/houdini_mcp_server.py#L457).

3. **Small edits can cause unnecessary intermediate cooks.** `_cook_diagnostics` calls `node.cook()` even with `force=False`. Creation, parameter changes, modification, and connections call it individually. `force=False` permits a necessary cook; it does not mean cached inspection. Control cooking across a whole patch and explicitly validate the selected outputs afterward. [Cook diagnostics](https://github.com/Kyozon/HoudiniLens/blob/9656c47/server.py#L1019), [edit results](https://github.com/Kyozon/HoudiniLens/blob/9656c47/server.py#L1543).

4. **Discovery can give me names the editing API cannot use.** Live parameter discovery reports the template’s tuple name for each component. Return component name, tuple name, component index, and explicit value representation; provide tuple operations. Extend this contract to menus, ramps, multiparms, expressions, references, and buttons. [Parameter snapshots](https://github.com/Kyozon/HoudiniLens/blob/9656c47/server.py#L584), [live listing](https://github.com/Kyozon/HoudiniLens/blob/9656c47/server.py#L746).

5. **A partial check can look like full validation.** Numeric scans stop at a budget but can still return `passed: true`; `validate_node` accepts that result for `no_invalid_numbers`. Use `pass`, `fail`, and `inconclusive`, with scope and coverage. A planar surface should also not fail a generic quality check merely because one bounding-box dimension is zero. [Numeric scan](https://github.com/Kyozon/HoudiniLens/blob/9656c47/server.py#L1085), [validation](https://github.com/Kyozon/HoudiniLens/blob/9656c47/server.py#L1323).

6. **The transport assumes a single sequential conversation.** It parses a complete buffer as one JSON document, has no framing or IDs, and sends replies on a nonblocking socket without retaining an unsent remainder. Coalesced commands cannot be parsed correctly; large payloads need backpressure handling. Each listener effectively services one persistent client at a time. Keep scene writes serialized, but use a broker that can serve multiple clients and independent status requests. [Command listener](https://github.com/Kyozon/HoudiniLens/blob/9656c47/server.py#L187), [status listener](https://github.com/Kyozon/HoudiniLens/blob/9656c47/server.py#L126).

7. **Queued work still occupies Houdini’s main thread.** The status channel is a worthwhile feature, but jobs execute synchronously from the Qt callback, report coarse progress, and cannot cancel after starting. Cooking and validation are not in the job allowlist. Add phases and cancellation capabilities; route costly checks and captures through jobs. Use separate workers for appropriate filesystem/network work and isolated experiments, keeping live HOM edits on the main thread. [Job execution](https://github.com/Kyozon/HoudiniLens/blob/9656c47/server.py#L371).

8. **Visual review needs stronger ownership and provenance.** Render helpers destroy existing reserved camera/ROP names, have Windows output defaults, and frame all displayed objects rather than a requested asset. Quad-view metadata parses the wrong filename segment. Use uniquely owned temporary resources, cleanup/restoration, exact targets, explicit view labels, and revision metadata. [Render rig](https://github.com/Kyozon/HoudiniLens/blob/9656c47/HoudiniMCPRender.py#L99), [render setup](https://github.com/Kyozon/HoudiniLens/blob/9656c47/HoudiniMCPRender.py#L341), [view labels](https://github.com/Kyozon/HoudiniLens/blob/9656c47/server.py#L2171).

Large-scene efficiency also needs work. `get_scene_info` walks all descendants just to count them. Numeric budgets do not bound all geometry work: counts and group summaries can materialize or enumerate entire collections. Default to scoped, cached metadata; make whole-scene traversal and full geometry scans explicit. [Scene inventory](https://github.com/Kyozon/HoudiniLens/blob/9656c47/server.py#L1365), [geometry summary](https://github.com/Kyozon/HoudiniLens/blob/9656c47/server.py#L1143).

**The proposed collaboration loop**

```mermaid
flowchart LR
    A[Inspect relevant branch] --> B[Discover missing schemas]
    B --> C[Preflight graph patch]
    C --> D[Apply with recovery record]
    D --> E[Cook selected outputs]
    E --> F[Validate and capture]
    F --> G[Compare and refine]
    G --> C
    D --> H[Reconcile or recover]
    E --> H
```

Keep MCP as the client interface. Behind it, separate session/capability management, graph inspection, the mutation executor, jobs, and validation/preview adapters. Refactor incrementally; the existing tools can remain as compatibility wrappers.

The central new operation should be `apply_graph_patch`. It should accept an explicit scope, expected revision, idempotency key, temporary aliases for new nodes, typed operations, output nodes, and optional postconditions. It should return actual resolved paths, a compact change list, operation ID, resulting revision, recovery information, and validation/job handles.

A conceptual request could express: “Within the plaza asset, create a mask wrangle and a blend stage, wire them between these existing endpoints, set the mask expression, preserve these attributes, and validate this output.” The server should preflight the whole operation and avoid cooking each incomplete intermediate graph. Type names and parameter names must come from the installed runtime’s discovery results.

Start with a narrow operation set whose recovery is tested: create, scalar/tuple parameter edits, connect/disconnect, rename, flags, and comments. Handle destructive deletion and HDA-definition changes only once their restoration behavior is proven. Callback-triggering operations and external file writes need explicit side-effect handling. Arbitrary Python cannot inherit a blanket atomicity guarantee.

Houdini’s undo groups record multiple changes as one undo action; they do not supply documented automatic exception rollback. Use tested inverse operations or snapshots and report recovery outcomes honestly. Do not blindly undo the top history entry after unrelated user edits. [SideFX undo API](https://www.sidefx.com/docs/houdini/hom/hou/undos.html)

**Shared context that stays accurate**

Add `get_session_capabilities` with Houdini build, bridge/protocol version, Python/Qt, installed assets/Labs, license constraints, supported contexts, and verified renderer capabilities. Cache node schemas by version and asset-definition identity.

Add focused graph queries: upstream/downstream neighborhoods, changed parameters, expression/object-merge references, HDA boundaries, display/output endpoints, comments, and selected components. In your large scene, the useful question is often “what controls this wall’s damage?” rather than “list every node.” Wire traversal alone will miss parameter references and asset boundaries.

Return a session epoch, graph revision, and session-scoped node handle alongside the human-readable path. Renaming should not invalidate every reference. Detect changes using node and HIP lifecycle events, invalidate caches conservatively, and reject stale writes when relevant preconditions no longer hold. Houdini session IDs do not provide durable identity across restart; file reload and session restart must invalidate handles. [Node identity](https://www.sidefx.com/docs/houdini/hom/hou/Node.html), [node callbacks](https://www.sidefx.com/docs/houdini/hom/hou/OpNode.html), [HIP events](https://www.sidefx.com/docs/houdini/hom/hou/hipFile.html)

Allow multiple agents to inspect snapshots and propose patches; let one coordinator serialize live mutations. Parallel experiments belong in isolated branches or worker scenes. Add session authentication and declared read/write scopes to the existing loopback service, whose arbitrary-code capability is currently available to any local process that connects.

**Tools that matter most for modeling, environments, and HDAs**

| Capability | Concrete value |
| --- | --- |
| VEX editing with diagnostics | Read source, apply a diff, compile/cook a controlled output, report line errors and affected attributes. Preserve source as reviewable text. |
| Rich parameters | Reliably edit vectors, ramps, multiparms, menu tokens, expressions, and references without falling back to arbitrary scripts. |
| Geometry contracts | Verify attribute class/type/tuple size, group cardinality, connectivity, degenerates, normals, UV coverage, packed-instance transforms, and named outputs. Choose checks appropriate to curves, surfaces, volumes, or packed geometry. |
| Targeted previews | Compare fixed views of one asset, wireframe, normals, UVs, groups, and mask overlays. Include frame, camera, color transform, target, and revision. |
| Controlled variants | Sweep seeds and selected parameters on an isolated asset; produce a contact sheet plus quality/cook-cost measurements, then apply the chosen configuration. |
| HDA authoring lifecycle | Inspect definition/interface/dependencies; promote parameters; configure inputs/outputs; create a namespaced version in a development library; document it; instantiate and test it. |
| HDA portability checks | Reopen in a fresh process, resolve dependencies, test defaults and boundary values, and confirm required outputs without relying on the original session. |
| Reusable procedural recipes | Reuse successful damage, masonry, scattering, instancing, terrain, and UV patterns with known parameter and geometry contracts. |
| Performance comparison | Identify expensive cooks and memory costs before and after a change; retain a fast interactive preview mode and full-quality output mode. |

HDA file writes and library publication should be explicit operations with exact destinations and version policy. An asset that looks correct once but breaks after a parameter change or reload is not a completed procedural deliverable. HOM exposes HDA definitions, while `hou.data` provides recipe facilities worth evaluating before inventing a new scene serializer. Validate round-trip fidelity for the supported subset. [HDA definitions](https://www.sidefx.com/docs/houdini/hom/hou/HDADefinition.html), [recipe APIs](https://www.sidefx.com/docs/houdini/hom/hou/data.html)

For example, “give this temple more weathering while preserving the doorway silhouette” should lead to a scoped inspection, an explicit mask and preservation contract, a recoverable patch, comparisons from fixed cameras, and a tested set of exposed HDA controls. Visual approval still belongs to us: machine checks can establish constraints and catch regressions, but they cannot prove artistic quality by themselves.

**Specific Houdini 22 direction**

Use the installed runtime as the source of truth. Your session already runs H22; this is a compatibility and product-quality project, not a speculative future port.

SideFX removed the OpenGL renderer in H22, but the `opengl` ROP remains and now uses Vulkan. It is deprecated in favor of the Flipbook ROP. Its presence in your runtime therefore does not prove an old OpenGL implementation is still active, and it does not imply Lens rendering is broken. Migrate generated previews toward the supported Flipbook path and test actual capture/render output on your macOS configuration. [H22 viewport changes](https://www.sidefx.com/docs/houdini/news/22/viewport.html), [deprecated OpenGL ROP](https://www.sidefx.com/docs/houdini/nodes/out/opengl.html), [Flipbook ROP](https://www.sidefx.com/docs/houdini/nodes/out/flipbook.html)

Keep SOP/OBJ and HDA development first. Add Solaris/USD and MaterialX adapters when environment assembly/export needs them. COP and APEX graphs require context-specific contracts; an abstraction that assumes every graph node exposes SOP geometry and ordinary OP parameters will not generalize correctly. [H22 scripting changes](https://www.sidefx.com/docs/houdini/news/22/vex.html), [LOP inspection](https://www.sidefx.com/docs/houdini/hom/hou/LopNode.html)

For expensive variations, evaluate PDG or isolated `hython` workers with a dependency-complete snapshot. They entail startup, license, and data-transfer costs and should not replace fast live iteration. Cancellation must state whether it is queued-only, cooperative, or process-level. `hou.InterruptableOperation` requires cooperation/progress checks; it does not make arbitrary Python safely interruptible. [PDG execution](https://www.sidefx.com/docs/houdini/tops/pdg/GraphContext.html), [PDG event threading](https://www.sidefx.com/docs/houdini/tops/events.html), [interruptible operations](https://www.sidefx.com/docs/houdini/hom/hou/InterruptableOperation.html)

Measure actual cooking and memory through Houdini’s performance monitor when diagnosing costly assets. [Performance monitor API](https://www.sidefx.com/docs/houdini/hom/hou/perfMon.html)

**Recommended implementation order and acceptance gates**

| Stage | Deliverable | Acceptance evidence |
| --- | --- | --- |
| 1. Correctness and observability | Fix parameter identity; framed transport and operation ledger; honest validation coverage; capability handshake; explicit cached inspection; regression fixtures. | Component names round-trip; fragmented/coalesced/large messages work; disconnected responses can be reconciled; incomplete scans never certify complete geometry. |
| 2. Efficient graph changes | A small typed patch executor, preflight, revision checks, tested recovery, controlled cooking, job-based validation and capture. | Build a representative 20–50-node asset; validate final outputs; repeat the same idempotency key without duplication; inject a failure midway; preserve unrelated artist edits. |
| 3. Modeling and HDA workflow | Rich parameters, VEX diagnostics, geometry contracts, targeted comparison previews, development HDA packaging and reload tests. | Build and refine a ruin asset, sweep seeds, create a reusable HDA, load it in a fresh session, and verify its exposed controls and dependencies. |
| 4. Production scale | Incremental graph context, multi-client broker, event invalidation, performance analysis, isolated variants, recipe library. | Repeat tasks in a small fixture and a representative large project; quantify latency, context size, recovery, and retained interactive responsiveness. |

Each stage should produce an immediately useful release. Integrate the user-visible controls into a small Houdini panel showing the selected scope, pending/applied change, job phase, preview, and recoverable action. Routine low-impact edits inside an agreed scope should flow without repeated approval; review should focus on substantive changes and external publication.

A practical first vertical slice is: **inspect a selected SOP branch → apply a typed patch → run one explicit output validation → return a queued viewport image → reconcile/recover by operation ID**. This exercises the central architecture before expanding the tool catalog.

Keep optional OPUS code isolated from the core interface. The next investment should go to reliable native procedural authoring. A broad simulation, Solaris, or APEX expansion can follow the modeling/HDA foundation.

**How to prove the improvements worked**

Create a reproducible task suite: build a parameterized masonry module; add controlled erosion; scatter packed variants while preserving masks; repair a broken attribute chain; package and reopen an HDA; handle a simultaneous artist edit; recover from a failed patch; resume after a lost response. Include seeded failures and representative production-scale context.

Compare the current Lens, the improved Lens, and a direct HOM-script baseline using the same model, task specification, assets, and allowed time. Repeat runs; hold out some assets. Track completion rate, human corrections, tool calls, payload/tokens, wall time, cook count/time, memory, recovery correctness, unintended changes, and HDA reproducibility. Separate bridge overhead, model latency, and Houdini cook cost.

Proposed initial gates, not measured claims: no duplicate effects on retry; no silent partial changes for the supported patch subset; complete recovery on the injected supported failures; explicit inconclusive results for incomplete checks; materially fewer tool calls on graph builds; and faster median completion without lower visual or procedural quality. Set numerical speed targets after recording a baseline.

This assessment supports investing in HoudiniLens. The highest-return work is a reliable graph-editing and verification core, followed by a first-class HDA workflow. That is what would let an agent contribute useful procedural reasoning while HoudiniLens carries the state, execution, and recovery details consistently.
