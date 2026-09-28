"""Run with hython in a fresh process. Never opens or saves the artist's HIP."""

import json
from pathlib import Path
import sys
import uuid

import hou

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from HoudiniLens.server import HoudiniMCPServer


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    check(not hou.isUIAvailable(), "Run this smoke suite in a separate hython process")
    server = HoudiniMCPServer()
    scope = hou.node("/obj").createNode("geo", "houdinilens_smoke_" + uuid.uuid4().hex[:8])
    try:
        revision = server.get_graph_revision(scope.path())["revision"]
        operations = [
            {"op": "create", "alias": "base", "node_type": "box", "name": "base"},
            {"op": "set_parameters", "target": "@base", "values": {"size": [2.0, 3.0, 4.0]}},
            {"op": "create", "alias": "move", "node_type": "xform", "name": "move", "parameters": {"t": [1, 2, 3]}},
            {"op": "connect", "source": "@base", "target": "@move", "input_index": 0},
            {"op": "create", "alias": "output", "node_type": "null", "name": "OUT"},
            {"op": "connect", "source": "@move", "target": "@output"},
        ]
        built = server.apply_graph_patch(scope.path(), operations, revision, "smoke-build")
        check(built["state"] == "applied", "Graph creation failed: " + repr(built))
        check(isinstance(built["revision"], str), "Patch revision must be a token")
        replayed = server.apply_graph_patch(scope.path(), operations, revision, "smoke-build")
        check(replayed.get("replayed") and len(scope.children()) == 3, "Replay duplicated the graph")
        transform = scope.node("move")
        check(transform.parmTuple("t").eval() == (1.0, 2.0, 3.0), "Tuple values differ")
        parameters = server.list_parameters(path=transform.path(), search="Translate", limit=100)
        check({"tx", "ty", "tz"}.issubset({p["name"] for p in parameters["items"]}), "Component names missing")

        output = scope.node("OUT")
        validated = server.validate_node(output.path(), {
            "require_geometry": True, "no_errors": True, "no_invalid_numbers": True,
            "min_points": 8, "max_points": 8,
            "required_point_attributes": [{"name": "P", "data_type": "Float", "size": 3}],
        })
        check(validated["passed"] is True, "Geometry validation failed: " + repr(validated))
        limited = server.validate_node(output.path(), {"no_invalid_numbers": True}, max_elements=1)
        check(limited["passed"] is None and limited["verdict"] == "inconclusive", "Partial validation falsely passed")
        cook_count = transform.cookCount()
        server.get_cook_diagnostics(transform.path(), cook=False)
        check(transform.cookCount() == cook_count, "Cached diagnostics cooked the node")

        before = server.get_graph_revision(scope.path())["revision"]
        failed = server.apply_graph_patch(scope.path(), [
            {"op": "set_parameters", "target": transform.path(), "values": {"tx": 99.0}},
            {"op": "create", "alias": "bad", "node_type": "null", "name": "temporary_bad", "parameters": {"missing_parm": 1}},
        ], before, "smoke-rollback")
        check(failed["state"] in {"rolled_back", "preflight_failed"}, "Recovery failed: " + repr(failed))
        check(transform.parm("tx").eval() == 1.0 and scope.node("temporary_bad") is None, "Rollback left changes")
        check(server.get_graph_revision(scope.path())["revision"] == before, "Rollback did not restore graph state")

        # Preserve unexpanded paths and all preexisting display/render flags.
        output.addSpareParmTuple(hou.StringParmTemplate("source_path", "Source Path", 1))
        output.parm("source_path").set("$HIP/asset.bgeo.sc")
        output.setDisplayFlag(True)
        output.setRenderFlag(True)
        before = server.get_graph_revision(scope.path())["revision"]
        failed = server.apply_graph_patch(scope.path(), [
            {"op": "set_parameters", "target": output.path(), "values": {"source_path": "$HIP/changed.bgeo.sc"}},
            {"op": "set_flags", "target": transform.path(), "flags": {"display": True, "render": True}},
            {"op": "create", "alias": "bad", "node_type": "null", "name": "temporary_bad", "parameters": {"missing_parm": 1}},
        ], before, "smoke-string-flags-rollback")
        check(failed["state"] == "rolled_back", "String/flag rollback failed: " + repr(failed))
        check(output.parm("source_path").unexpandedString() == "$HIP/asset.bgeo.sc", "Path expansion was not preserved")
        check(output.isDisplayFlagSet() and output.isRenderFlagSet(), "Sibling flags changed after rollback")

        legacy = server.set_parameters(transform.path(), {"t": [1, 2, 3]})
        check(legacy["changed"][0]["actual"] == [1.0, 2.0, 3.0], "Legacy tuple edit failed")
        check(legacy["cook"]["cooked"] is False, "Legacy edit explicitly cooked")
        rejected = server.execute_command({"type": "set_parameters", "params": {"path": transform.path(), "parameters": {"missing": 1}}})
        check(rejected["status"] == "error", "Patch failure was wrapped as a successful edit")

        stale = server.get_graph_revision(scope.path())["revision"]
        transform.parm("ty").set(4.0)
        conflict = server.apply_graph_patch(scope.path(), [{"op": "set_comment", "target": output.path(), "comment": "stale"}], stale, "smoke-conflict")
        check(conflict["state"] == "conflict" and output.comment() == "", "Artist edit was overwritten")

        job = server.start_job("validate_node", {"path": output.path(), "expectations": {"no_errors": True}})
        server._process_next_job()
        check(server.get_job_result(job["job_id"])["result"]["passed"] is True, "Queued validation failed")
        print("HOUDINILENS_SMOKE " + json.dumps({
            "houdini": hou.applicationVersionString(), "passed": True,
            "checks": ["graph_build", "tuple_parameters", "idempotent_replay", "component_discovery",
                       "geometry_contract", "incomplete_validation", "cached_diagnostics",
                       "rollback", "artist_conflict", "queued_validation"],
        }))
    finally:
        scope.destroy()


if __name__ == "__main__":
    main()
