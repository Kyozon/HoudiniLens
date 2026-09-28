"""Isolated Houdini 22 smoke test for HoudiniLens HDA packaging.

Run with the configured H22 hython. It clears the new process's empty scene,
creates only temporary nodes, and writes the test library under /private/tmp.
"""

import json
import os
import sys
import tempfile
import traceback

import hou


REPOSITORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPOSITORY not in sys.path:
    sys.path.insert(0, REPOSITORY)

from houdinilens_hda import HdaInspectionMixin


def main():
    output_dir = tempfile.mkdtemp(prefix="houdinilens-hda-smoke-", dir="/private/tmp")
    library = os.path.join(output_dir, "houdinilens_smoke.hda")
    type_name = "houdinelsmoke::box_null_asset::1.0"
    result = {"houdini_version": list(hou.applicationVersion()), "library": library}
    try:
        hou.hipFile.clear(suppress_save_prompt=True)
        obj = hou.node("/obj")
        geo = obj.createNode("geo", node_name="hda_smoke_geo")
        source = geo.createNode("subnet", node_name="procedural_source")
        box = source.createNode("box", node_name="box_source")
        null = source.createNode("null", node_name="output")
        null.setInput(0, box)
        null.setDisplayFlag(True)

        source_children_before = [(child.name(), child.type().name()) for child in source.children()]
        source_connections_before = [
            (child.name(), tuple(parent.name() if parent else None for parent in child.inputs()))
            for child in source.children()
        ]
        server = HdaInspectionMixin()
        created = server.create_hda_from_subnet(
            source.path(), library, type_name, "HoudiniLens HDA Smoke", min_inputs=0, max_inputs=1,
        )
        if not os.path.isfile(library):
            raise AssertionError("HDA library was not published")
        if source.type().name() != "subnet":
            raise AssertionError("Source subnet type changed")
        if [(child.name(), child.type().name()) for child in source.children()] != source_children_before:
            raise AssertionError("Source subnet contents changed")
        if [
            (child.name(), tuple(parent.name() if parent else None for parent in child.inputs()))
            for child in source.children()
        ] != source_connections_before:
            raise AssertionError("Source subnet wiring changed")

        instance = geo.createNode(type_name, node_name="asset_instance", exact_type_name=True)
        instance.setDisplayFlag(True)
        instance.cook(force=True)
        first_point_count = len(instance.geometry().points())
        if first_point_count != 8:
            raise AssertionError("Unexpected packaged geometry point count: {}".format(first_point_count))

        inspection = server.inspect_hda(instance.path())
        if inspection["type_name"] != type_name:
            raise AssertionError("Inspected type name did not match created HDA")
        if inspection["library_path"] != library:
            raise AssertionError("Definition still points at staging library: {}".format(inspection["library_path"]))

        hou.hda.uninstallFile(library, change_oplibraries_file=False)
        hou.hda.installFile(library, change_oplibraries_file=False)
        hou.hda.reloadFile(library)
        refreshed_definition = instance.type().definition()
        if refreshed_definition is None or refreshed_definition.libraryFilePath() != library:
            raise AssertionError("Instance definition did not recover from library reload")
        instance.cook(force=True)
        second_point_count = len(instance.geometry().points())
        if second_point_count != first_point_count:
            raise AssertionError("Geometry changed after uninstall/reload")

        result.update({
            "created": created,
            "inspected_type_name": inspection["type_name"],
            "source_path": source.path(),
            "source_children": source_children_before,
            "instance_path": instance.path(),
            "point_count_before_reload": first_point_count,
            "point_count_after_reload": second_point_count,
            "library_reload": "passed",
        })
        print(json.dumps(result, default=str, sort_keys=True))
    except Exception as exc:
        result["error"] = "{}: {}".format(type(exc).__name__, exc)
        result["traceback"] = traceback.format_exc()
        print(json.dumps(result, default=str, sort_keys=True))
        raise


if __name__ == "__main__":
    main()
