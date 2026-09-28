"""Exercise real H22 quad-view rendering in an isolated headless Houdini.

Run with the configured H22 hython. Uses only a fresh process scene and writes
test images under /private/tmp; it never opens or saves an artist HIP file.
"""

import hashlib
import json
import os
import tempfile

import hou
try:
    from PySide6.QtGui import QImage
except ImportError:
    from PySide2.QtGui import QImage

import HoudiniMCPRender as render


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def child_paths(parent):
    return tuple(sorted(node.path() for node in parent.children()))


def world_position(node):
    return tuple(float(value) for value in node.worldTransform().extractTranslates())


def main():
    check(not hou.isUIAvailable(), "Run this smoke test in a separate headless hython process")
    output_dir = tempfile.mkdtemp(prefix="houdinilens-render-smoke-", dir="/private/tmp")
    obj = hou.node("/obj")
    out = hou.node("/out")
    check(obj is not None and out is not None, "Houdini obj/out contexts are unavailable")

    sentinel_camera = obj.createNode("cam", "MCP_CAMERA")
    sentinel_center = obj.createNode("null", "MCP_CAM_CENTER")
    sentinel_render = out.createNode("opengl", "MCP_OGL_RENDER")
    for node, marker in ((sentinel_camera, "camera"), (sentinel_center, "center"),
                         (sentinel_render, "render")):
        node.setUserData("houdinilens_render_smoke_sentinel", marker)
    geo = obj.createNode("geo", "houdinilens_render_smoke_geo")
    box = geo.createNode("box", "asymmetric_box")
    box.parmTuple("size").set((2.0, 6.0, 10.0))
    box.parmTuple("t").set((3.0, -2.0, 1.0))
    box.setDisplayFlag(True)

    obj_before = child_paths(obj)
    out_before = child_paths(out)
    captures = []
    original_adjust = render.adjust_camera_to_fit_bbox
    original_setup_render_node = render.setup_render_node
    rop_captures = []

    def record_fit(camera, bbox, *args, **kwargs):
        original_adjust(camera, bbox, *args, **kwargs)
        camera.cook(force=True)
        captures.append({
            "camera_path": camera.path(),
            "rotation": tuple(float(x) for x in camera.parmTuple("r").eval()),
            "camera_world_position": world_position(camera),
            "camera_world_forward": tuple(
                float(value)
                for value in hou.Vector4(0.0, 0.0, -1.0, 0.0) * camera.worldTransform()
            )[:3],
            "orthowidth": camera.parm("orthowidth").eval(),
            "projection": camera.parm("projection").eval(),
            "camera_window": {
                name: camera.parm(name).eval()
                for name in ("winx", "winy", "winsizex", "winsizey", "aperture",
                             "focal", "resx", "resy", "aspect")
                if camera.parm(name) is not None
            },
            "bbox_center": tuple(float(x) for x in bbox["center"]),
        })

    def record_render_node(*args, **kwargs):
        node, filepath = original_setup_render_node(*args, **kwargs)
        source_template = node.parm("sourceviewport").parmTemplate()
        rop_captures.append({
            "type": node.type().name(),
            "rop_settings": {
                name: node.parm(name).eval()
                for name in ("sourceviewport", "scenepath", "opsource", "sopsource",
                             "camera", "picture", "res1", "res2", "aspect")
                if node.parm(name) is not None
            },
            "sourceviewport_template": {
                "label": source_template.label(),
                "type": str(source_template.type()),
                "menu_items": list(source_template.menuItems()) if hasattr(source_template, "menuItems") else [],
                "menu_labels": list(source_template.menuLabels()) if hasattr(source_template, "menuLabels") else [],
            },
        })
        return node, filepath

    render.adjust_camera_to_fit_bbox = record_fit
    render.setup_render_node = record_render_node
    try:
        paths = render.render_quad_view(
            target_paths=[geo.path()],
            render_path=output_dir,
            render_engine="flipbook",
        )
    finally:
        render.adjust_camera_to_fit_bbox = original_adjust
        render.setup_render_node = original_setup_render_node

    expected_views = ("front", "left", "top", "perspective")
    check(len(paths) == 4, "Expected four render paths, got {!r}".format(paths))
    check(len(captures) == 4, "Expected four fitted cameras, got {}".format(len(captures)))

    image_data = []
    for path, view in zip(paths, expected_views):
        check(os.path.isfile(path), "{} render did not create an image: {}".format(view, path))
        check(os.path.getsize(path) > 0, "{} render is empty: {}".format(view, path))
        check(path.lower().endswith(".jpg"), "{} render is not a JPG: {}".format(view, path))
        with open(path, "rb") as image_file:
            image_data.append(image_file.read())
    hashes = [hashlib.sha256(data).hexdigest() for data in image_data]
    check(len(set(hashes)) == 4, "Quad views did not produce four distinct images")

    # A file can exist while a native renderer has produced a clipped view.
    # This fixture has a bright box on black, so test the actual silhouette.
    for path, view in zip(paths, expected_views):
        image = QImage(path)
        check(not image.isNull(), "Could not decode {}".format(path))
        foreground = [
            (x, y) for y in range(image.height()) for x in range(image.width())
            if max(image.pixelColor(x, y).getRgb()[:3]) > 30
        ]
        check(bool(foreground), "{} preview is blank: {}".format(view, path))
        bounds = (
            min(x for x, y in foreground), min(y for x, y in foreground),
            max(x for x, y in foreground), max(y for x, y in foreground),
        )
        check(bounds[0] >= 5 and bounds[1] >= 5
              and bounds[2] < image.width() - 5 and bounds[3] < image.height() - 5,
              "{} preview is clipped (foreground {}): {}".format(view, bounds, path))

    for view, capture in zip(expected_views, captures):
        position = capture["camera_world_position"]
        center = capture["bbox_center"]
        offset = tuple(position[i] - center[i] for i in range(3))
        if view == "front":
            check(offset[2] > 0 and abs(offset[0]) < 1e-5 and abs(offset[1]) < 1e-5,
                  "Front camera is not on +Z from the bbox center: {}".format(offset))
        elif view == "left":
            check(offset[0] < 0 and abs(offset[1]) < 1e-5 and abs(offset[2]) < 1e-5,
                  "Left camera is not on -X from the bbox center: {}".format(offset))
        elif view == "top":
            check(offset[1] > 0 and abs(offset[0]) < 1e-5 and abs(offset[2]) < 1e-5,
                  "Top camera is not on +Y from the bbox center: {}".format(offset))
        else:
            check(offset[0] < 0 and offset[1] > 0 and offset[2] > 0,
                  "Perspective camera is not offset on all three axes: {}".format(offset))

    check(child_paths(obj) == obj_before, "Temporary object cameras were not removed")
    check(child_paths(out) == out_before, "Temporary render nodes were not removed")
    for path, marker in (("/obj/MCP_CAMERA", "camera"),
                         ("/obj/MCP_CAM_CENTER", "center"),
                         ("/out/MCP_OGL_RENDER", "render")):
        node = hou.node(path)
        check(node is not None and node.userData("houdinilens_render_smoke_sentinel") == marker,
              "Sentinel node was removed or replaced: {}".format(path))

    print(json.dumps({
        "houdini_version": list(hou.applicationVersion()),
        "output_dir": output_dir,
        "images": paths,
        "sha256": hashes,
        "camera_fits": captures,
        "render_nodes": rop_captures,
        "object_children_stable": True,
        "output_children_stable": True,
        "sentinels_preserved": True,
    }, sort_keys=True))

    geo.destroy()
    sentinel_camera.destroy()
    sentinel_center.destroy()
    sentinel_render.destroy()


if __name__ == "__main__":
    main()
