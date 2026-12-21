"""Temporary, non-destructive render helpers for HoudiniLens v2.0 previews."""

import math
import os
import tempfile
import uuid

import hou


def _safe_name(value):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(value)).strip("_") or "view"


def _render_directory(render_path=None):
    path = render_path or os.path.join(tempfile.gettempdir(), "houdinilens-renders")
    os.makedirs(path, exist_ok=True)
    return path


def _unique_name(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _destroy(node):
    if node is not None:
        try:
            node.destroy()
        except Exception:
            pass


def _resolve_karma_engine(karma_engine):
    engine = str(karma_engine or "cpu").lower()
    if engine == "auto":
        try:
            from .houdinilens_hardware import detect_hardware_profile
        except ImportError:
            try:
                from houdinilens_hardware import detect_hardware_profile
            except ImportError:
                return "cpu"
        profile = detect_hardware_profile()
        rec = (profile.get("budget_gui_active") or {}).get("recommended_karma_engine", "cpu")
        return "gpu" if rec == "xpu" else "cpu"
    if engine == "xpu":
        return "gpu"
    if engine not in {"cpu", "gpu"}:
        raise ValueError(f"Unsupported Karma engine: {karma_engine}")
    return engine


def find_displayed_geometry(target_paths=None):
    """Find displayed geometry, or resolve an explicit set of target paths."""
    obj = hou.node("/obj")
    if obj is None:
        return []
    if target_paths:
        found = []
        for path in target_paths:
            node = hou.node(path)
            if node is None:
                continue
            if node.type().category().name() == "Sop":
                if not node.isDisplayFlagSet():
                    raise ValueError(f"SOP target {path} is not the displayed SOP for its object")
                while node and node.type().category().name() != "Object":
                    node = node.parent()
            if node is not None and node not in found:
                found.append(node)
        return found

    displayed_geo = []
    for node in obj.children():
        if node.type().name() in ("geo", "subnet") and node.isDisplayFlagSet():
            displayed_geo.append(node)
        if node.type().name() in ("subnet", "gltf_hierarchy"):
            for child in node.allSubChildren():
                try:
                    if child.type().category().name() == "Sop" and child.isDisplayFlagSet():
                        parent = child.parent()
                        while parent and parent.type().category().name() != "Object":
                            parent = parent.parent()
                        if parent and parent not in displayed_geo:
                            displayed_geo.append(parent)
                except Exception:
                    continue
    return displayed_geo


def calculate_bounding_box(nodes):
    """Calculate a world-space AABB from transformed geometry bounds."""
    if not nodes:
        return None
    mins = [float("inf")] * 3
    maxs = [float("-inf")] * 3
    for node in nodes:
        try:
            display = node.displayNode()
            if display is None:
                continue
            geo = display.geometry()
            if geo is None:
                continue
            bbox = geo.boundingBox()
            if bbox is None:
                continue
            transform = node.worldTransform()
            for x in (bbox.minvec()[0], bbox.maxvec()[0]):
                for y in (bbox.minvec()[1], bbox.maxvec()[1]):
                    for z in (bbox.minvec()[2], bbox.maxvec()[2]):
                        p = hou.Vector4(x, y, z, 1.0) * transform
                        for i in range(3):
                            mins[i] = min(mins[i], p[i])
                            maxs[i] = max(maxs[i], p[i])
        except Exception as exc:
            print(f"Error processing render target {getattr(node, 'name', lambda: node)()}: {exc}")
    if any(math.isinf(value) for value in mins + maxs):
        return None
    center = [(mins[i] + maxs[i]) / 2.0 for i in range(3)]
    return {"min": mins, "max": maxs, "center": center}


def setup_camera_rig(bbox_center, orthographic=False, resolution=(512, 512)):
    """Create an owned temporary camera rig; never remove artist nodes.

    The returned null remains the compatibility return value. Its unique child
    camera is available as ``null.userData('houdinilens_camera_path')``.
    """
    obj = hou.node("/obj")
    token = uuid.uuid4().hex[:10]
    center = obj.createNode("null", f"MCP_CAM_CENTER_{token}")
    camera = None
    try:
        res_x, res_y = int(resolution[0]), int(resolution[1])
        camera = obj.createNode("cam", f"MCP_CAMERA_{token}")
        center.setPosition(hou.Vector2(0, 0))
        center.parmTuple("t").set(bbox_center)
        camera.setPosition(hou.Vector2(3, 0))
        camera.parmTuple("t").set(bbox_center)
        camera.parmTuple("r").set((0, 0, 0))
        camera.parm("resx").set(res_x)
        camera.parm("resy").set(res_y)
        if camera.parm("aspect"):
            camera.parm("aspect").set(1.0)
        if camera.parm("projection"):
            camera.parm("projection").set(1 if orthographic else 0)
        if hasattr(center, "setUserData"):
            center.setUserData("houdinilens_camera_path", camera.path())
        return center
    except Exception:
        _destroy(camera)
        _destroy(center)
        raise


def _camera_from_rig(rig):
    if rig is None:
        return None
    path = rig.userData("houdinilens_camera_path") if hasattr(rig, "userData") else None
    return hou.node(path) if path else None


def rotate_camera_center(null_node, rotation=(0, 90, 0)):
    camera = _camera_from_rig(null_node)
    if camera is not None and camera.parmTuple("r"):
        camera.parmTuple("r").set(rotation)


def rotate_camera_center_y90(null_node):
    rotate_camera_center(null_node, (0, 90, 0))


def adjust_camera_to_fit_bbox(camera, bbox, padding_factor=1.1):
    """Frame an AABB using its 3D bounding sphere, independent of view rotation."""
    if camera is None or not bbox:
        return
    dims = [max(0.0, bbox["max"][i] - bbox["min"][i]) for i in range(3)]
    diagonal = math.sqrt(sum(value * value for value in dims))
    radius = max(diagonal / 2.0, 0.01) * float(padding_factor)
    is_ortho = bool(camera.parm("projection") and camera.parm("projection").eval() == 1)
    resx = camera.parm("resx").eval() if camera.parm("resx") else 512
    resy = camera.parm("resy").eval() if camera.parm("resy") else 512
    aspect = float(resx) / max(float(resy), 1.0)
    aperture = camera.parm("aperture").eval() if camera.parm("aperture") else 36.0
    focal = camera.parm("focal").eval() if camera.parm("focal") else 50.0
    horizontal = 2.0 * math.atan((float(aperture) / 2.0) / float(focal))
    vertical = 2.0 * math.atan(math.tan(horizontal / 2.0) / max(aspect, 0.01))
    if is_ortho:
        width = max(radius * 2.0, radius * 2.0 / max(aspect, 0.01))
        if camera.parm("orthowidth"):
            camera.parm("orthowidth").set(width)
        distance = max(5.0, radius * 2.5)
    else:
        half_fov = max(min(horizontal, vertical) / 2.0, math.radians(1.0))
        distance = max(5.0, radius / math.sin(half_fov))
    rotation = camera.parmTuple("r").eval() if camera.parmTuple("r") else (0, 0, 0)
    rx, ry, rz = (math.radians(float(value)) for value in rotation)
    forward = (
        -math.sin(ry) * math.cos(rx) * math.cos(rz) - math.sin(rx) * math.sin(rz),
        -math.sin(ry) * math.cos(rx) * math.sin(rz) + math.sin(rx) * math.cos(rz),
        -math.cos(ry) * math.cos(rx),
    )
    camera.parmTuple("t").set(tuple(bbox["center"][i] - forward[i] * distance for i in range(3)))


def _resolve_engine(render_engine):
    engine = str(render_engine or "").lower()
    if engine not in {"opengl", "flipbook", "karma", "mantra"}:
        raise ValueError(f"Unsupported render engine: {render_engine}")
    if engine == "opengl":
        return "flipbook"
    return engine


def setup_render_node(render_engine="opengl", karma_engine="cpu", render_path=None,
                      camera_path=None, view_name=None, rotation=None, is_ortho=False,
                      target_paths=None, image_format="jpg"):
    """Create a uniquely named temporary ROP and return ``(node, filepath)``."""
    engine = _resolve_engine(render_engine)
    if engine == "karma":
        karma_engine = _resolve_karma_engine(karma_engine)
    else:
        karma_engine = str(karma_engine).lower()
    ext = str(image_format or "jpg").lower().lstrip(".")
    if ext not in {"jpg", "jpeg", "png", "exr"}:
        raise ValueError(f"Unsupported image format: {image_format}")
    out = hou.node("/out")
    if out is None:
        raise RuntimeError("Houdini /out context is unavailable")
    token = uuid.uuid4().hex[:10]
    if engine == "karma":
        node_type = "karma"
    elif engine == "mantra":
        node_type = "ifd"
    else:
        node_type = engine
    try:
        node = out.createNode(node_type, f"MCP_{engine.upper()}_{token}")
    except Exception:
        if engine == "flipbook":
            node = out.createNode("opengl", f"MCP_OGL_{token}")
        else:
            raise
    try:
        directory = _render_directory(render_path)
        view = _safe_name(view_name or ("rot_%s" % "_".join(str(int(v)) for v in rotation) if rotation else "view"))
        projection = "ortho" if is_ortho else "persp"
        filepath = os.path.join(directory, f"houdinilens_{view}_{projection}_{token}.{ext}")
        camera = hou.node(camera_path) if camera_path else None
        if camera is None:
            raise ValueError(f"Camera not found at path: {camera_path}")
        resx = camera.parm("resx").eval() if camera.parm("resx") else 512
        resy = camera.parm("resy").eval() if camera.parm("resy") else 512
        parm = node.parm("camera")
        if parm:
            parm.set(camera_path)
        if engine == "karma":
            parm = node.parm("engine")
            if parm:
                parm.set("xpu" if karma_engine == "gpu" else "cpu")
            elif node.parm("XPU"):
                node.parm("XPU").set(1 if karma_engine == "gpu" else 0)
        if node.parm("tres"):
            node.parm("tres").set(True)
        for name, value in (("res1", resx), ("res2", resy), ("resolution1", resx), ("resolution2", resy),
                            ("res_overridex", resx), ("res_overridey", resy)):
            if node.parm(name):
                node.parm(name).set(value)
        for name in ("picture", "vm_picture"):
            if node.parm(name):
                node.parm(name).set(filepath)
        if target_paths:
            if node.parm("sopsource"):
                node.parm("sopsource").set(0)
            target_spec = " ".join(str(path) for path in target_paths)
            for name in ("forceobjects", "vobjects"):
                if node.parm(name):
                    node.parm(name).set(target_spec)
        if node.parm("trange"):
            node.parm("trange").set(0)
        return node, filepath
    except Exception:
        _destroy(node)
        raise


def _render_one(bbox, rotation, orthographic, render_path, render_engine, karma_engine, view_name,
                target_paths=None, resolution=(512, 512), image_format="jpg"):
    try:
        rig = setup_camera_rig(bbox["center"], orthographic, resolution=resolution)
    except TypeError:
        rig = setup_camera_rig(bbox["center"], orthographic)
    camera = _camera_from_rig(rig)
    render_node = None
    try:
        rotate_camera_center(rig, rotation)
        adjust_camera_to_fit_bbox(camera, bbox)
        try:
            render_node, filepath = setup_render_node(
                render_engine=render_engine,
                karma_engine=karma_engine,
                render_path=render_path,
                camera_path=camera.path(),
                view_name=view_name,
                rotation=rotation,
                is_ortho=orthographic,
                target_paths=target_paths,
                image_format=image_format,
            )
        except TypeError:
            render_node, filepath = setup_render_node(
                render_engine=render_engine,
                karma_engine=karma_engine,
                render_path=render_path,
                camera_path=camera.path(),
                view_name=view_name,
                rotation=rotation,
                is_ortho=orthographic,
                target_paths=target_paths,
            )
        render_node.render()
        return filepath, camera.path()
    finally:
        _destroy(render_node)
        _destroy(camera)
        _destroy(rig)


def render_single_view(orthographic=False, rotation=(0, 90, 0), render_path=None,
                       render_engine="opengl", karma_engine="cpu", target_paths=None,
                       return_camera_path=False, resolution=(512, 512), image_format="jpg"):
    targets = find_displayed_geometry(target_paths)
    bbox = calculate_bounding_box(targets)
    if bbox is None:
        return None
    if resolution == (512, 512) and image_format == "jpg":
        filepath, camera_path = _render_one(
            bbox, rotation, orthographic, render_path, render_engine, karma_engine, "single",
            [node.path() for node in targets] if target_paths else None,
        )
    else:
        filepath, camera_path = _render_one(
            bbox, rotation, orthographic, render_path, render_engine, karma_engine, "single",
            [node.path() for node in targets] if target_paths else None,
            resolution=resolution, image_format=image_format,
        )
    return (filepath, camera_path) if return_camera_path else filepath


def render_quad_view(orthographic=True, render_path=None, render_engine="opengl",
                     karma_engine="cpu", target_paths=None, return_camera_path=False,
                     resolution=(512, 512), image_format="jpg"):
    targets = find_displayed_geometry(target_paths)
    bbox = calculate_bounding_box(targets)
    if bbox is None:
        return []
    views = [
        ("front", (0, 0, 0), orthographic),
        ("left", (0, -90, 0), orthographic),
        ("top", (-90, 0, 0), orthographic),
        ("perspective", (-45, -45, 0), False),
    ]
    results = []
    for name, rotation, is_ortho in views:
        if resolution == (512, 512) and image_format == "jpg":
            result = _render_one(
                bbox, rotation, is_ortho, render_path, render_engine, karma_engine, name,
                [node.path() for node in targets] if target_paths else None,
            )
        else:
            result = _render_one(
                bbox, rotation, is_ortho, render_path, render_engine, karma_engine, name,
                [node.path() for node in targets] if target_paths else None,
                resolution=resolution, image_format=image_format,
            )
        results.append(result if return_camera_path else result[0])
    return results


def render_turntable(views=6, elevation=-20.0, render_path=None, render_engine="opengl",
                     karma_engine="auto", target_paths=None, resolution=(512, 512),
                     image_format="png"):
    """Render evenly spaced turntable angles around the target bounding box."""
    targets = find_displayed_geometry(target_paths)
    bbox = calculate_bounding_box(targets)
    if bbox is None:
        return []
    count = max(2, min(int(views), 24))
    target_list = [node.path() for node in targets] if target_paths else None
    results = []
    for idx in range(count):
        yaw = idx * (360.0 / count)
        filepath, camera_path = _render_one(
            bbox,
            (float(elevation), float(yaw), 0.0),
            False,
            render_path,
            render_engine,
            karma_engine,
            f"turntable_{idx:02d}_{int(round(yaw))}",
            target_list,
            resolution=resolution,
            image_format=image_format,
        )
        results.append({"index": idx, "yaw": yaw, "filepath": filepath, "camera_path": camera_path})
    return results


def render_specific_camera(camera_path, render_path=None, render_engine="opengl",
                           karma_engine="cpu", image_format="jpg"):
    camera = hou.node(camera_path)
    if camera is None or camera.type().name() != "cam":
        return None
    render_node = None
    try:
        ortho = bool(camera.parm("projection") and camera.parm("projection").eval() == 1)
        render_node, filepath = setup_render_node(
            render_engine=render_engine, karma_engine=karma_engine,
            render_path=render_path, camera_path=camera_path,
            view_name=camera.name(), is_ortho=ortho, image_format=image_format,
        )
        render_node.render()
        return filepath
    finally:
        _destroy(render_node)
