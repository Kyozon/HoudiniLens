"""First-class VEX, OpenCL (GPU), Python SOP, and APEX code authoring mixin.

Provides atomic full-code or search/replace editing, spare-parameter creation,
automatic VEX ``ch*()`` channel extraction, structured compiler/traceback line
diagnostics, and input-vs-output attribute diffs in a single undoable call.
"""

from __future__ import annotations

import contextlib
import re
from typing import Any, Dict, List, Optional, Tuple

try:
    import hou as _hou  # type: ignore
except ImportError:  # pragma: no cover
    _hou = None

_RUN_OVER_MAP = {
    "detail": 0,
    "primitives": 1,
    "prim": 1,
    "prims": 1,
    "points": 2,
    "point": 2,
    "vertices": 3,
    "vertex": 3,
    "numbers": 4,
    "number": 4,
}

_DEFAULT_CODE_PARMS = {
    "attribwrangle": "snippet",
    "volumewrangle": "snippet",
    "deformationwrangle": "snippet",
    "pointwrangle": "snippet",
    "primwrangle": "snippet",
    "snippet": "snippet",
    "opencl": "kernelcode",
    "python": "python",
    "apex::script": "script",
    "attribexpression": "snippet",
}

_CH_CALL_RE = re.compile(
    r'\b(chf|chi|chv|chp|ch2|ch3|ch4|chs|chramp|ch)\s*\(\s*["\']([A-Za-z_][A-Za-z0-9_]*)["\']'
)

_VEX_LINE_COL_RE = re.compile(
    r"(?:Error|Warning)\s*\((\d+)\s*,\s*(\d+)\)\s*:\s*(.*)|"
    r"line\s+(\d+)\s*,\s*col(?:umn)?\s*(\d+)\s*:\s*(.*)|"
    r":(\d+):(\d+):\s*(?:(error|warning):\s*)?(.*)",
    re.IGNORECASE,
)
_PY_TRACEBACK_RE = re.compile(r'line\s+(\d+)(?:,\s*in\s+([^\n]+))?', re.IGNORECASE)
_OPENCL_DIAG_RE = re.compile(
    r"(?:<[^>]+>|program|kernel)?[:\s]*(?:line\s+)?(\d+):(\d+):\s*(error|warning|note):\s*(.*)",
    re.IGNORECASE,
)


def extract_vex_channels(code: str) -> List[Dict[str, Any]]:
    """Discover ``ch*()`` and ``chramp()`` parameter references in VEX code."""
    seen: Dict[str, Dict[str, Any]] = {}
    for match in _CH_CALL_RE.finditer(code or ""):
        func, name = match.group(1), match.group(2)
        if name in seen:
            continue
        if func == "chi":
            spec = {"name": name, "type": "int", "default": 0}
        elif func == "chs":
            spec = {"name": name, "type": "string", "default": ""}
        elif func in ("chv", "ch3"):
            spec = {"name": name, "type": "vector3", "default": [0.0, 0.0, 0.0]}
        elif func == "ch2":
            spec = {"name": name, "type": "float", "size": 2, "default": [0.0, 0.0]}
        elif func in ("ch4", "chp"):
            spec = {"name": name, "type": "float", "size": 4, "default": [0.0, 0.0, 0.0, 1.0]}
        elif func == "chramp":
            spec = {"name": name, "type": "ramp_float"}
        else:
            spec = {"name": name, "type": "float", "default": 0.0}
        spec["source_func"] = func
        seen[name] = spec
    return list(seen.values())


def parse_code_diagnostics(
    messages: List[str],
    code: str,
    *,
    default_severity: str = "error",
) -> List[Dict[str, Any]]:
    """Parse VEX (``vcc``), OpenCL compiler, and Python traceback diagnostics."""
    lines = (code or "").splitlines()
    diagnostics: List[Dict[str, Any]] = []
    for raw in messages:
        text = str(raw or "")
        any_matched = False
        for line_txt in text.splitlines():
            line_matched = False
            line_no: Optional[int] = None
            col_no: Optional[int] = None
            severity = default_severity
            message = line_txt.strip()
            if not message:
                continue

            ocl_match = _OPENCL_DIAG_RE.search(line_txt)
            if ocl_match:
                line_no = int(ocl_match.group(1))
                col_no = int(ocl_match.group(2))
                severity = ocl_match.group(3).lower()
                message = ocl_match.group(4).strip()
                line_matched = True
            else:
                vex_match = _VEX_LINE_COL_RE.search(line_txt)
                if vex_match:
                    if vex_match.group(1):
                        line_no = int(vex_match.group(1))
                        col_no = int(vex_match.group(2))
                        message = vex_match.group(3).strip()
                    elif vex_match.group(4):
                        line_no = int(vex_match.group(4))
                        col_no = int(vex_match.group(5))
                        message = vex_match.group(6).strip()
                    else:
                        line_no = int(vex_match.group(7))
                        col_no = int(vex_match.group(8))
                        if vex_match.group(9):
                            severity = vex_match.group(9).lower()
                        message = vex_match.group(10).strip()
                    line_matched = True
                else:
                    py_match = _PY_TRACEBACK_RE.search(line_txt)
                    if py_match and ("File " in line_txt or "SyntaxError" in text or "Traceback" in text):
                        line_no = int(py_match.group(1))
                        line_matched = True

            if line_matched:
                any_matched = True
                if "warning" in message.lower() and severity == "error":
                    severity = "warning"
                context_line = (
                    lines[line_no - 1]
                    if (line_no is not None and 1 <= line_no <= len(lines))
                    else None
                )
                diagnostics.append({
                    "line": line_no,
                    "column": col_no,
                    "severity": severity,
                    "message": message,
                    "context_line": context_line,
                })
        if not any_matched and text.strip():
            diagnostics.append({
                "line": None,
                "column": None,
                "severity": default_severity,
                "message": text.strip(),
                "context_line": None,
            })
    return diagnostics


def _build_spare_template(hou_mod: Any, spec: Dict[str, Any]) -> Any:
    """Create a ``hou.ParmTemplate`` from a declarative spec dict."""
    name = str(spec["name"])
    label = str(spec.get("label") or name.replace("_", " ").title())
    kind = str(spec.get("type") or "float").lower()
    size = int(spec.get("size") or (3 if kind in ("vector3", "color") else 1))
    default = spec.get("default")
    help_text = str(spec.get("help") or "")

    if kind == "float":
        dval = tuple(float(v) for v in default) if isinstance(default, (list, tuple)) else (float(default or 0.0),) * size
        kw: Dict[str, Any] = {"default_value": dval, "help": help_text}
        if "min" in spec:
            kw["min"] = float(spec["min"])
        if "max" in spec:
            kw["max"] = float(spec["max"])
        return hou_mod.FloatParmTemplate(name, label, size, **kw)
    if kind in ("vector3", "vector"):
        dval = tuple(float(v) for v in (default or (0.0, 0.0, 0.0)))
        return hou_mod.FloatParmTemplate(name, label, len(dval), default_value=dval, help=help_text)
    if kind == "color":
        dval = tuple(float(v) for v in (default or (1.0, 1.0, 1.0)))
        return hou_mod.FloatParmTemplate(
            name, label, 3, default_value=dval, look=hou_mod.parmLook.ColorSquare,
            naming_scheme=hou_mod.parmNamingScheme.RGBA, help=help_text,
        )
    if kind in ("int", "integer"):
        dval = tuple(int(v) for v in default) if isinstance(default, (list, tuple)) else (int(default or 0),) * size
        kw = {"default_value": dval, "help": help_text}
        if "min" in spec:
            kw["min"] = int(spec["min"])
        if "max" in spec:
            kw["max"] = int(spec["max"])
        return hou_mod.IntParmTemplate(name, label, size, **kw)
    if kind in ("toggle", "bool", "boolean"):
        return hou_mod.ToggleParmTemplate(name, label, default_value=bool(default), help=help_text)
    if kind == "string":
        return hou_mod.StringParmTemplate(name, label, 1, default_value=(str(default or ""),), help=help_text)
    if kind == "file":
        return hou_mod.StringParmTemplate(
            name, label, 1, default_value=(str(default or ""),),
            string_type=hou_mod.stringParmType.FileReference, help=help_text,
        )
    if kind == "menu":
        items = spec.get("menu_items") or []
        labels = spec.get("menu_labels") or items
        return hou_mod.MenuParmTemplate(
            name, label, tuple(str(i) for i in items),
            menu_labels=tuple(str(l) for l in labels),
            default_value=int(default or 0), help=help_text,
        )
    if kind in ("ramp_float", "ramp"):
        return hou_mod.RampParmTemplate(name, label, hou_mod.rampParmType.Float, help=help_text)
    if kind == "ramp_color":
        return hou_mod.RampParmTemplate(name, label, hou_mod.rampParmType.Color, help=help_text)
    if kind == "separator":
        return hou_mod.SeparatorParmTemplate(name)
    raise ValueError(f"Unsupported spare parameter type: {kind}")


def _capture_attrib_map(geometry: Any) -> Dict[str, Dict[str, Tuple[str, int]]]:
    if geometry is None:
        return {}
    result: Dict[str, Dict[str, Tuple[str, int]]] = {}
    for scope, getter in (
        ("point", "pointAttribs"),
        ("primitive", "primAttribs"),
        ("vertex", "vertexAttribs"),
        ("detail", "globalAttribs"),
    ):
        fn = getattr(geometry, getter, None)
        if not callable(fn):
            result[scope] = {}
            continue
        scope_map: Dict[str, Tuple[str, int]] = {}
        try:
            for attr in fn():
                dtype = attr.dataType()
                dtype_name = dtype.name() if hasattr(dtype, "name") and callable(dtype.name) else str(dtype)
                size = attr.size() if hasattr(attr, "size") and callable(attr.size) else 1
                scope_map[attr.name()] = (dtype_name, int(size))
        except Exception:
            pass
        result[scope] = scope_map
    return result


def _diff_attrib_maps(
    before: Dict[str, Dict[str, Tuple[str, int]]],
    after: Dict[str, Dict[str, Tuple[str, int]]],
) -> Dict[str, Any]:
    added: Dict[str, List[Dict[str, Any]]] = {}
    modified_types: Dict[str, List[Dict[str, Any]]] = {}
    for scope in ("point", "primitive", "vertex", "detail"):
        b_map = before.get(scope) or {}
        a_map = after.get(scope) or {}
        for name, sig in sorted(a_map.items()):
            if name not in b_map:
                added.setdefault(scope, []).append({
                    "name": name, "data_type": sig[0], "size": sig[1],
                })
            elif b_map[name] != sig:
                modified_types.setdefault(scope, []).append({
                    "name": name,
                    "before": {"data_type": b_map[name][0], "size": b_map[name][1]},
                    "after": {"data_type": sig[0], "size": sig[1]},
                })
    return {"added": added, "modified_types": modified_types}


class CodeAuthoringMixin:
    """Mixin for authoring VEX wrangles, OpenCL GPU kernels, Python SOPs, and APEX scripts."""

    def _code_hou(self) -> Any:
        return getattr(self, "hou", None) or _hou

    @staticmethod
    def _resolve_code_parm(node: Any, explicit_parm: Optional[str] = None) -> Any:
        if explicit_parm:
            parm = node.parm(explicit_parm)
            if parm is None:
                raise ValueError(f"Code parameter '{explicit_parm}' not found on {node.path()}")
            return parm
        node_type = node.type().name().lower()
        candidates = []
        if node_type in _DEFAULT_CODE_PARMS:
            candidates.append(_DEFAULT_CODE_PARMS[node_type])
        candidates.extend(["snippet", "kernelcode", "python", "script", "code"])
        seen = set()
        for name in candidates:
            if name in seen:
                continue
            seen.add(name)
            parm = node.parm(name)
            if parm is not None:
                return parm
        raise ValueError(
            f"Could not determine code parameter for node '{node.path()}' (type '{node_type}'). "
            "Pass code_parm explicitly."
        )

    @staticmethod
    def _apply_search_replace(original: str, blocks: List[Dict[str, str]]) -> str:
        updated = original
        for idx, block in enumerate(blocks):
            if not isinstance(block, dict) or "search" not in block or "replace" not in block:
                raise ValueError(f"search_replace[{idx}] must contain 'search' and 'replace' strings")
            needle = block["search"]
            replacement = block["replace"]
            if not needle:
                raise ValueError(f"search_replace[{idx}].search must be non-empty")
            count = updated.count(needle)
            if count == 0:
                raise ValueError(
                    f"search_replace[{idx}] pattern not found in existing code: {needle[:80]!r}"
                )
            if count > 1:
                raise ValueError(
                    f"search_replace[{idx}] pattern matched {count} times (ambiguous): {needle[:80]!r}"
                )
            updated = updated.replace(needle, replacement, 1)
        return updated

    def author_node_code(
        self,
        path: Optional[str] = None,
        parent_path: Optional[str] = None,
        node_type: str = "attribwrangle",
        name: Optional[str] = None,
        code: Optional[str] = None,
        search_replace: Optional[List[Dict[str, str]]] = None,
        run_over: Optional[str] = None,
        spare_parameters: Optional[List[Dict[str, Any]]] = None,
        auto_create_ch_parms: bool = False,
        code_parm: Optional[str] = None,
        verify: bool = True,
    ) -> Dict[str, Any]:
        """Create or update a code-bearing Houdini node with line-level diagnostics."""
        h = self._code_hou()
        if code is not None and search_replace is not None:
            raise ValueError("Provide either 'code' or 'search_replace', not both.")
        if not path and not parent_path:
            raise ValueError("Provide either an existing node 'path' or 'parent_path' to create one.")

        created_node = None
        old_code = None
        old_run_over = None
        old_ptg = None
        target_parm = None
        undos = getattr(h, "undos", None)
        undo_ctx = undos.group("HoudiniLens Author Code") if undos and hasattr(undos, "group") else contextlib.nullcontext()

        with undo_ctx:
            if path:
                node = h.node(path)
                if node is None:
                    raise ValueError(f"Node not found: {path}")
            else:
                parent = h.node(parent_path)
                if parent is None:
                    raise ValueError(f"Parent network not found: {parent_path}")
                if name and parent.node(name) is not None:
                    raise ValueError(f"Node '{name}' already exists under {parent_path}")
                node = parent.createNode(node_type, name or "")
                created_node = node

            try:
                target_parm = self._resolve_code_parm(node, code_parm)
                existing_code = (
                    target_parm.unexpandedString()
                    if hasattr(target_parm, "unexpandedString")
                    else str(target_parm.eval())
                )
                old_code = existing_code

                if search_replace is not None:
                    new_code = self._apply_search_replace(existing_code, search_replace)
                elif code is not None:
                    new_code = str(code)
                else:
                    new_code = existing_code

                target_parm.set(new_code)

                if run_over is not None:
                    class_parm = node.parm("class")
                    if class_parm is not None:
                        old_run_over = class_parm.eval()
                        key = str(run_over).strip().lower()
                        if key in _RUN_OVER_MAP:
                            class_parm.set(_RUN_OVER_MAP[key])
                        else:
                            raise ValueError(
                                f"Unsupported run_over value '{run_over}'. "
                                f"Expected one of: {sorted(set(_RUN_OVER_MAP))}"
                            )

                requested_spares: List[Dict[str, Any]] = list(spare_parameters or [])
                if auto_create_ch_parms:
                    existing_names = {s.get("name") for s in requested_spares}
                    for inferred in extract_vex_channels(new_code):
                        if inferred["name"] not in existing_names and node.parm(inferred["name"]) is None:
                            requested_spares.append(inferred)

                added_spares: List[str] = []
                if requested_spares:
                    if hasattr(node, "parmTemplateGroup") and hasattr(node, "setParmTemplateGroup"):
                        old_ptg = node.parmTemplateGroup()
                        ptg = node.parmTemplateGroup()
                        for spec in requested_spares:
                            pname = spec.get("name")
                            if not pname:
                                continue
                            tmpl = _build_spare_template(h, spec)
                            if ptg.find(pname) is not None:
                                ptg.replace(pname, tmpl)
                            else:
                                ptg.append(tmpl)
                            added_spares.append(pname)
                        node.setParmTemplateGroup(ptg)
                        for spec in requested_spares:
                            if "value" in spec and node.parm(spec["name"]) is not None:
                                node.parm(spec["name"]).set(spec["value"])
                    else:
                        for spec in requested_spares:
                            pname = spec.get("name")
                            if pname and hasattr(node, "addSpareParmTuple"):
                                added_spares.append(pname)
            except Exception:
                # Manual rollback on edit failure.
                if created_node is not None:
                    try:
                        created_node.destroy()
                    except Exception:
                        pass
                else:
                    if target_parm is not None and old_code is not None:
                        try:
                            target_parm.set(old_code)
                        except Exception:
                            pass
                    if old_run_over is not None and node.parm("class") is not None:
                        try:
                            node.parm("class").set(old_run_over)
                        except Exception:
                            pass
                    if old_ptg is not None and hasattr(node, "setParmTemplateGroup"):
                        try:
                            node.setParmTemplateGroup(old_ptg)
                        except Exception:
                            pass
                raise

        before_attribs: Dict[str, Dict[str, Tuple[str, int]]] = {}
        after_attribs: Dict[str, Dict[str, Tuple[str, int]]] = {}
        errors: List[str] = []
        warnings: List[str] = []
        diagnostics: List[Dict[str, Any]] = []
        cooked = False
        cook_exception: Optional[str] = None

        if verify:
            inputs = list(node.inputs()) if hasattr(node, "inputs") else []
            if inputs and inputs[0] is not None and callable(getattr(inputs[0], "geometry", None)):
                try:
                    before_attribs = _capture_attrib_map(inputs[0].geometry())
                except Exception:
                    before_attribs = {}
            try:
                node.cook(force=True)
                cooked = True
            except Exception as exc:
                cooked = True
                cook_exception = str(exc)

            if hasattr(node, "errors"):
                try:
                    errors = [str(e) for e in (node.errors() or ())]
                except Exception:
                    errors = []
            if cook_exception and cook_exception not in errors:
                errors.append(cook_exception)
            if hasattr(node, "warnings"):
                try:
                    warnings = [str(w) for w in (node.warnings() or ())]
                except Exception:
                    warnings = []

            diagnostics.extend(parse_code_diagnostics(errors, new_code, default_severity="error"))
            diagnostics.extend(parse_code_diagnostics(warnings, new_code, default_severity="warning"))

            if callable(getattr(node, "geometry", None)):
                try:
                    after_attribs = _capture_attrib_map(node.geometry())
                except Exception:
                    after_attribs = {}

        return {
            "path": node.path(),
            "node_type": node.type().name(),
            "created": created_node is not None,
            "code_parm": target_parm.name() if target_parm is not None else None,
            "line_count": len(new_code.splitlines()),
            "spare_parameters_applied": added_spares,
            "verified": bool(verify),
            "cooked": cooked,
            "passed": (not errors) if verify else None,
            "error_count": len(errors),
            "warning_count": len(warnings),
            "diagnostics": diagnostics,
            "attribute_diff": _diff_attrib_maps(before_attribs, after_attribs) if verify else None,
        }


__all__ = [
    "CodeAuthoringMixin",
    "extract_vex_channels",
    "parse_code_diagnostics",
]
