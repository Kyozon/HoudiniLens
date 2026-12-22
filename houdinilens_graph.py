"""Scoped, recoverable graph patches (v2.0) for the in-process Houdini server.

Supports ordinary node graph edits plus nested subnet authoring, expressions,
ramps, multiparms, named VOP/MaterialX/APEX/COP port connections, recoverable
deletion, colors, network boxes, and sticky notes.

It intentionally does not promise to reverse external side effects caused by
Houdini node callbacks or arbitrary Python execution.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import uuid
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:  # Houdini is absent in unit-test and client processes.
    import hou as _hou  # type: ignore
except ImportError:  # pragma: no cover - exercised by the regular Python tests
    _hou = None


class GraphPatchMixin:
    """Mixin providing shallow/recursive graph revisions and a journaled patch kernel."""

    MAX_PATCH_RECORDS = 128
    _EXPIRED_BITS = 16384

    def _graph_hou(self):
        return getattr(self, "hou", None) or _hou

    def _graph_records(self):
        if not hasattr(self, "_graph_patch_records"):
            self._graph_patch_records = OrderedDict()
        return self._graph_patch_records

    def _graph_keys(self):
        if not hasattr(self, "_graph_patch_keys"):
            self._graph_patch_keys = OrderedDict()
        return self._graph_patch_keys

    def _graph_expired_bits(self):
        if not hasattr(self, "_graph_expired_idempotency_bits"):
            self._graph_expired_idempotency_bits = bytearray(self._EXPIRED_BITS // 8)
        return self._graph_expired_idempotency_bits

    def _graph_session(self):
        if not hasattr(self, "_graph_session_token"):
            h = self._graph_hou()
            session_id = None
            if h is not None:
                try:
                    session_id = h.sessionId()
                except Exception:
                    pass
            self._graph_session_token = str(session_id or uuid.uuid4())
        return self._graph_session_token

    @staticmethod
    def _json_value(value):
        if value is None or isinstance(value, (str, int, float, bool)):
            if isinstance(value, float) and not math.isfinite(value):
                return repr(value)
            return value
        if isinstance(value, (tuple, list)):
            return [GraphPatchMixin._json_value(v) for v in value]
        if isinstance(value, dict):
            return {
                str(k): GraphPatchMixin._json_value(v)
                for k, v in sorted(value.items(), key=lambda p: str(p[0]))
            }
        return repr(value)

    @staticmethod
    def _type_name(node):
        try:
            return node.type().name()
        except Exception:
            return "<unknown>"

    @classmethod
    def _keyframe_snapshot(cls, parm):
        try:
            keyframes = parm.keyframes()
        except Exception:
            return []
        snapshot = []
        for key in keyframes:
            fields = {}
            for label, method in (
                ("time", "time"),
                ("value", "value"),
                ("expression", "expression"),
                ("is_expression", "isExpression"),
                ("interpolation", "interpolation"),
            ):
                try:
                    fields[label] = cls._json_value(getattr(key, method)())
                except Exception:
                    continue
            if not fields:
                fields["repr"] = repr(key)
            snapshot.append(fields)
        return snapshot

    @staticmethod
    def _node_path(node):
        return str(node.path())

    def _graph_node(self, path):
        h = self._graph_hou()
        node = h.node(path) if h is not None else None
        if node is None:
            raise ValueError("Node does not exist: {}".format(path))
        return node

    def _contained(self, node, scope):
        path, root = self._node_path(node), self._node_path(scope).rstrip("/")
        return path == root or path.startswith(root + "/")

    def _make_color(self, rgb):
        h = self._graph_hou()
        color_cls = getattr(h, "Color", None) if h is not None else None
        if callable(color_cls):
            return color_cls(tuple(float(c) for c in rgb))
        return tuple(float(c) for c in rgb)

    def _read_color(self, item):
        getter = getattr(item, "color", None)
        if not callable(getter):
            return None
        try:
            color = getter()
        except Exception:
            return None
        if color is None:
            return None
        rgb = getattr(color, "rgb", None)
        if callable(rgb):
            try:
                return tuple(float(c) for c in rgb())
            except Exception:
                pass
        if isinstance(color, (tuple, list)) and len(color) >= 3:
            try:
                return tuple(float(c) for c in color[:3])
            except Exception:
                return None
        return None

    def _snapshot_node_entry(self, node):
        path = self._node_path(node)
        try:
            node_session_id = node.sessionId()
        except Exception:
            node_session_id = None
        parms = []
        try:
            for parm in sorted(node.parms(), key=lambda p: p.name()):
                name = parm.name()
                try:
                    value = parm.rawValue()
                except Exception:
                    try:
                        value = parm.eval()
                    except Exception:
                        value = "<unreadable>"
                keys = self._keyframe_snapshot(parm)
                try:
                    locked = bool(parm.isLocked())
                except Exception:
                    locked = None
                parms.append((name, self._json_value(value), keys, locked))
        except Exception:
            pass
        inputs = []
        try:
            for index, source in enumerate(node.inputs()):
                inputs.append((index, self._node_path(source) if source is not None else None))
        except Exception:
            pass
        try:
            connections = sorted(
                (
                    connection.inputIndex(),
                    self._node_path(connection.inputNode()),
                    connection.outputIndex(),
                )
                for connection in node.inputConnections()
            )
            if connections:
                inputs = connections
        except Exception:
            pass
        flags = {}
        for flag, method in (
            ("display", "isDisplayFlagSet"),
            ("render", "isRenderFlagSet"),
            ("bypass", "isBypassed"),
            ("selected", "isSelected"),
            ("template", "isTemplateFlagSet"),
        ):
            try:
                flags[flag] = bool(getattr(node, method)())
            except Exception:
                continue
        try:
            comment = node.comment()
        except Exception:
            comment = ""
        try:
            pos_val = node.position()
            position = self._json_value(pos_val() if callable(pos_val) else pos_val)
        except Exception:
            position = None
        color = self._read_color(node)
        return {
            "path": path,
            "type": self._type_name(node),
            "parms": parms,
            "inputs": inputs,
            "flags": flags,
            "comment": str(comment),
            "position": position,
            "color": list(color) if color is not None else None,
        }

    def _shallow_snapshot(self, scope):
        """Fingerprint the scope and its direct children; never descend recursively."""
        nodes = [scope]
        try:
            children = sorted(scope.children(), key=self._node_path)
            nodes.extend(children)
        except Exception:
            pass
        return [self._snapshot_node_entry(node) for node in nodes]

    def _recursive_snapshot(self, scope, max_nodes=2000):
        """Fingerprint scope and descendants up to ``max_nodes``."""
        nodes = [scope]
        try:
            queue = sorted(scope.children() if hasattr(scope, "children") else (), key=self._node_path)
        except Exception:
            queue = list(scope.children() if hasattr(scope, "children") else ())
        while queue and len(nodes) < max_nodes:
            child = queue.pop(0)
            nodes.append(child)
            if hasattr(child, "children"):
                try:
                    sub = sorted(child.children(), key=self._node_path)
                    queue.extend(sub)
                except Exception:
                    pass
        return [self._snapshot_node_entry(node) for node in nodes]

    def _read_revision(self, scope_path, depth="direct_children"):
        """Call get_graph_revision without depth kwarg for direct_children to preserve override compatibility."""
        if depth == "direct_children":
            return self.get_graph_revision(scope_path)
        return self.get_graph_revision(scope_path, depth=depth)

    def get_graph_revision(self, path, depth="direct_children"):
        if depth not in ("direct_children", "recursive"):
            raise ValueError("depth must be 'direct_children' or 'recursive'")
        scope = self._graph_node(path)
        entries = (
            self._recursive_snapshot(scope)
            if depth == "recursive"
            else self._shallow_snapshot(scope)
        )
        encoded = json.dumps(entries, sort_keys=True, separators=(",", ":"), default=str)
        digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        return {
            "path": self._node_path(scope),
            "revision": "{}:{}:{}".format(
                self._graph_session(), self._node_path(scope), digest
            ),
            "scope": depth,
            "node_count": len(entries),
        }

    def _resolve(self, reference, aliases, scope, allow_nested=False):
        if not isinstance(reference, str) or not reference:
            raise ValueError("Node reference must be a non-empty path or alias")
        if reference.startswith("@"):
            if reference[1:] not in aliases:
                raise ValueError("Unknown temporary alias: {}".format(reference))
            node = aliases[reference[1:]]
        else:
            node = self._graph_node(reference)
        if not self._contained(node, scope):
            raise ValueError("Node is outside patch scope: {}".format(self._node_path(node)))
        if node == scope:
            raise ValueError("Patch operations address children inside the scope, not the scope node")
        if not allow_nested:
            try:
                if node.parent() != scope:
                    raise ValueError("Graph patches address only direct children of the scope")
            except AttributeError:
                pass
        return node

    @staticmethod
    def _validate_scalar(value):
        if isinstance(value, (dict, set)):
            raise ValueError("Parameter values must be scalar or tuple/list values")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Non-finite parameter values are not supported")
        if not isinstance(value, (str, int, float, bool)):
            raise ValueError("Unsupported parameter value type: {}".format(type(value).__name__))

    @classmethod
    def _validate_color(cls, color):
        if not isinstance(color, (list, tuple)) or len(color) != 3:
            raise ValueError("color must be a 3-element [r, g, b] list")
        for c in color:
            cls._validate_scalar(c)
            if isinstance(c, bool) or not isinstance(c, (int, float)):
                raise ValueError("color components must be numeric")

    @staticmethod
    def _parm_tuple(node, name):
        getter = getattr(node, "parmTuple", None)
        return getter(name) if getter is not None else None

    def _check_parm(self, parm):
        if parm is None:
            raise ValueError("Parameter does not exist")
        try:
            referenced = parm.getReferencedParm()
            if referenced is not None and referenced != parm:
                raise ValueError(
                    "Referenced parameters are not writable through graph patches: {}".format(
                        parm.name()
                    )
                )
        except AttributeError:
            pass
        try:
            if parm.isLocked():
                raise ValueError("Parameter is locked: {}".format(parm.name()))
        except AttributeError:
            pass
        template = None
        try:
            template = parm.parmTemplate()
            kind = template.type().name().lower()
            if any(word in kind for word in ("button", "ramp", "folder", "multiparm")):
                raise ValueError("Unsupported parameter type: {}".format(kind))
        except AttributeError:
            pass
        try:
            if parm.keyframes():
                raise ValueError(
                    "Animated parameters are not supported by this patch kernel: {}".format(
                        parm.name()
                    )
                )
        except AttributeError:
            pass
        return template

    def _check_parm_unlocked(self, parm):
        if parm is None:
            raise ValueError("Parameter does not exist")
        try:
            if parm.isLocked():
                raise ValueError("Parameter is locked: {}".format(parm.name()))
        except AttributeError:
            pass
        return parm

    @staticmethod
    def _set_parm(parm, value):
        try:
            parm.set(value, follow_parm_reference=False)
        except TypeError:
            parm.set(value)

    @staticmethod
    def _set_tuple(parm_tuple, values):
        try:
            parm_tuple.set(tuple(values), follow_parm_reference=False)
        except TypeError:
            parm_tuple.set(tuple(values))

    def _capture_parm(self, parm):
        try:
            expression = parm.expression()
            return ("expression", expression, parm.expressionLanguage())
        except Exception:
            pass
        try:
            if parm.parmTemplate().type().name() == "String":
                return ("value", parm.unexpandedString())
        except Exception:
            pass
        try:
            return ("value", parm.eval())
        except Exception as exc:
            raise ValueError("Cannot safely journal parameter {}".format(parm.name())) from exc

    def _capture_ramp(self, parm):
        ramp = parm.evalAsRamp() if hasattr(parm, "evalAsRamp") else parm.eval()
        return (
            "ramp",
            bool(ramp.isColor()) if hasattr(ramp, "isColor") else False,
            tuple(ramp.basis()) if hasattr(ramp, "basis") else (),
            tuple(float(k) for k in ramp.keys()),
            tuple(ramp.values()),
        )

    def _restore_parm(self, parm, state):
        mode = state[0]
        if mode == "value":
            if hasattr(parm, "deleteAllKeyframes"):
                try:
                    parm.deleteAllKeyframes()
                except Exception:
                    pass
            self._set_parm(parm, state[1])
        elif mode == "expression":
            parm.setExpression(state[1], language=state[2])
        elif mode == "ramp":
            _, _is_color, basis, keys, values = state
            h = self._graph_hou()
            ramp_cls = getattr(h, "Ramp", None) if h is not None else None
            if callable(ramp_cls):
                parm.set(ramp_cls(basis, keys, values))
            else:
                parm.set({"basis": basis, "keys": keys, "values": values})

    def _resolve_expr_language(self, language):
        h = self._graph_hou()
        expr_enum = getattr(h, "exprLanguage", None) if h is not None else None
        if expr_enum is not None:
            if str(language).lower() == "python":
                return getattr(expr_enum, "Python", "python")
            return getattr(expr_enum, "Hscript", "hscript")
        return "python" if str(language).lower() == "python" else "hscript"

    def _resolve_ramp_basis(self, basis_name, count):
        h = self._graph_hou()
        basis_enum = getattr(h, "rampBasis", None) if h is not None else None
        if basis_enum is not None:
            token = str(basis_name or "Linear")
            basis = getattr(basis_enum, token, None) or getattr(basis_enum, "Linear")
            return tuple([basis] * count)
        return tuple([str(basis_name or "Linear")] * count)

    @staticmethod
    def _find_input_connection(node, input_index=None, input_name=None):
        try:
            conns = list(node.inputConnections())
        except Exception:
            conns = []
        for conn in conns:
            if input_name is not None:
                c_name = None
                if hasattr(conn, "inputName"):
                    try:
                        c_name = conn.inputName()
                    except Exception:
                        c_name = None
                if c_name == input_name:
                    return conn
            elif input_index is not None and conn.inputIndex() == input_index:
                return conn
        return None

    def _snapshot_for_delete(self, node):
        parent = node.parent()
        parms = {}
        for parm in (node.parms() if hasattr(node, "parms") else ()):
            try:
                is_default = bool(parm.isAtDefault()) if hasattr(parm, "isAtDefault") else False
            except Exception:
                is_default = False
            if is_default:
                continue
            try:
                parms[parm.name()] = self._capture_parm(parm)
            except Exception:
                continue

        incoming = []
        try:
            conns = list(node.inputConnections())
        except Exception:
            conns = []
        if conns:
            for conn in conns:
                incoming.append((
                    conn.inputIndex(),
                    conn.inputNode(),
                    conn.outputIndex(),
                ))
        else:
            for idx, src in enumerate(node.inputs() if hasattr(node, "inputs") else ()):
                if src is not None:
                    incoming.append((idx, src, 0))

        outgoing = []
        if hasattr(node, "outputConnections"):
            try:
                for conn in node.outputConnections():
                    out_node = conn.outputNode()
                    if out_node is not None:
                        outgoing.append((out_node, conn.inputIndex(), conn.outputIndex()))
            except Exception:
                pass

        flags = {}
        for flag, method in (
            ("display", "isDisplayFlagSet"),
            ("render", "isRenderFlagSet"),
            ("bypass", "isBypassed"),
            ("template", "isTemplateFlagSet"),
        ):
            if hasattr(node, method):
                try:
                    flags[flag] = bool(getattr(node, method)())
                except Exception:
                    pass

        try:
            pos_val = node.position()
            position = tuple(pos_val() if callable(pos_val) else pos_val)
        except Exception:
            position = None

        return {
            "parent": parent,
            "name": node.name(),
            "type_name": node.type().name(),
            "position": position,
            "comment": node.comment() if hasattr(node, "comment") else "",
            "color": self._read_color(node),
            "flags": flags,
            "parms": parms,
            "incoming": incoming,
            "outgoing": outgoing,
        }

    def _preflight(self, scope, operations, allow_nested=False):
        if not isinstance(operations, list) or not operations:
            raise ValueError("operations must be a non-empty list")
        if len(operations) > 200:
            raise ValueError("A graph patch is limited to 200 operations")

        aliases: Dict[str, Any] = {}
        planned = []

        def resolve_or_defer(reference):
            if isinstance(reference, str) and reference.startswith("@"):
                if reference[1:] not in aliases:
                    raise ValueError("Unknown temporary alias: {}".format(reference))
                if aliases[reference[1:]] is None:
                    return None
            return self._resolve(reference, aliases, scope, allow_nested=allow_nested)

        reserved_by_parent: Dict[str, set] = {}

        def _reserved_for(parent_key, parent_node):
            if parent_key not in reserved_by_parent:
                names = set()
                if parent_node is not None and hasattr(parent_node, "children"):
                    try:
                        names = {child.name() for child in parent_node.children()}
                    except Exception:
                        names = set()
                reserved_by_parent[parent_key] = names
            return reserved_by_parent[parent_key]

        scope_key = self._node_path(scope)
        _reserved_for(scope_key, scope)

        for index, raw in enumerate(operations):
            if not isinstance(raw, dict):
                raise ValueError("Operation {} must be an object".format(index))
            op = raw.get("op")
            item = dict(raw)

            if op == "create":
                alias = raw.get("alias")
                node_type, name = raw.get("node_type"), raw.get("name")
                if not isinstance(alias, str) or not alias or alias in aliases:
                    raise ValueError("create requires a unique non-empty alias")
                if not isinstance(node_type, str) or not node_type:
                    raise ValueError("create requires node_type")

                parent_ref = raw.get("parent")
                if parent_ref is None:
                    parent_node = scope
                    parent_key = scope_key
                    deferred_parent = False
                elif isinstance(parent_ref, str) and parent_ref.startswith("@"):
                    if parent_ref[1:] not in aliases:
                        raise ValueError("Unknown parent alias: {}".format(parent_ref))
                    parent_node = aliases[parent_ref[1:]]
                    parent_key = parent_ref
                    deferred_parent = parent_node is None
                else:
                    if not allow_nested:
                        raise ValueError(
                            "Nested parent path requires allow_nested=True: {}".format(parent_ref)
                        )
                    parent_node = self._graph_node(parent_ref)
                    if not self._contained(parent_node, scope):
                        raise ValueError("Parent is outside patch scope: {}".format(parent_ref))
                    parent_key = self._node_path(parent_node)
                    deferred_parent = False

                reserved = _reserved_for(parent_key, parent_node)
                if name is not None and (not isinstance(name, str) or not name or name in reserved):
                    raise ValueError("create name must be unused within the parent")
                if name:
                    reserved.add(name)

                parameters = raw.get("parameters", {})
                if not isinstance(parameters, dict):
                    raise ValueError("create parameters must be an object")
                for parameter_value in parameters.values():
                    if isinstance(parameter_value, (tuple, list)):
                        for part in parameter_value:
                            self._validate_scalar(part)
                    else:
                        self._validate_scalar(parameter_value)

                position = raw.get("position")
                if position is not None and (
                    not isinstance(position, (tuple, list)) or len(position) != 2
                ):
                    raise ValueError("create position must be a two-value tuple")
                if position is not None:
                    for coordinate in position:
                        self._validate_scalar(coordinate)

                if raw.get("color") is not None:
                    self._validate_color(raw["color"])

                item["_parent_node"] = parent_node
                item["_deferred_parent"] = deferred_parent
                aliases[alias] = None  # Resolve references syntactically until apply.

            elif op == "set_parameters":
                is_future_alias = isinstance(raw.get("target"), str) and raw["target"].startswith("@")
                if is_future_alias:
                    alias_name = raw["target"][1:]
                    if alias_name not in aliases:
                        raise ValueError("Unknown temporary alias: {}".format(raw["target"]))
                    node = None
                else:
                    node = self._resolve(raw.get("target"), aliases, scope, allow_nested=allow_nested)
                values = raw.get("values")
                if not isinstance(values, dict) or not values:
                    raise ValueError("set_parameters requires a non-empty values object")
                checked = []
                for name, value in values.items():
                    if not isinstance(name, str):
                        raise ValueError("Parameter names must be strings")
                    if isinstance(value, (list, tuple)):
                        if node is None:
                            for part in value:
                                self._validate_scalar(part)
                            checked.append(("deferred_tuple", name, value, []))
                            continue
                        parm_tuple = self._parm_tuple(node, name)
                        if parm_tuple is None:
                            raise ValueError("Tuple parameter does not exist: {}".format(name))
                        components = list(parm_tuple)
                        if len(components) != len(value):
                            raise ValueError("Tuple length mismatch for {}".format(name))
                        for parm, part in zip(components, value):
                            self._validate_scalar(part)
                            self._check_parm(parm)
                        checked.append(("tuple", parm_tuple, value, components))
                    else:
                        self._validate_scalar(value)
                        if node is None:
                            checked.append(("deferred_scalar", name, value, []))
                            continue
                        parm = node.parm(name) if hasattr(node, "parm") else None
                        self._check_parm(parm)
                        checked.append(("scalar", parm, value, [parm]))
                item["_node"], item["_checked"] = node, checked

            elif op == "set_expression":
                node = resolve_or_defer(raw.get("target"))
                parm_name = raw.get("parameter")
                expression = raw.get("expression")
                language = str(raw.get("language", "hscript")).lower()
                if not isinstance(parm_name, str) or not parm_name:
                    raise ValueError("set_expression requires a parameter name")
                if not isinstance(expression, str):
                    raise ValueError("set_expression requires a string expression")
                if language not in ("hscript", "python"):
                    raise ValueError("set_expression language must be 'hscript' or 'python'")
                if node is not None:
                    parm = node.parm(parm_name) if hasattr(node, "parm") else None
                    self._check_parm_unlocked(parm)
                item.update(_node=node, _deferred_target=(node is None), _language=language)

            elif op == "set_ramp":
                node = resolve_or_defer(raw.get("target"))
                parm_name = raw.get("parameter")
                keys = raw.get("keys")
                values = raw.get("values")
                is_color = bool(raw.get("is_color", False))
                if not isinstance(parm_name, str) or not parm_name:
                    raise ValueError("set_ramp requires a parameter name")
                if not isinstance(keys, (list, tuple)) or not keys:
                    raise ValueError("set_ramp requires a non-empty keys list")
                if not isinstance(values, (list, tuple)) or len(values) != len(keys):
                    raise ValueError("set_ramp values must have the same length as keys")
                for k in keys:
                    self._validate_scalar(k)
                    if isinstance(k, bool) or not isinstance(k, (int, float)):
                        raise ValueError("set_ramp keys must be numeric")
                for val in values:
                    if is_color:
                        self._validate_color(val)
                    else:
                        self._validate_scalar(val)
                if node is not None:
                    parm = node.parm(parm_name) if hasattr(node, "parm") else None
                    self._check_parm_unlocked(parm)
                item.update(_node=node, _deferred_target=(node is None), _is_color=is_color)

            elif op == "set_multiparm":
                node = resolve_or_defer(raw.get("target"))
                parm_name = raw.get("parameter")
                instances = raw.get("instances")
                if not isinstance(parm_name, str) or not parm_name:
                    raise ValueError("set_multiparm requires a multiparm parameter name")
                if not isinstance(instances, list):
                    raise ValueError("set_multiparm requires an instances list")
                for entry in instances:
                    if not isinstance(entry, dict):
                        raise ValueError("Each multiparm instance must be an object")
                    for v in entry.values():
                        if isinstance(v, (list, tuple)):
                            for part in v:
                                self._validate_scalar(part)
                        else:
                            self._validate_scalar(v)
                if node is not None:
                    parm = node.parm(parm_name) if hasattr(node, "parm") else None
                    self._check_parm_unlocked(parm)
                item.update(_node=node, _deferred_target=(node is None))

            elif op in ("connect", "disconnect"):
                source = resolve_or_defer(raw.get("source")) if op == "connect" else None
                target = resolve_or_defer(raw.get("target"))
                slot = raw.get("input_index", 0)
                output_slot = raw.get("output_index", 0)
                if isinstance(slot, bool) or not isinstance(slot, int) or slot < 0:
                    raise ValueError("input_index must be a non-negative integer")
                if isinstance(output_slot, bool) or not isinstance(output_slot, int) or output_slot < 0:
                    raise ValueError("output_index must be a non-negative integer")
                try:
                    count = len(target.inputs())
                    if slot >= count:
                        count = max(count, int(target.type().maxNumInputs()))
                    if slot >= count:
                        raise ValueError("Input index {} is out of range".format(slot))
                except AttributeError:
                    pass
                item.update(
                    _source=source,
                    _node=target,
                    _slot=slot,
                    _output_slot=output_slot,
                    _deferred_source=(op == "connect" and source is None),
                    _deferred_target=(target is None),
                )

            elif op in ("connect_named", "disconnect_named"):
                source = resolve_or_defer(raw.get("source")) if op == "connect_named" else None
                target = resolve_or_defer(raw.get("target"))
                input_name = raw.get("input_name")
                output_name = raw.get("output_name")
                output_slot = raw.get("output_index", 0)
                if not isinstance(input_name, str) or not input_name:
                    raise ValueError("{} requires a non-empty input_name".format(op))
                if target is not None and not hasattr(target, "setNamedInput"):
                    raise ValueError("Target node does not support named inputs")
                item.update(
                    _source=source,
                    _node=target,
                    _input_name=input_name,
                    _output_name=output_name,
                    _output_slot=output_slot,
                    _deferred_source=(op == "connect_named" and source is None),
                    _deferred_target=(target is None),
                )

            elif op == "rename":
                node = resolve_or_defer(raw.get("target"))
                name = raw.get("name")
                if not isinstance(name, str) or not name or "/" in name:
                    raise ValueError("rename requires a valid node name")
                old_name = None
                parent_key = scope_key
                if node is not None:
                    old_name = node.name()
                    parent = node.parent()
                    if parent is not None:
                        parent_key = self._node_path(parent)
                        clash = parent.node(name) if hasattr(parent, "node") else None
                        if clash is not None and clash != node:
                            raise ValueError("Node name already exists: {}".format(name))
                reserved = _reserved_for(parent_key, node.parent() if node is not None else scope)
                if name in reserved and name != old_name:
                    raise ValueError("Node name already reserved in scope: {}".format(name))
                if old_name:
                    reserved.discard(old_name)
                reserved.add(name)
                item["_node"], item["_deferred_target"] = node, node is None

            elif op == "delete":
                node = resolve_or_defer(raw.get("target"))
                if node is not None:
                    parent = node.parent()
                    p_key = self._node_path(parent) if parent is not None else scope_key
                    _reserved_for(p_key, parent).discard(node.name())
                item["_node"], item["_deferred_target"] = node, node is None

            elif op == "set_flags":
                node = resolve_or_defer(raw.get("target"))
                flags = raw.get("flags")
                supported = {"display", "render", "bypass", "template"}
                if not isinstance(flags, dict) or not flags or set(flags) - supported:
                    raise ValueError("set_flags accepts display, render, bypass, and template booleans")
                if any(not isinstance(value, bool) for value in flags.values()):
                    raise ValueError("Flag values must be booleans")
                item["_node"], item["_deferred_target"] = node, node is None

            elif op == "set_comment":
                node = resolve_or_defer(raw.get("target"))
                if not isinstance(raw.get("comment"), str):
                    raise ValueError("set_comment requires a string comment")
                item["_node"], item["_deferred_target"] = node, node is None

            elif op == "set_position":
                node = resolve_or_defer(raw.get("target"))
                position = raw.get("position")
                if not isinstance(position, (list, tuple)) or len(position) != 2:
                    raise ValueError("set_position requires a two-value position")
                for coordinate in position:
                    self._validate_scalar(coordinate)
                item["_node"], item["_deferred_target"] = node, node is None

            elif op == "set_color":
                node = resolve_or_defer(raw.get("target"))
                self._validate_color(raw.get("color"))
                item["_node"], item["_deferred_target"] = node, node is None

            elif op == "create_network_box":
                node_refs = raw.get("nodes") or []
                if not isinstance(node_refs, list):
                    raise ValueError("create_network_box nodes must be a list")
                if raw.get("color") is not None:
                    self._validate_color(raw["color"])
                resolved_members = []
                for ref in node_refs:
                    if isinstance(ref, str) and ref.startswith("@"):
                        if ref[1:] not in aliases:
                            raise ValueError("Unknown temporary alias: {}".format(ref))
                        resolved_members.append(("alias", ref[1:]))
                    else:
                        resolved_members.append(
                            ("node", self._resolve(ref, aliases, scope, allow_nested=allow_nested))
                        )
                item["_members"] = resolved_members

            elif op == "create_sticky_note":
                if not isinstance(raw.get("text"), str):
                    raise ValueError("create_sticky_note requires a string text")
                if raw.get("color") is not None:
                    self._validate_color(raw["color"])
                for field_name in ("position", "size"):
                    vec = raw.get(field_name)
                    if vec is not None:
                        if not isinstance(vec, (list, tuple)) or len(vec) != 2:
                            raise ValueError("{} must be a 2-value list".format(field_name))
                        for c in vec:
                            self._validate_scalar(c)

            else:
                raise ValueError("Unsupported graph operation: {}".format(op))

            planned.append(item)
        return planned

    def _resolve_planned_alias(self, value, aliases):
        if isinstance(value, str) and value.startswith("@"):
            return aliases[value[1:]]
        return value

    @staticmethod
    def _set_flag(node, flag, value):
        method = {
            "display": "setDisplayFlag",
            "render": "setRenderFlag",
            "bypass": "bypass",
            "template": "setTemplateFlag",
        }[flag]
        getattr(node, method)(value)

    def _undo_group(self, h, label=None):
        undos = getattr(h, "undos", None)
        if undos is not None and hasattr(undos, "group"):
            return undos.group(str(label or "HoudiniLens graph patch"))
        return contextlib.nullcontext()

    def _rollback_journal(self, journal):
        errors = []
        for entry in reversed(journal):
            try:
                kind = entry[0]
                if kind == "created":
                    entry[1].destroy()
                elif kind == "created_item":
                    entry[1].destroy()
                elif kind == "parms":
                    for parm, state in entry[1]:
                        self._restore_parm(parm, state)
                elif kind == "multiparm":
                    _, node, count_parm, old_count, old_instances = entry
                    count_parm.set(old_count)
                    for parm, state in old_instances:
                        self._restore_parm(parm, state)
                elif kind == "input":
                    _, node, slot, old, old_output_slot = entry
                    try:
                        node.setInput(slot, old, old_output_slot)
                    except TypeError:
                        node.setInput(slot, old)
                elif kind == "named_input":
                    _, node, input_name, old_src, old_output = entry
                    if old_src is None:
                        node.setNamedInput(input_name, None, 0)
                    else:
                        node.setNamedInput(input_name, old_src, old_output)
                elif kind == "deleted":
                    snap = entry[1]
                    restored = snap["parent"].createNode(snap["type_name"], snap["name"])
                    if snap["position"] is not None and hasattr(restored, "setPosition"):
                        restored.setPosition(snap["position"])
                    if snap["comment"] and hasattr(restored, "setComment"):
                        restored.setComment(snap["comment"])
                    if snap["color"] is not None and hasattr(restored, "setColor"):
                        restored.setColor(self._make_color(snap["color"]))
                    for pname, pstate in snap["parms"].items():
                        parm = restored.parm(pname) if hasattr(restored, "parm") else None
                        if parm is not None:
                            self._restore_parm(parm, pstate)
                    for flag, val in snap["flags"].items():
                        self._set_flag(restored, flag, val)
                    for slot, src, out_idx in snap["incoming"]:
                        try:
                            restored.setInput(slot, src, out_idx)
                        except TypeError:
                            restored.setInput(slot, src)
                    for out_node, in_idx, out_idx in snap["outgoing"]:
                        try:
                            out_node.setInput(in_idx, restored, out_idx)
                        except TypeError:
                            out_node.setInput(in_idx, restored)
                elif kind == "rename":
                    entry[1].setName(entry[2])
                elif kind == "flags":
                    prior = list(entry[1].values())
                    all_flags = {flag for _node, values in prior for flag in values}
                    for flag in all_flags:
                        for node, _values in prior:
                            self._set_flag(node, flag, False)
                        for node, values in prior:
                            if values.get(flag):
                                self._set_flag(node, flag, True)
                elif kind == "comment":
                    entry[1].setComment(entry[2])
                elif kind == "position":
                    entry[1].setPosition(entry[2])
                elif kind == "color":
                    if entry[2] is not None and hasattr(entry[1], "setColor"):
                        entry[1].setColor(self._make_color(entry[2]))
            except Exception as rollback_exc:
                errors.append(str(rollback_exc))
        return errors

    @contextlib.contextmanager
    def _patch_undo_group(self, h, journal, rollback_result, label=None):
        with self._undo_group(h, label=label):
            try:
                yield
            except Exception:
                rollback_result.extend(self._rollback_journal(journal))
                raise

    def _manual_update(self, h):
        setting = getattr(h, "updateModeSetting", None)
        setter = getattr(h, "setUpdateModeSetting", None)
        if setting is None or setter is None:
            return None
        try:
            previous = setting()
            modes = getattr(h, "updateMode", None)
            manual = getattr(modes, "Manual", None) if modes is not None else None
            if manual is not None:
                setter(manual)
            return previous
        except Exception:
            return None

    def _expire_key(self, key):
        digest = hashlib.sha256(str(key).encode("utf-8")).digest()
        bits = self._EXPIRED_BITS
        bitmap = self._graph_expired_bits()
        for offset in (0, 4, 8):
            bit = int.from_bytes(digest[offset:offset + 4], "big") % bits
            bitmap[bit // 8] |= 1 << (bit % 8)

    def _possibly_expired(self, key):
        digest = hashlib.sha256(str(key).encode("utf-8")).digest()
        bitmap = self._graph_expired_bits()
        return all(
            bitmap[(bit := int.from_bytes(digest[offset:offset + 4], "big") % self._EXPIRED_BITS) // 8]
            & (1 << (bit % 8))
            for offset in (0, 4, 8)
        )

    def _store_patch_record(self, record):
        records = self._graph_records()
        records[record["operation_id"]] = record
        while len(records) > self.MAX_PATCH_RECORDS:
            old_id, old = records.popitem(last=False)
            key = old.get("idempotency_key")
            if key:
                self._graph_keys().pop(key, None)
                self._expire_key(key)

    def apply_graph_patch(
        self,
        scope_path,
        operations,
        expected_revision=None,
        idempotency_key=None,
        dry_run=False,
        allow_nested=False,
        undo_label=None,
        authorization=None,
    ):
        operation_id = str(uuid.uuid4())
        payload = json.dumps(
            {
                "scope": scope_path,
                "operations": operations,
                "expected_revision": expected_revision,
                "dry_run": dry_run,
                "allow_nested": allow_nested,
            },
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        payload_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if idempotency_key is not None:
            if not isinstance(idempotency_key, str) or not 1 <= len(idempotency_key) <= 128:
                return {
                    "state": "preflight_failed",
                    "operation_id": operation_id,
                    "error": "idempotency_key must be a string of 1–128 characters",
                }
            existing = self._graph_keys().get(idempotency_key)
            if existing:
                if existing["payload_hash"] != payload_hash:
                    return {
                        "state": "conflict",
                        "operation_id": existing["operation_id"],
                        "error": "idempotency_key was already used with a different payload",
                    }
                return dict(self.get_patch_status(existing["operation_id"]), replayed=True)
            if self._possibly_expired(idempotency_key):
                return {
                    "state": "conflict",
                    "operation_id": operation_id,
                    "error": "idempotency_key has expired from the bounded ledger; refusing to reapply",
                }

        rev_depth = "recursive" if allow_nested else "direct_children"
        try:
            scope = self._graph_node(scope_path)
            current_info = self._read_revision(scope_path, depth=rev_depth)
            current = current_info["revision"]
            expected = (
                expected_revision.get("revision")
                if isinstance(expected_revision, dict)
                else expected_revision
            )
            if expected is not None and current != expected:
                result = {
                    "state": "conflict",
                    "operation_id": operation_id,
                    "revision": current,
                    "changed_paths": [],
                    "error": "Graph revision does not match expected_revision",
                }
                return self._finish_patch(result, idempotency_key, payload_hash)
            planned = self._preflight(scope, operations, allow_nested=allow_nested)
            if hasattr(self, "_check_graph_patch_protection"):
                self._check_graph_patch_protection(scope_path, planned, authorization=authorization)
        except Exception as exc:
            result = {
                "state": "preflight_failed",
                "operation_id": operation_id,
                "revision": self._safe_revision(scope_path, depth=rev_depth),
                "changed_paths": [],
                "error": str(exc),
            }
            return self._finish_patch(result, idempotency_key, payload_hash)

        if dry_run:
            return {
                "state": "preflight_passed",
                "operation_id": operation_id,
                "revision": current,
                "changed_paths": [],
                "operation_count": len(planned),
            }

        h = self._graph_hou()
        journal = []
        changed = []
        aliases = {}
        rollback_holder = []
        effective_undo_label = str(undo_label or f"HoudiniLens Patch: {scope_path}")
        has_undo_group = bool(
            h is not None
            and getattr(h, "undos", None) is not None
            and callable(getattr(h.undos, "group", None))
        )
        previous_update = self._manual_update(h) if h is not None else None
        try:
            with self._patch_undo_group(h, journal, rollback_holder, label=effective_undo_label):
                for item in planned:
                    op = item["op"]
                    if op == "create":
                        parent = (
                            aliases[item["parent"][1:]]
                            if item.get("_deferred_parent")
                            else item.get("_parent_node") or scope
                        )
                        node = parent.createNode(item["node_type"], item.get("name") or "")
                        aliases[item["alias"]] = node
                        journal.append(("created", node))
                        changed.append(self._node_path(node))
                        if item.get("position") is not None:
                            node.setPosition(tuple(item["position"]))
                        if item.get("color") is not None and hasattr(node, "setColor"):
                            node.setColor(self._make_color(item["color"]))
                        for name, value in item.get("parameters", {}).items():
                            if isinstance(value, (list, tuple)):
                                parm_tuple = self._parm_tuple(node, name)
                                if parm_tuple is None:
                                    raise ValueError(
                                        "Tuple parameter does not exist on created node: {}".format(name)
                                    )
                                components = list(parm_tuple)
                                if len(components) != len(value):
                                    raise ValueError("Tuple length mismatch for {}".format(name))
                                for parm in components:
                                    self._check_parm(parm)
                                self._set_tuple(parm_tuple, value)
                            else:
                                parm = node.parm(name) if hasattr(node, "parm") else None
                                self._check_parm(parm)
                                self._set_parm(parm, value)

                    elif op == "set_parameters":
                        node = (
                            aliases[item["target"][1:]]
                            if str(item["target"]).startswith("@")
                            else item["_node"]
                        )
                        for kind, parm_or_tuple, value, parms in item["_checked"]:
                            if kind.startswith("deferred_"):
                                if kind == "deferred_tuple":
                                    parm_or_tuple = self._parm_tuple(node, parm_or_tuple)
                                    if parm_or_tuple is None or len(list(parm_or_tuple)) != len(value):
                                        raise ValueError("Tuple parameter missing or length mismatch")
                                    parms = list(parm_or_tuple)
                                else:
                                    parm_or_tuple = node.parm(parm_or_tuple)
                                    parms = [parm_or_tuple]
                                for parm in parms:
                                    self._check_parm(parm)
                                kind = "tuple" if kind == "deferred_tuple" else "scalar"
                            states = [(parm, self._capture_parm(parm)) for parm in parms]
                            journal.append(("parms", states))
                            if kind == "tuple":
                                self._set_tuple(parm_or_tuple, value)
                            else:
                                self._set_parm(parm_or_tuple, value)
                        changed.append(self._node_path(node))

                    elif op == "set_expression":
                        node = aliases[item["target"][1:]] if item.get("_deferred_target") else item["_node"]
                        parm = self._check_parm_unlocked(node.parm(item["parameter"]))
                        journal.append(("parms", [(parm, self._capture_parm(parm))]))
                        parm.setExpression(
                            item["expression"],
                            language=self._resolve_expr_language(item["_language"]),
                        )
                        changed.append(self._node_path(node))

                    elif op == "set_ramp":
                        node = aliases[item["target"][1:]] if item.get("_deferred_target") else item["_node"]
                        parm = self._check_parm_unlocked(node.parm(item["parameter"]))
                        journal.append(("parms", [(parm, self._capture_ramp(parm))]))
                        keys = tuple(float(k) for k in item["keys"])
                        basis = self._resolve_ramp_basis(item.get("basis", "Linear"), len(keys))
                        values = tuple(
                            tuple(float(c) for c in v) if item["_is_color"] else float(v)
                            for v in item["values"]
                        )
                        ramp_cls = getattr(h, "Ramp", None) if h is not None else None
                        if callable(ramp_cls):
                            parm.set(ramp_cls(basis, keys, values))
                        else:
                            parm.set({"basis": basis, "keys": keys, "values": values})
                        changed.append(self._node_path(node))

                    elif op == "set_multiparm":
                        node = aliases[item["target"][1:]] if item.get("_deferred_target") else item["_node"]
                        count_parm = self._check_parm_unlocked(node.parm(item["parameter"]))
                        old_count = int(count_parm.eval())
                        old_instances = []
                        instances = item["instances"]
                        # Capture existing values for all touched instance keys.
                        all_templates = set()
                        for entry in instances:
                            all_templates.update(entry.keys())
                        for idx in range(1, max(old_count, len(instances)) + 1):
                            for tmpl in all_templates:
                                concrete = tmpl.replace("#", str(idx))
                                p = node.parm(concrete) if hasattr(node, "parm") else None
                                if p is not None:
                                    old_instances.append((p, self._capture_parm(p)))
                        journal.append(("multiparm", node, count_parm, old_count, old_instances))
                        count_parm.set(len(instances))
                        for idx, entry in enumerate(instances, start=1):
                            for tmpl, value in entry.items():
                                concrete = tmpl.replace("#", str(idx))
                                if isinstance(value, (list, tuple)):
                                    pt = self._parm_tuple(node, concrete)
                                    if pt is None:
                                        raise ValueError(
                                            "Multiparm tuple does not exist: {}".format(concrete)
                                        )
                                    self._set_tuple(pt, value)
                                else:
                                    p = node.parm(concrete) if hasattr(node, "parm") else None
                                    if p is None:
                                        raise ValueError(
                                            "Multiparm parameter does not exist: {}".format(concrete)
                                        )
                                    self._set_parm(p, value)
                        changed.append(self._node_path(node))

                    elif op in ("connect", "disconnect"):
                        node = (
                            aliases[item["target"][1:]]
                            if item.get("_deferred_target")
                            else item["_node"]
                        )
                        slot = item["_slot"]
                        old_inputs = list(node.inputs())
                        old = old_inputs[slot] if slot < len(old_inputs) else None
                        old_output_slot = 0
                        conn = self._find_input_connection(node, input_index=slot)
                        if conn is not None:
                            old_output_slot = conn.outputIndex()
                        journal.append(("input", node, slot, old, old_output_slot))
                        source = item.get("_source")
                        if item.get("_deferred_source"):
                            source = aliases[item["source"][1:]]
                        try:
                            node.setInput(
                                slot,
                                source if op == "connect" else None,
                                item.get("_output_slot", 0) if op == "connect" else 0,
                            )
                        except TypeError:
                            node.setInput(slot, source if op == "connect" else None)
                        changed.append(self._node_path(node))

                    elif op in ("connect_named", "disconnect_named"):
                        node = (
                            aliases[item["target"][1:]]
                            if item.get("_deferred_target")
                            else item["_node"]
                        )
                        input_name = item["_input_name"]
                        old_conn = self._find_input_connection(node, input_name=input_name)
                        old_src = old_conn.inputNode() if old_conn is not None else None
                        old_out = (
                            old_conn.outputName()
                            if old_conn is not None and hasattr(old_conn, "outputName")
                            else (old_conn.outputIndex() if old_conn is not None else 0)
                        )
                        journal.append(("named_input", node, input_name, old_src, old_out))
                        if op == "disconnect_named":
                            node.setNamedInput(input_name, None, 0)
                        else:
                            source = (
                                aliases[item["source"][1:]]
                                if item.get("_deferred_source")
                                else item.get("_source")
                            )
                            if item.get("_output_name") is not None:
                                node.setNamedInput(input_name, source, item["_output_name"])
                            else:
                                node.setNamedInput(input_name, source, int(item.get("_output_slot", 0)))
                        changed.append(self._node_path(node))

                    elif op == "rename":
                        node = (
                            aliases[item["target"][1:]]
                            if item.get("_deferred_target")
                            else item["_node"]
                        )
                        old = node.name()
                        journal.append(("rename", node, old))
                        node.setName(item["name"])
                        changed.append(self._node_path(node))

                    elif op == "delete":
                        node = (
                            aliases[item["target"][1:]]
                            if item.get("_deferred_target")
                            else item["_node"]
                        )
                        old_path = self._node_path(node)
                        snap = self._snapshot_for_delete(node)
                        node.destroy()
                        journal.append(("deleted", snap))
                        changed.append(old_path)

                    elif op == "set_flags":
                        node = (
                            aliases[item["target"][1:]]
                            if item.get("_deferred_target")
                            else item["_node"]
                        )
                        before = {}
                        affected = [node]
                        if set(item["flags"]) & {"display", "render"}:
                            parent = node.parent() if hasattr(node, "parent") and node.parent() is not None else scope
                            affected.extend(child for child in parent.children() if child != node)
                        query_map = {
                            "display": "isDisplayFlagSet",
                            "render": "isRenderFlagSet",
                            "bypass": "isBypassed",
                            "template": "isTemplateFlagSet",
                        }
                        for affected_node in affected:
                            before[self._node_path(affected_node)] = (
                                affected_node,
                                {
                                    flag: bool(getattr(affected_node, query_map[flag])())
                                    for flag in item["flags"]
                                    if hasattr(affected_node, query_map[flag])
                                },
                            )
                        journal.append(("flags", before))
                        for flag, value in item["flags"].items():
                            self._set_flag(node, flag, value)
                        changed.append(self._node_path(node))

                    elif op == "set_comment":
                        node = (
                            aliases[item["target"][1:]]
                            if item.get("_deferred_target")
                            else item["_node"]
                        )
                        old = node.comment()
                        journal.append(("comment", node, old))
                        node.setComment(item["comment"])
                        changed.append(self._node_path(node))

                    elif op == "set_position":
                        node = (
                            aliases[item["target"][1:]]
                            if item.get("_deferred_target")
                            else item["_node"]
                        )
                        pos_val = node.position()
                        old = tuple(pos_val() if callable(pos_val) else pos_val)
                        journal.append(("position", node, old))
                        node.setPosition(tuple(item["position"]))
                        changed.append(self._node_path(node))

                    elif op == "set_color":
                        node = (
                            aliases[item["target"][1:]]
                            if item.get("_deferred_target")
                            else item["_node"]
                        )
                        old_color = self._read_color(node)
                        journal.append(("color", node, old_color))
                        node.setColor(self._make_color(item["color"]))
                        changed.append(self._node_path(node))

                    elif op == "create_network_box":
                        box = scope.createNetworkBox(item.get("name")) if item.get("name") else scope.createNetworkBox()
                        journal.append(("created_item", box))
                        if item.get("comment"):
                            box.setComment(item["comment"])
                        if item.get("color") is not None and hasattr(box, "setColor"):
                            box.setColor(self._make_color(item["color"]))
                        for kind, ref in item.get("_members", []):
                            member = aliases[ref] if kind == "alias" else ref
                            box.addNode(member)
                        if hasattr(box, "fitAroundContents"):
                            box.fitAroundContents()
                        changed.append(
                            "{}#box:{}".format(self._node_path(scope), getattr(box, "name", lambda: "box")())
                        )

                    elif op == "create_sticky_note":
                        note = scope.createStickyNote(item.get("name")) if item.get("name") else scope.createStickyNote()
                        journal.append(("created_item", note))
                        note.setText(item["text"])
                        if item.get("position") is not None and hasattr(note, "setPosition"):
                            note.setPosition(tuple(item["position"]))
                        if item.get("size") is not None and hasattr(note, "setSize"):
                            note.setSize(tuple(item["size"]))
                        if item.get("color") is not None and hasattr(note, "setColor"):
                            note.setColor(self._make_color(item["color"]))
                        changed.append(
                            "{}#note:{}".format(self._node_path(scope), getattr(note, "name", lambda: "note")())
                        )

                # Observe the committed state while still inside the recovery
                # boundary; a snapshot failure must not leave silent edits.
                resulting_revision = self._read_revision(scope_path, depth=rev_depth)["revision"]
            result = {
                "state": "applied",
                "operation_id": operation_id,
                "revision": resulting_revision,
                "changed_paths": list(dict.fromkeys(changed)),
                "recovery": "journaled",
            }
            if has_undo_group:
                result["undo_group"] = effective_undo_label
        except Exception as exc:
            rollback_errors = rollback_holder
            recovered_revision = self._safe_revision(scope_path, depth=rev_depth)
            recovered = not rollback_errors and recovered_revision == current
            state = "rolled_back" if recovered else "partial"
            result = {
                "state": state,
                "operation_id": operation_id,
                "revision": recovered_revision,
                "changed_paths": list(dict.fromkeys(changed)),
                "error": str(exc),
                "rollback_errors": rollback_errors,
                "recovery": "complete" if recovered else "incomplete",
            }
        finally:
            if previous_update is not None:
                try:
                    h.setUpdateModeSetting(previous_update)
                except Exception:
                    pass
        return self._finish_patch(result, idempotency_key, payload_hash)

    def _safe_revision(self, scope_path, depth="direct_children"):
        try:
            return self._read_revision(scope_path, depth=depth)["revision"]
        except Exception:
            return None

    def _finish_patch(self, result, key, payload_hash):
        record = dict(result)
        record["idempotency_key"] = key
        record["payload_hash"] = payload_hash
        self._store_patch_record(record)
        if key:
            self._graph_keys()[key] = {
                "operation_id": result["operation_id"],
                "payload_hash": payload_hash,
            }
        return dict(result)

    def get_patch_status(self, operation_id):
        record = self._graph_records().get(operation_id)
        if record is None:
            return {
                "state": "unknown",
                "operation_id": operation_id,
                "error": "Patch operation is not retained",
            }
        return {
            key: value
            for key, value in record.items()
            if key not in {"idempotency_key", "payload_hash"}
        }
