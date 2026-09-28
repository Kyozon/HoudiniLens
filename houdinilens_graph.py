"""Scoped, recoverable graph patches for the in-process Houdini server.

The implementation deliberately edits only ordinary node graph state.  It does
not promise to reverse callbacks or other external effects caused by Houdini.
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
    """Mixin providing a shallow graph revision and conservative patch kernel."""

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
            return {str(k): GraphPatchMixin._json_value(v) for k, v in sorted(value.items(), key=lambda p: str(p[0]))}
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
            for label, method in (("time", "time"), ("value", "value"),
                                  ("expression", "expression"), ("is_expression", "isExpression"),
                                  ("interpolation", "interpolation")):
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

    def _shallow_snapshot(self, scope):
        """Fingerprint the scope and its direct children; never descend recursively."""
        nodes = [scope]
        try:
            nodes.extend(scope.children())
        except Exception:
            pass
        entries = []
        for node in nodes:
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
                connections = sorted((connection.inputIndex(), self._node_path(connection.inputNode()),
                                      connection.outputIndex()) for connection in node.inputConnections())
                if connections:
                    inputs = connections
            except Exception:
                pass
            flags = {}
            for flag, method in (("display", "isDisplayFlagSet"), ("render", "isRenderFlagSet"),
                                 ("bypass", "isBypassed"), ("selected", "isSelected"),
                                 ("template", "isTemplateFlagSet")):
                try:
                    flags[flag] = bool(getattr(node, method)())
                except Exception:
                    continue
            try:
                comment = node.comment()
            except Exception:
                comment = ""
            try:
                position = self._json_value(node.position())
            except Exception:
                position = None
            entries.append({"path": path, "session_id": node_session_id,
                            "type": self._type_name(node), "parms": parms,
                            "inputs": inputs, "flags": flags, "comment": str(comment),
                            "position": position})
        return entries

    def get_graph_revision(self, path):
        scope = self._graph_node(path)
        encoded = json.dumps(self._shallow_snapshot(scope), sort_keys=True, separators=(",", ":"), default=str)
        digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        return {"path": self._node_path(scope), "revision": "{}:{}:{}".format(
            self._graph_session(), self._node_path(scope), digest), "scope": "direct_children"}

    def _resolve(self, reference, aliases, scope):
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
            raise ValueError("Patch operations address direct children, not the scope node")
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
                raise ValueError("Referenced parameters are not writable through graph patches: {}".format(parm.name()))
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
                raise ValueError("Animated parameters are not supported by this patch kernel: {}".format(parm.name()))
        except AttributeError:
            pass
        return template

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

    def _restore_parm(self, parm, state):
        mode, value = state[:2]
        if mode == "value":
            self._set_parm(parm, value)
        else:
            parm.setExpression(value, language=state[2])

    def _preflight(self, scope, operations):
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
            return self._resolve(reference, aliases, scope)
        reserved_names = set()
        try:
            reserved_names = {child.name() for child in scope.children()}
        except Exception:
            pass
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
                if name is not None and (not isinstance(name, str) or not name or name in reserved_names):
                    raise ValueError("create name must be unused within the scope")
                if name:
                    reserved_names.add(name)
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
                if position is not None and (not isinstance(position, (tuple, list)) or len(position) != 2):
                    raise ValueError("create position must be a two-value tuple")
                if position is not None:
                    for coordinate in position:
                        self._validate_scalar(coordinate)
                aliases[alias] = None  # Resolve references syntactically until apply.
            elif op == "set_parameters":
                is_future_alias = isinstance(raw.get("target"), str) and raw["target"].startswith("@")
                if is_future_alias:
                    alias_name = raw["target"][1:]
                    if alias_name not in aliases:
                        raise ValueError("Unknown temporary alias: {}".format(raw["target"]))
                    node = None
                else:
                    node = self._resolve(raw.get("target"), aliases, scope)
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
                        # Unconnected trailing inputs can exceed inputs() on some HOM node types.
                        count = max(count, int(target.type().maxNumInputs()))
                    if slot >= count:
                        raise ValueError("Input index {} is out of range".format(slot))
                except AttributeError:
                    pass
                item.update(_source=source, _node=target, _slot=slot, _output_slot=output_slot,
                            _deferred_source=(op == "connect" and source is None),
                            _deferred_target=(target is None))
            elif op == "rename":
                node = resolve_or_defer(raw.get("target"))
                name = raw.get("name")
                if not isinstance(name, str) or not name or "/" in name:
                    raise ValueError("rename requires a valid node name")
                old_name = None
                if node is not None:
                    old_name = node.name()
                    parent = node.parent()
                    clash = parent.node(name) if hasattr(parent, "node") else None
                    if clash is not None and clash != node:
                        raise ValueError("Node name already exists: {}".format(name))
                if name in reserved_names and name != old_name:
                    raise ValueError("Node name already reserved in scope: {}".format(name))
                if old_name:
                    reserved_names.discard(old_name)
                reserved_names.add(name)
                item["_node"], item["_deferred_target"] = node, node is None
            elif op == "set_flags":
                node = resolve_or_defer(raw.get("target"))
                flags = raw.get("flags")
                supported = {"display", "render", "bypass", "template"}
                if not isinstance(flags, dict) or not flags or set(flags) - supported:
                    raise ValueError("set_flags accepts display, render, and bypass booleans")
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
        method = {"display": "setDisplayFlag", "render": "setRenderFlag", "bypass": "bypass",
                  "template": "setTemplateFlag"}[flag]
        getattr(node, method)(value)

    def _undo_group(self, h):
        undos = getattr(h, "undos", None)
        if undos is not None and hasattr(undos, "group"):
            return undos.group("HoudiniLens graph patch")
        return contextlib.nullcontext()

    def _rollback_journal(self, journal):
        errors = []
        for entry in reversed(journal):
            try:
                kind = entry[0]
                if kind == "created":
                    entry[1].destroy()
                elif kind == "parms":
                    for parm, state in entry[1]:
                        self._restore_parm(parm, state)
                elif kind == "input":
                    _, node, slot, old, old_output_slot = entry
                    try:
                        node.setInput(slot, old, old_output_slot)
                    except TypeError:
                        node.setInput(slot, old)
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
            except Exception as rollback_exc:
                errors.append(str(rollback_exc))
        return errors

    @contextlib.contextmanager
    def _patch_undo_group(self, h, journal, rollback_result):
        with self._undo_group(h):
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
        return all(bitmap[(bit := int.from_bytes(digest[offset:offset + 4], "big") % self._EXPIRED_BITS) // 8]
                   & (1 << (bit % 8)) for offset in (0, 4, 8))

    def _store_patch_record(self, record):
        records = self._graph_records()
        records[record["operation_id"]] = record
        while len(records) > self.MAX_PATCH_RECORDS:
            old_id, old = records.popitem(last=False)
            key = old.get("idempotency_key")
            if key:
                self._graph_keys().pop(key, None)
                self._expire_key(key)

    def apply_graph_patch(self, scope_path, operations, expected_revision=None,
                          idempotency_key=None, dry_run=False):
        operation_id = str(uuid.uuid4())
        payload = json.dumps({"scope": scope_path, "operations": operations,
                              "expected_revision": expected_revision, "dry_run": dry_run}, sort_keys=True,
                             separators=(",", ":"), default=str)
        payload_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if idempotency_key is not None:
            if not isinstance(idempotency_key, str) or not 1 <= len(idempotency_key) <= 128:
                return {"state": "preflight_failed", "operation_id": operation_id,
                        "error": "idempotency_key must be a string of 1–128 characters"}
            existing = self._graph_keys().get(idempotency_key)
            if existing:
                if existing["payload_hash"] != payload_hash:
                    return {"state": "conflict", "operation_id": existing["operation_id"],
                            "error": "idempotency_key was already used with a different payload"}
                return dict(self.get_patch_status(existing["operation_id"]), replayed=True)
            if self._possibly_expired(idempotency_key):
                return {"state": "conflict", "operation_id": operation_id,
                        "error": "idempotency_key has expired from the bounded ledger; refusing to reapply"}
        try:
            scope = self._graph_node(scope_path)
            current_info = self.get_graph_revision(scope_path)
            current = current_info["revision"]
            expected = expected_revision.get("revision") if isinstance(expected_revision, dict) else expected_revision
            if expected is not None and current != expected:
                result = {"state": "conflict", "operation_id": operation_id,
                          "revision": current, "changed_paths": [],
                          "error": "Graph revision does not match expected_revision"}
                return self._finish_patch(result, idempotency_key, payload_hash)
            planned = self._preflight(scope, operations)
        except Exception as exc:
            result = {"state": "preflight_failed", "operation_id": operation_id,
                      "revision": self._safe_revision(scope_path), "changed_paths": [],
                      "error": str(exc)}
            return self._finish_patch(result, idempotency_key, payload_hash)
        if dry_run:
            result = {"state": "preflight_passed", "operation_id": operation_id,
                      "revision": current, "changed_paths": [], "operation_count": len(planned)}
            return result

        h = self._graph_hou()
        journal = []
        changed = []
        aliases = {}
        rollback_holder = []
        previous_update = self._manual_update(h) if h is not None else None
        try:
            with self._patch_undo_group(h, journal, rollback_holder):
                for item in planned:
                    op = item["op"]
                    if op == "create":
                        node = scope.createNode(item["node_type"], item.get("name") or "")
                        # Some Houdini versions auto-name when an empty name is supplied.
                        aliases[item["alias"]] = node
                        journal.append(("created", node))
                        changed.append(self._node_path(node))
                        if item.get("position") is not None:
                            node.setPosition(tuple(item["position"]))
                        for name, value in item.get("parameters", {}).items():
                            if isinstance(value, (list, tuple)):
                                parm_tuple = self._parm_tuple(node, name)
                                if parm_tuple is None:
                                    raise ValueError("Tuple parameter does not exist on created node: {}".format(name))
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
                        node = aliases[item["target"][1:]] if str(item["target"]).startswith("@") else item["_node"]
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
                    elif op in ("connect", "disconnect"):
                        node = (aliases[item["target"][1:]] if item.get("_deferred_target")
                                else item["_node"])
                        slot = item["_slot"]
                        old_inputs = list(node.inputs())
                        old = old_inputs[slot] if slot < len(old_inputs) else None
                        old_output_slot = 0
                        try:
                            for connection in node.inputConnections():
                                if connection.inputIndex() == slot:
                                    old_output_slot = connection.outputIndex()
                                    break
                        except Exception:
                            pass
                        journal.append(("input", node, slot, old, old_output_slot))
                        source = item.get("_source")
                        if item.get("_deferred_source"):
                            source = aliases[item["source"][1:]]
                        try:
                            node.setInput(slot, source if op == "connect" else None,
                                          item.get("_output_slot", 0) if op == "connect" else 0)
                        except TypeError:
                            node.setInput(slot, source if op == "connect" else None)
                        changed.append(self._node_path(node))
                    elif op == "rename":
                        node = aliases[item["target"][1:]] if item.get("_deferred_target") else item["_node"]
                        node, old = node, node.name()
                        journal.append(("rename", node, old))
                        node.setName(item["name"])
                        changed.extend([self._node_path(node)])
                    elif op == "set_flags":
                        node = aliases[item["target"][1:]] if item.get("_deferred_target") else item["_node"]
                        before = {}
                        affected = [node]
                        if set(item["flags"]) & {"display", "render"}:
                            affected.extend(child for child in scope.children() if child != node)
                        query_map = {"display": "isDisplayFlagSet", "render": "isRenderFlagSet",
                                     "bypass": "isBypassed", "template": "isTemplateFlagSet"}
                        for affected_node in affected:
                            before[self._node_path(affected_node)] = (affected_node, {
                                flag: bool(getattr(affected_node, query_map[flag])())
                                for flag in item["flags"]
                                if hasattr(affected_node, query_map[flag])
                            })
                        journal.append(("flags", before))
                        for flag, value in item["flags"].items():
                            self._set_flag(node, flag, value)
                        changed.append(self._node_path(node))
                    elif op == "set_comment":
                        node = aliases[item["target"][1:]] if item.get("_deferred_target") else item["_node"]
                        node, old = node, node.comment()
                        journal.append(("comment", node, old))
                        node.setComment(item["comment"])
                        changed.append(self._node_path(node))
                    elif op == "set_position":
                        node = aliases[item["target"][1:]] if item.get("_deferred_target") else item["_node"]
                        old = tuple(node.position())
                        journal.append(("position", node, old))
                        node.setPosition(tuple(item["position"]))
                        changed.append(self._node_path(node))
                # Observe the committed state while still inside the recovery
                # boundary; a snapshot failure must not leave silent edits.
                resulting_revision = self.get_graph_revision(scope_path)["revision"]
            result = {"state": "applied", "operation_id": operation_id,
                      "revision": resulting_revision,
                      "changed_paths": list(dict.fromkeys(changed)),
                      "recovery": "journaled"}
        except Exception as exc:
            rollback_errors = rollback_holder
            recovered_revision = self._safe_revision(scope_path)
            recovered = not rollback_errors and recovered_revision == current
            state = "rolled_back" if recovered else "partial"
            result = {"state": state, "operation_id": operation_id,
                      "revision": recovered_revision,
                      "changed_paths": list(dict.fromkeys(changed)),
                      "error": str(exc), "rollback_errors": rollback_errors,
                      "recovery": "complete" if recovered else "incomplete"}
        finally:
            if previous_update is not None:
                try:
                    h.setUpdateModeSetting(previous_update)
                except Exception:
                    pass
        return self._finish_patch(result, idempotency_key, payload_hash)

    def _safe_revision(self, scope_path):
        try:
            return self.get_graph_revision(scope_path)["revision"]
        except Exception:
            return None

    def _finish_patch(self, result, key, payload_hash):
        record = dict(result)
        record["idempotency_key"] = key
        record["payload_hash"] = payload_hash
        self._store_patch_record(record)
        if key:
            self._graph_keys()[key] = {"operation_id": result["operation_id"], "payload_hash": payload_hash}
        return dict(result)

    def get_patch_status(self, operation_id):
        record = self._graph_records().get(operation_id)
        if record is None:
            return {"state": "unknown", "operation_id": operation_id,
                    "error": "Patch operation is not retained"}
        return {key: value for key, value in record.items()
                if key not in {"idempotency_key", "payload_hash"}}
