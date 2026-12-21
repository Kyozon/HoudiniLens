"""Full HDA engineering lifecycle: inspection, packaging, interface promotion,
versioned updates, and portability auditing.

Preserves all v1.1 contracts for ``inspect_hda`` and ``create_hda_from_subnet``
while adding ``configure_hda_interface``, ``update_hda_definition``, and
``audit_hda_portability``.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import uuid
from typing import Any, Dict, List, Optional

_VERSIONED_TYPE_NAME = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*::[A-Za-z_][A-Za-z0-9_]*::[0-9]+(?:\.[0-9]+)*$"
)


def _build_parm_template(hou: Any, spec: Dict[str, Any]) -> Any:
    """Build a ``hou.ParmTemplate`` from a declarative JSON parameter spec."""
    name = str(spec["name"])
    label = str(spec.get("label") or name.replace("_", " ").title())
    kind = str(spec.get("type") or "float").lower()
    help_text = str(spec.get("help") or "")
    default = spec.get("default")
    size = int(spec.get("size") or (3 if kind in ("vector3", "color") else 1))

    if kind == "folder":
        children = [_build_parm_template(hou, child) for child in (spec.get("children") or ())]
        folder_type = getattr(getattr(hou, "folderType", None), str(spec.get("folder_type") or "Tabs"), None)
        kw: Dict[str, Any] = {"parm_templates": tuple(children)}
        if folder_type is not None:
            kw["folder_type"] = folder_type
        return hou.FolderParmTemplate(name, label, **kw)
    if kind == "separator":
        return hou.SeparatorParmTemplate(name)
    if kind == "float":
        dval = tuple(float(v) for v in default) if isinstance(default, (list, tuple)) else (float(default or 0.0),) * size
        kw = {"default_value": dval, "help": help_text}
        if "min" in spec:
            kw["min"] = float(spec["min"])
        if "max" in spec:
            kw["max"] = float(spec["max"])
        return hou.FloatParmTemplate(name, label, size, **kw)
    if kind in ("int", "integer"):
        dval = tuple(int(v) for v in default) if isinstance(default, (list, tuple)) else (int(default or 0),) * size
        kw = {"default_value": dval, "help": help_text}
        if "min" in spec:
            kw["min"] = int(spec["min"])
        if "max" in spec:
            kw["max"] = int(spec["max"])
        return hou.IntParmTemplate(name, label, size, **kw)
    if kind in ("toggle", "bool", "boolean"):
        return hou.ToggleParmTemplate(name, label, default_value=bool(default), help=help_text)
    if kind == "string":
        return hou.StringParmTemplate(name, label, 1, default_value=(str(default or ""),), help=help_text)
    if kind == "file":
        str_type = getattr(getattr(hou, "stringParmType", None), "FileReference", None)
        kw = {"default_value": (str(default or ""),), "help": help_text}
        if str_type is not None:
            kw["string_type"] = str_type
        return hou.StringParmTemplate(name, label, 1, **kw)
    if kind == "menu":
        items = tuple(str(i) for i in (spec.get("menu_items") or ()))
        labels = tuple(str(l) for l in (spec.get("menu_labels") or items))
        return hou.MenuParmTemplate(name, label, items, menu_labels=labels, default_value=int(default or 0), help=help_text)
    if kind in ("vector3", "vector"):
        dval = tuple(float(v) for v in (default or (0.0, 0.0, 0.0)))
        return hou.FloatParmTemplate(name, label, len(dval), default_value=dval, help=help_text)
    if kind == "color":
        dval = tuple(float(v) for v in (default or (1.0, 1.0, 1.0)))
        kw = {"default_value": dval, "help": help_text}
        if hasattr(hou, "parmLook"):
            kw["look"] = hou.parmLook.ColorSquare
        if hasattr(hou, "parmNamingScheme"):
            kw["naming_scheme"] = hou.parmNamingScheme.RGBA
        return hou.FloatParmTemplate(name, label, 3, **kw)
    raise ValueError(f"Unsupported HDA parameter type: {kind}")


class HdaInspectionMixin:
    """Methods for reading, packaging, configuring, versioning, and auditing HDAs."""

    @staticmethod
    def _hda_safe_call(target, method_name, default=None):
        method = getattr(target, method_name, None)
        if not callable(method):
            return default
        try:
            return method()
        except Exception:
            return default

    def _hda_definition_snapshot(self, definition):
        category = self._hda_safe_call(definition, "nodeTypeCategory")
        return {
            "type_name": self._hda_safe_call(definition, "nodeTypeName"),
            "category": self._hda_safe_call(category, "name"),
            "label": self._hda_safe_call(definition, "description"),
            "library_path": self._hda_safe_call(definition, "libraryFilePath"),
            "version": self._hda_safe_call(definition, "version"),
            "min_inputs": self._hda_safe_call(definition, "minNumInputs"),
            "max_inputs": self._hda_safe_call(definition, "maxNumInputs"),
            "comment": self._hda_safe_call(definition, "comment"),
            "installed": self._hda_safe_call(definition, "isInstalled"),
            "preferred": self._hda_safe_call(definition, "isPreferred"),
        }

    def inspect_hda(self, path):
        """Inspect an HDA instance's definition, interface, and file references."""
        import hou

        node = hou.node(path)
        if node is None:
            raise ValueError("Node path not found: {}".format(path))
        node_type = node.type()
        definition = self._hda_safe_call(node_type, "definition")
        if definition is None:
            raise ValueError("Node has no installed HDA definition: {}".format(path))

        snapshot = self._hda_definition_snapshot(definition)
        parm_group = self._hda_safe_call(node, "parmTemplateGroup")
        if parm_group is not None:
            templates = self._hda_safe_call(parm_group, "parmTemplates", ()) or ()
            flatten = getattr(self, "_flatten_parm_templates", None)
            if callable(flatten):
                snapshot["parameters"] = flatten(templates)
            else:
                snapshot["parameters"] = [
                    self._hda_template_snapshot(template) for template in templates
                ]
        else:
            snapshot["parameters"] = []

        try:
            references = node.fileReferences(recurse=True, include_all_refs=True)
        except TypeError:
            try:
                references = node.fileReferences(True)
            except Exception:
                references = ()
        except Exception:
            references = ()
        snapshot["dependencies"] = [
            {
                "parameter": self._hda_safe_call(parm, "path"),
                "value": file_path,
            }
            for parm, file_path in (references or ())
        ]
        snapshot["path"] = node.path()
        return snapshot

    def _hda_template_snapshot(self, template):
        snapshotter = getattr(self, "_parm_template_snapshot", None)
        if callable(snapshotter):
            return snapshotter(template)
        return {
            "name": self._hda_safe_call(template, "name"),
            "label": self._hda_safe_call(template, "label"),
            "type": str(self._hda_safe_call(template, "type")),
        }

    @staticmethod
    def _hda_capture_ui_state(hou, source):
        selected = tuple(hou.selectedNodes())
        current = []
        candidates = list(selected)
        if source not in candidates:
            candidates.append(source)
        try:
            pwd = hou.pwd()
            if pwd is not None and pwd not in candidates:
                candidates.append(pwd)
        except Exception:
            pass
        for item in candidates:
            try:
                if item.isCurrent():
                    current.append(item)
            except Exception:
                pass
        flags = []
        for node in candidates:
            node_flags = {}
            for query_name, setter_name in (
                ("isDisplayFlagSet", "setDisplayFlag"),
                ("isRenderFlagSet", "setRenderFlag"),
                ("isTemplateFlagSet", "setTemplateFlag"),
                ("isBypassed", "bypass"),
            ):
                query = getattr(node, query_name, None)
                if callable(query) and callable(getattr(node, setter_name, None)):
                    try:
                        node_flags[setter_name] = bool(query())
                    except Exception:
                        pass
            if node_flags:
                flags.append((node, node_flags))
        return {"selected": selected, "current": current, "flags": flags}

    @staticmethod
    def _hda_restore_ui_state(hou, state):
        try:
            hou.clearAllSelected()
            for node in state["selected"]:
                try:
                    node.setSelected(True)
                except Exception:
                    continue
        except Exception:
            pass
        for node in state["current"]:
            try:
                node.setCurrent(True, clear_all_selected=False)
            except TypeError:
                try:
                    node.setCurrent(True)
                except Exception:
                    continue
            except Exception:
                continue
        for node, node_flags in state["flags"]:
            for setter_name, value in node_flags.items():
                try:
                    getattr(node, setter_name)(value)
                except Exception:
                    continue

    @staticmethod
    def _hda_definition_collision(hou, type_name):
        for category in hou.nodeTypeCategories().values():
            for node_type in category.nodeTypes().values():
                if node_type.name() == type_name:
                    return node_type
        return None

    def create_hda_from_subnet(
        self,
        path,
        library_path,
        type_name,
        label=None,
        min_inputs=0,
        max_inputs=1,
    ):
        """Create and install a versioned HDA from a temporary copy of a subnet."""
        import hou

        if not isinstance(library_path, str) or not os.path.isabs(library_path):
            raise ValueError("library_path must be an absolute file path")
        library_path = os.path.normpath(library_path)
        if os.path.splitext(library_path)[1].lower() not in (".hda", ".otl"):
            raise ValueError("library_path must end in .hda or .otl")
        parent_directory = os.path.dirname(library_path)
        if not os.path.isdir(parent_directory) or not os.access(parent_directory, os.W_OK):
            raise ValueError("library_path parent must exist and be writable")
        if os.path.lexists(library_path):
            raise ValueError("Refusing to overwrite existing HDA library: {}".format(library_path))
        if not isinstance(type_name, str) or not _VERSIONED_TYPE_NAME.match(type_name):
            raise ValueError(
                "type_name must be namespaced and versioned, such as studio::asset::1.0"
            )
        if isinstance(min_inputs, bool) or isinstance(max_inputs, bool):
            raise ValueError("input counts must be non-negative integers")
        if not isinstance(min_inputs, int) or not isinstance(max_inputs, int):
            raise ValueError("input counts must be non-negative integers")
        if min_inputs < 0 or max_inputs < min_inputs:
            raise ValueError("input counts must satisfy 0 <= min_inputs <= max_inputs")

        source = hou.node(path)
        if source is None:
            raise ValueError("Node path not found: {}".format(path))
        if not callable(getattr(source, "children", None)):
            raise ValueError("Only subnet nodes can be packaged as HDAs")
        can_create = getattr(source, "canCreateDigitalAsset", None)
        if not callable(can_create) or not can_create():
            raise ValueError("Houdini reports this subnet cannot create a digital asset")
        source_type = source.type()
        category = source_type.category().name()
        if self._hda_definition_collision(hou, type_name) is not None:
            raise ValueError("A node type definition already exists: {}".format(type_name))

        ui_state = self._hda_capture_ui_state(hou, source)
        temp_directory = tempfile.mkdtemp(
            prefix=".houdinilens-hda-",
            dir=parent_directory,
        )
        staging_path = os.path.join(temp_directory, "staged" + os.path.splitext(library_path)[1])
        staging_installed = False
        destination_created = False
        copied_node = None
        try:
            copied_nodes = hou.copyNodesTo((source,), source.parent())
            if not copied_nodes:
                raise RuntimeError("Houdini did not return a copied subnet")
            copied_node = copied_nodes[0]
            copied_node.setName("__houdinilens_hda_{}".format(uuid.uuid4().hex[:10]))
            staging_installed = True
            copied_node.createDigitalAsset(
                name=type_name,
                hda_file_name=staging_path,
                description=label or type_name,
                min_num_inputs=min_inputs,
                max_num_inputs=max_inputs,
                change_node_type=True,
                create_backup=False,
            )
            if not os.path.isfile(staging_path) or os.path.getsize(staging_path) == 0:
                raise RuntimeError("Houdini returned without creating the staged HDA library")

            os.link(staging_path, library_path)
            destination_created = True
            hou.hda.uninstallFile(staging_path, change_oplibraries_file=False)
            staging_installed = False
            hou.hda.installFile(library_path, change_oplibraries_file=False)
            installed_definitions = hou.hda.definitionsInFile(library_path)
            matches = [
                definition for definition in installed_definitions
                if definition.nodeTypeName() == type_name
                and definition.nodeTypeCategory().name() == category
            ]
            if len(matches) != 1:
                raise RuntimeError("Published HDA definition could not be verified")
            return {
                "path": library_path,
                "type_name": type_name,
                "category": category,
                "label": label or type_name,
                "definition": self._hda_definition_snapshot(matches[0]),
            }
        except Exception:
            if staging_installed:
                try:
                    hou.hda.uninstallFile(staging_path, change_oplibraries_file=False)
                except Exception:
                    pass
            if destination_created:
                try:
                    hou.hda.uninstallFile(library_path, change_oplibraries_file=False)
                except Exception:
                    pass
                try:
                    os.unlink(library_path)
                except OSError:
                    pass
            raise
        finally:
            if copied_node is not None:
                try:
                    copied_node.destroy()
                except Exception:
                    pass
            self._hda_restore_ui_state(hou, ui_state)
            shutil.rmtree(temp_directory, ignore_errors=True)

    def configure_hda_interface(
        self,
        path: str,
        parameters: List[Dict[str, Any]],
        clear_existing_spare: bool = False,
        bind_children: bool = True,
    ) -> Dict[str, Any]:
        """Declaratively promote/configure parameter templates on an HDA or subnet.

        Supports optional ``bind_to`` specs on each parameter entry: e.g.
        ``{"bind_to": "noise1/amp"}`` or ``[{"node": "noise1", "parm": "amp"}]``
        to link internal child node parameters via ``ch("../<name>")``.
        """
        import hou

        node = hou.node(path)
        if node is None:
            raise ValueError(f"Node path not found: {path}")
        if not isinstance(parameters, list) or not parameters:
            raise ValueError("parameters must be a non-empty list")

        definition = self._hda_safe_call(node.type(), "definition")
        ptg = (
            hou.ParmTemplateGroup()
            if clear_existing_spare
            else (
                definition.parmTemplateGroup()
                if definition is not None and callable(getattr(definition, "parmTemplateGroup", None))
                else node.parmTemplateGroup()
            )
        )

        applied_parms: List[str] = []
        bound_links: List[Dict[str, str]] = []

        def _collect_bindings(specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            flat: List[Dict[str, Any]] = []
            for spec in specs:
                if not isinstance(spec, dict) or not spec.get("name"):
                    raise ValueError("Each parameter spec must be a dict with 'name'")
                if str(spec.get("type") or "").lower() == "folder":
                    flat.extend(_collect_bindings(spec.get("children") or []))
                else:
                    flat.append(spec)
            return flat

        all_leaf_specs = _collect_bindings(parameters)
        for spec in parameters:
            tmpl = _build_parm_template(hou, spec)
            name = spec["name"]
            if ptg.find(name) is not None:
                ptg.replace(name, tmpl)
            else:
                ptg.append(tmpl)
            applied_parms.append(name)

        if definition is not None and callable(getattr(definition, "setParmTemplateGroup", None)):
            definition.setParmTemplateGroup(ptg)
            target_kind = "hda_definition"
        else:
            node.setParmTemplateGroup(ptg)
            target_kind = "node_spare_interface"

        if bind_children:
            for spec in all_leaf_specs:
                bind_target = spec.get("bind_to")
                if not bind_target:
                    continue
                targets = bind_target if isinstance(bind_target, list) else [bind_target]
                pname = spec["name"]
                for entry in targets:
                    if isinstance(entry, str) and "/" in entry:
                        child_name, child_parm = entry.rsplit("/", 1)
                    elif isinstance(entry, dict):
                        child_name = str(entry.get("node") or "")
                        child_parm = str(entry.get("parm") or pname)
                    else:
                        continue
                    child = node.node(child_name) if hasattr(node, "node") else None
                    if child is None:
                        raise ValueError(f"Bind target child node not found: {child_name}")
                    c_parm = child.parm(child_parm)
                    if c_parm is None:
                        raise ValueError(f"Bind target parameter not found: {child_name}/{child_parm}")
                    expr = f'chs("../{pname}")' if str(spec.get("type") or "").lower() in ("string", "file") else f'ch("../{pname}")'
                    c_parm.setExpression(expr)
                    bound_links.append({
                        "hda_parm": pname,
                        "child": child.path(),
                        "child_parm": child_parm,
                        "expression": expr,
                    })

        return {
            "path": node.path(),
            "target": target_kind,
            "parameters_applied": applied_parms,
            "leaf_count": len(all_leaf_specs),
            "bound_links": bound_links,
        }

    def update_hda_definition(
        self,
        path: str,
        new_version: Optional[str] = None,
        python_module: Optional[str] = None,
        help_text: Optional[str] = None,
        extra_sections: Optional[Dict[str, str]] = None,
        allow_in_place_overwrite: bool = False,
    ) -> Dict[str, Any]:
        """Promote a version bump or update HDA sections safely with atomic backup/rollback."""
        import hou

        node = hou.node(path)
        if node is None:
            raise ValueError(f"Node path not found: {path}")
        definition = self._hda_safe_call(node.type(), "definition")
        if definition is None:
            raise ValueError(f"Node has no installed HDA definition: {path}")

        old_type_name = definition.nodeTypeName()
        library_path = definition.libraryFilePath()
        if not library_path:
            raise ValueError("HDA definition has no libraryFilePath")

        if not new_version and not allow_in_place_overwrite:
            raise ValueError(
                "Specify new_version to publish a new versioned HDA definition, "
                "or set allow_in_place_overwrite=True to update the existing definition."
            )

        backup_path: Optional[str] = None
        if os.path.isfile(library_path):
            fd, backup_path = tempfile.mkstemp(prefix=".houdinilens-hda-bak-", suffix=os.path.splitext(library_path)[1])
            os.close(fd)
            shutil.copy2(library_path, backup_path)

        try:
            target_def = definition
            target_type_name = old_type_name
            if new_version:
                parts = old_type_name.split("::")
                if len(parts) == 3:
                    target_type_name = f"{parts[0]}::{parts[1]}::{new_version}"
                elif len(parts) == 2:
                    target_type_name = f"{parts[0]}::{parts[1]}::{new_version}"
                else:
                    target_type_name = f"studio::{old_type_name}::{new_version}"
                if not _VERSIONED_TYPE_NAME.match(target_type_name):
                    raise ValueError(f"Resulting type name is invalid: {target_type_name}")
                if self._hda_definition_collision(hou, target_type_name) is not None:
                    raise ValueError(f"Target HDA version already exists: {target_type_name}")
                definition.copyToHDAFile(library_path, new_name=target_type_name)
                matches = [
                    d for d in hou.hda.definitionsInFile(library_path)
                    if d.nodeTypeName() == target_type_name
                ]
                if not matches:
                    raise RuntimeError(f"Could not locate newly created version {target_type_name}")
                target_def = matches[0]
            else:
                if callable(getattr(node, "isLockedHDA", None)) and not node.isLockedHDA():
                    if callable(getattr(target_def, "updateFromNode", None)):
                        target_def.updateFromNode(node)

            updated_sections: List[str] = []
            sections_to_write: Dict[str, str] = {}
            if python_module is not None:
                sections_to_write["PythonModule"] = str(python_module)
            if help_text is not None:
                sections_to_write["Help"] = str(help_text)
            if extra_sections:
                for sec_name, content in extra_sections.items():
                    sections_to_write[str(sec_name)] = str(content)

            for sec_name, content in sections_to_write.items():
                if hasattr(target_def, "sections") and sec_name in target_def.sections():
                    target_def.sections()[sec_name].setContents(content)
                elif hasattr(target_def, "addSection"):
                    target_def.addSection(sec_name, content)
                updated_sections.append(sec_name)

            if hasattr(target_def, "save"):
                target_def.save(library_path)

            return {
                "path": node.path(),
                "library_path": library_path,
                "previous_type_name": old_type_name,
                "type_name": target_type_name,
                "new_version": new_version,
                "updated_sections": updated_sections,
                "backup_created": backup_path is not None,
            }
        except Exception:
            if backup_path and os.path.isfile(backup_path):
                try:
                    shutil.copy2(backup_path, library_path)
                    if hasattr(hou.hda, "reloadFile"):
                        hou.hda.reloadFile(library_path)
                except Exception:
                    pass
            raise
        finally:
            if backup_path and os.path.isfile(backup_path):
                try:
                    os.unlink(backup_path)
                except OSError:
                    pass

    def audit_hda_portability(self, path: str) -> Dict[str, Any]:
        """Audit an HDA instance for external leaks, missing files, lock state, and errors."""
        import hou

        info = self.inspect_hda(path)
        node = hou.node(path)
        leaks: List[Dict[str, str]] = []
        missing_files: List[Dict[str, str]] = []

        for dep in info.get("dependencies") or []:
            raw = str(dep.get("value") or "")
            if not raw:
                continue
            reasons = []
            if "/tmp/" in raw or "\\temp\\" in raw.lower() or "houdinilens" in raw.lower():
                reasons.append("temporary_path_leak")
            if "$HIP" in raw:
                reasons.append("hip_relative_dependency")
            elif os.path.isabs(raw) and not raw.startswith("opdef:"):
                reasons.append("hardcoded_absolute_path")
            if reasons:
                leaks.append({
                    "parameter": str(dep.get("parameter") or ""),
                    "value": raw,
                    "reasons": reasons,
                })
            if not raw.startswith("opdef:") and not any(tok in raw for tok in ("$F", "<UDIM>", "%0")):
                expanded = raw
                if callable(getattr(hou, "expandString", None)):
                    try:
                        expanded = hou.expandString(raw)
                    except Exception:
                        expanded = raw
                if not os.path.exists(expanded):
                    missing_files.append({
                        "parameter": str(dep.get("parameter") or ""),
                        "raw_path": raw,
                        "expanded_path": expanded,
                    })

        errors = [str(e) for e in (self._hda_safe_call(node, "errors", ()) or ())]
        warnings = [str(w) for w in (self._hda_safe_call(node, "warnings", ()) or ())]
        locked = self._hda_safe_call(node, "isLockedHDA", None)
        issues = []
        if locked is False:
            issues.append("hda_instance_unlocked")
        if errors:
            issues.append("cook_errors_present")
        if leaks:
            issues.append("external_path_leaks")
        if missing_files:
            issues.append("missing_referenced_files")

        return {
            "path": node.path(),
            "type_name": info["type_name"],
            "library_path": info["library_path"],
            "locked": locked,
            "portable": not issues,
            "issues": issues,
            "path_leaks": leaks,
            "missing_files": missing_files,
            "errors": errors,
            "warnings": warnings,
            "parameter_count": len(info.get("parameters") or []),
            "dependency_count": len(info.get("dependencies") or []),
        }
