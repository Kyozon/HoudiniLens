"""Focused HDA inspection and safe new-library creation helpers.

This mixin intentionally supports creating a new HDA from a copied subnet only.
It does not update existing definitions or promote parameters.
"""

import os
import re
import shutil
import tempfile
import uuid


_VERSIONED_TYPE_NAME = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*::[A-Za-z_][A-Za-z0-9_]*::[0-9]+(?:\.[0-9]+)*$"
)


class HdaInspectionMixin:
    """Methods for reading HDA interfaces and packaging copied subnet content."""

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
        snapshot = {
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
        return snapshot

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
        """Create and install a versioned HDA from a temporary copy of a subnet.

        `library_path` must name a new .hda/.otl file in an existing writable
        directory. The original node is never converted or removed.
        """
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
            created = copied_node.createDigitalAsset(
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

            # A hard link is an atomic no-overwrite publication because staging
            # and destination share a directory/filesystem.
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
