"""Zero-clobber post-UI bootstrap helper for HoudiniLens v3.2.1.

Called from ``pythonX.Ylibs/uiready.py`` and ``scripts/python/uiready.py`` once
Houdini's Qt UI is ready. Starts the in-process GUI listener automatically with
zero user intervention and zero changes to the artist's own startup scripts.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


def _load_houdinilens_package(repo_root: Path):
    parent = str(repo_root.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    try:
        if repo_root.name == "HoudiniLens":
            import HoudiniLens  # type: ignore

            return HoudiniLens
    except Exception:
        pass
    init_file = repo_root / "__init__.py"
    if not init_file.is_file():
        raise ImportError(f"HoudiniLens package not found at {repo_root}")
    if "HoudiniLens" in sys.modules:
        return sys.modules["HoudiniLens"]
    spec = importlib.util.spec_from_file_location(
        "HoudiniLens",
        str(init_file),
        submodule_search_locations=[str(repo_root)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {init_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["HoudiniLens"] = module
    spec.loader.exec_module(module)
    return module


def autostart_if_enabled() -> bool:
    """Start HoudiniLens inside interactive Houdini GUI when autostart is enabled."""
    if os.getenv("HOUDINILENS_AUTOSTART", "1") != "1":
        return False
    try:
        import hou  # type: ignore
    except ImportError:
        return False
    if not callable(getattr(hou, "isUIAvailable", None)) or not bool(hou.isUIAvailable()):
        return False

    env_root = os.getenv("HOUDINILENS_ROOT")
    repo_root = Path(env_root).resolve() if env_root else Path(__file__).resolve().parent.parent
    pkg = _load_houdinilens_package(repo_root)
    pkg.start_server(quiet_if_running=True)
    return True
