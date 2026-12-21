"""Zero-clobber Houdini package autostart hook for HoudiniLens v2.0.

Loaded automatically via ``packages/HoudiniLens.json`` appending
``houdini_package`` to ``HOUDINI_PATH``. Never modifies the artist's own
``scripts/pythonrc.py``.
"""

import os
import sys

if os.getenv("HOUDINILENS_AUTOSTART", "0") == "1":
    try:
        import hou

        if hou.isUIAvailable():
            root = os.getenv("HOUDINILENS_ROOT")
            if root:
                parent = os.path.dirname(os.path.abspath(root))
                if parent not in sys.path:
                    sys.path.insert(0, parent)
            import HoudiniLens

            HoudiniLens.start_server()
    except Exception as exc:  # pragma: no cover - runs inside Houdini startup
        print(f"[HoudiniLens] Autostart skipped: {exc}")
