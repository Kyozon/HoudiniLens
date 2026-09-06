import os
import sys
import hou

# Houdini 18.5 ships separate Python 2 and Python 3 builds. HoudiniLens is a
# Python 3 package; fail early with an actionable message instead of exposing
# a misleading SyntaxError from the first f-string we encounter.
if sys.version_info[0] < 3:
    raise RuntimeError(
        "HoudiniLens requires the Houdini 18.5 Python 3 build. "
        "Launch Houdini 18.5.696-py3, then run this shelf tool again."
    )

# Resolve the package from this script when run as a shelf tool. A pasted
# console snippet can still override this with an absolute path.
TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = int(os.getenv("HOUDINILENS_PORT", "9877"))

if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

for name in list(sys.modules):
    if name == "HoudiniLens" or name.startswith("HoudiniLens."):
        del sys.modules[name]

import HoudiniLens

if hasattr(hou.session, "houdinimcp_server") and hou.session.houdinimcp_server:
    hou.session.houdinimcp_server.stop()
    hou.session.houdinimcp_server = None

os.environ["HOUDINILENS_PORT"] = str(PORT)
HoudiniLens.start_server()
