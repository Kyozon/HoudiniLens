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

old_mod = sys.modules.get("HoudiniLens")
old_server = getattr(hou.session, "houdinimcp_server", None) or getattr(old_mod, "_ACTIVE_SERVER", None)
if old_server and (
    getattr(old_server, "active_job_id", None)
    or any(
        job.get("state") in {"queued", "running"}
        for job in getattr(old_server, "jobs", {}).values()
        if isinstance(job, dict)
    )
):
    raise RuntimeError("Finish or cancel queued HoudiniLens jobs before reloading the bridge.")

# Import and construct the replacement before stopping the working instance.
# If import or binding fails, retain or restart the previous bridge.
old_modules = {
    name: module for name, module in list(sys.modules.items())
    if name == "HoudiniLens" or name.startswith("HoudiniLens.")
}
replacement = None
try:
    for name in old_modules:
        del sys.modules[name]
    import HoudiniLens
    from HoudiniLens.server import _ensure_interactive_gui_session
    from HoudiniLens.houdinilens_reload import transfer_reload_state
    _ensure_interactive_gui_session(hou)
    replacement = HoudiniLens.HoudiniMCPServer(port=PORT)
    if old_server:
        old_server.stop()
        transfer_reload_state(old_server, replacement)
    replacement.start()
    if not replacement.running:
        raise RuntimeError("The replacement HoudiniLens server could not start.")
    HoudiniLens._ACTIVE_SERVER = replacement
    hou.session.houdinimcp_server = replacement
    os.environ["HOUDINILENS_PORT"] = str(replacement.port)
except Exception:
    if replacement:
        replacement.stop()
    for name in list(sys.modules):
        if name == "HoudiniLens" or name.startswith("HoudiniLens."):
            del sys.modules[name]
    sys.modules.update(old_modules)
    if old_mod is not None:
        old_mod._ACTIVE_SERVER = old_server
    hou.session.houdinimcp_server = old_server
    if old_server and not old_server.running:
        old_server.start()
    raise
