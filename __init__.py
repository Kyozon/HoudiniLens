import hou
from .server import HoudiniMCPServer, _ensure_interactive_gui_session

_ACTIVE_SERVER = None

def start_server(quiet_if_running=False):
    global _ACTIVE_SERVER
    _ensure_interactive_gui_session(hou)
    existing = _ACTIVE_SERVER or getattr(hou.session, "houdinimcp_server", None)
    if existing is not None and getattr(existing, "running", False):
        _ACTIVE_SERVER = existing
        try:
            hou.session.houdinimcp_server = existing
        except Exception:
            pass
        if not quiet_if_running:
            print("HoudiniLens server is already running.")
        return existing
    srv = HoudiniMCPServer()
    srv.start()
    _ACTIVE_SERVER = srv
    try:
        hou.session.houdinimcp_server = srv
    except Exception:
        pass
    return srv

def stop_server():
    global _ACTIVE_SERVER
    existing = _ACTIVE_SERVER or getattr(hou.session, "houdinimcp_server", None)
    if existing is not None:
        existing.stop()
        _ACTIVE_SERVER = None
        try:
            hou.session.houdinimcp_server = None
        except Exception:
            pass
    else:
        print("HoudiniLens server is not running.")

# Optionally auto-start
def initialize_plugin():
    # Set up default session toggles if desired
    if not hasattr(hou.session, "houdinimcp_use_assetlib"):
        hou.session.houdinimcp_use_assetlib = False
    # Auto-start server if you want:
    start_server()

# Startup is explicit for HoudiniLens so reloads do not leave hidden server
# instances/timers bound to old code.
