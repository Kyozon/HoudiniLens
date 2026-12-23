import hou
from .server import HoudiniMCPServer, _ensure_interactive_gui_session

def start_server():
    _ensure_interactive_gui_session(hou)
    if not hasattr(hou.session, "houdinimcp_server") or hou.session.houdinimcp_server is None:
        hou.session.houdinimcp_server = HoudiniMCPServer()
        hou.session.houdinimcp_server.start()
    else:
        print("HoudiniLens server is already running.")

def stop_server():
    if hasattr(hou.session, "houdinimcp_server") and hou.session.houdinimcp_server:
        hou.session.houdinimcp_server.stop()
        hou.session.houdinimcp_server = None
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
