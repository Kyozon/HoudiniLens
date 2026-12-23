"""Post-UI Houdini startup shim loading HoudiniLens bootstrap (generic scripts/python)."""

try:
    import importlib.util
    from pathlib import Path

    _bootstrap_path = Path(__file__).resolve().parents[2] / "houdinilens_bootstrap.py"
    _spec = importlib.util.spec_from_file_location("houdinilens_bootstrap", str(_bootstrap_path))
    if _spec is not None and _spec.loader is not None:
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        _mod.autostart_if_enabled()
except Exception as _exc:  # pragma: no cover - runs inside Houdini startup
    print(f"[HoudiniLens] Autostart skipped: {_exc}")
