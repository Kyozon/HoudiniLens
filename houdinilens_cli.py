#!/usr/bin/env python3
"""Command-line management utility for HoudiniLens v3.2.1 (live-GUI-only).

Commands:
  serve            Start standalone auto-latching HoudiniLens Server (installs uiready.py package by default).
  doctor           Probe hardware, Houdini binaries, installed packages, live GUI sessions, and port status.
  install-package  Install (or uninstall) a zero-clobber Houdini packages/HoudiniLens.json.
  generate-config  Emit MCP client config for Claude, Cursor, Codex, VS Code, Gemini, or Antigravity.
  sessions         List or prune registered live Houdini GUI sessions.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import socket
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from .houdinilens_hardware import detect_hardware_profile
    from .houdinilens_sessions import SessionRegistry, get_runtime_dir
except ImportError:
    from houdinilens_hardware import detect_hardware_profile
    from houdinilens_sessions import SessionRegistry, get_runtime_dir

REPO_ROOT = Path(__file__).resolve().parent


def _parse_version_tuple(text: str) -> Optional[tuple[int, int]]:
    match = re.match(r"^(?:houdini)?(\d+)\.(\d+)$", str(text).strip(), re.IGNORECASE)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _default_houdini_pref_dir(version: str = "22.0", base_home: Optional[Path] = None) -> Path:
    env_dir = os.getenv("HOUDINI_USER_PREF_DIR")
    if env_dir and base_home is None:
        return Path(env_dir)
    home = Path(base_home) if base_home is not None else Path.home()
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        return home / "Library" / "Preferences" / "houdini" / version
    if sys_name == "windows":
        return home / "Documents" / f"houdini{version}"
    return home / f"houdini{version}"


def discover_houdini_pref_dirs(base_home: Optional[Path] = None) -> List[Path]:
    """Discover existing Houdini user preference directories (>= 19.5), newest first."""
    found: List[tuple[tuple[int, int], Path]] = []
    seen: set[Path] = set()

    env_dir = os.getenv("HOUDINI_USER_PREF_DIR")
    if env_dir and base_home is None:
        p = Path(env_dir)
        if p not in seen:
            seen.add(p)
            found.append(((999, 999), p))

    home = Path(base_home) if base_home is not None else Path.home()
    scan_specs = [
        (home / "Library" / "Preferences" / "houdini", False),
        (home, True),
        (home / "Documents", True),
    ]
    for parent, require_prefix in scan_specs:
        if not parent.is_dir():
            continue
        try:
            entries = list(parent.iterdir())
        except OSError:
            continue
        for entry in entries:
            if not entry.is_dir():
                continue
            name = entry.name
            if require_prefix and not name.lower().startswith("houdini"):
                continue
            ver = _parse_version_tuple(name)
            if ver is None or ver < (19, 5):
                continue
            resolved = entry.resolve() if entry.exists() else entry
            if resolved in seen:
                continue
            seen.add(resolved)
            found.append((ver, entry))

    found.sort(key=lambda item: item[0], reverse=True)
    return [p for _, p in found]


def _check_port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=0.25):
            return True
    except OSError:
        return False


def build_doctor_report(port: int = 9877) -> Dict[str, Any]:
    hw = detect_hardware_profile(refresh=True)
    registry = SessionRegistry()
    sessions = registry.list_sessions(prune_dead=True, probe_live=False)
    listener_active = _check_port_open("127.0.0.1", port)
    status_active = _check_port_open("127.0.0.1", port + 1)
    installed_packages = [
        str(p / "packages" / "HoudiniLens.json")
        for p in discover_houdini_pref_dirs()
        if (p / "packages" / "HoudiniLens.json").is_file()
    ]
    mcp_installed = False
    try:
        import mcp  # noqa: F401
        mcp_installed = True
    except ImportError:
        mcp_installed = False
    return {
        "houdinilens_version": "3.2.1",
        "repo_root": str(REPO_ROOT),
        "python": sys.version.split()[0],
        "mcp_package_installed": mcp_installed,
        "runtime_dir": str(get_runtime_dir()),
        "port": port,
        "command_port_listening": listener_active,
        "status_port_listening": status_active,
        "installed_packages": installed_packages,
        "registered_sessions": sessions,
        "hardware": hw,
    }


def build_package_manifest(
    *,
    autostart: bool = True,
    port: int = 9877,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    root = Path(repo_root or REPO_ROOT).resolve()
    package_dir = root / "houdini_package"
    return {
        "enable": True,
        "env": [
            {"HOUDINILENS_ROOT": str(root)},
            {"HOUDINILENS_AUTOSTART": "1" if autostart else "0"},
            {"HOUDINILENS_PORT": str(int(port))},
            {"HOUDINI_PATH": {"value": str(package_dir), "method": "append"}},
            {"PYTHONPATH": {"value": str(root.parent), "method": "append"}},
        ],
    }


def install_package(
    *,
    autostart: bool = True,
    houdini_version: str = "22.0",
    pref_dir: Optional[str] = None,
    port: int = 9877,
    dry_run: bool = False,
    uninstall: bool = False,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    base_dir = Path(pref_dir) if pref_dir else _default_houdini_pref_dir(houdini_version)
    packages_dir = base_dir / "packages"
    target = packages_dir / "HoudiniLens.json"

    if uninstall:
        existed = target.exists()
        if existed and not dry_run:
            target.unlink()
        return {
            "action": "uninstall",
            "target": str(target),
            "existed": existed,
            "dry_run": dry_run,
        }

    manifest = build_package_manifest(autostart=autostart, port=port, repo_root=repo_root)
    if not dry_run:
        packages_dir.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    return {
        "action": "install",
        "target": str(target),
        "autostart": autostart,
        "port": port,
        "dry_run": dry_run,
        "manifest": manifest,
    }


def ensure_packages_installed(
    *,
    autostart: bool = True,
    port: int = 9877,
    fallback_version: str = "22.0",
    dry_run: bool = False,
    base_home: Optional[Path] = None,
    repo_root: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Install packages/HoudiniLens.json into every discovered Houdini preference dir."""
    dirs = discover_houdini_pref_dirs(base_home=base_home)
    if not dirs:
        dirs = [_default_houdini_pref_dir(fallback_version, base_home=base_home)]
    return [
        install_package(
            autostart=autostart,
            pref_dir=str(d),
            port=port,
            dry_run=dry_run,
            repo_root=repo_root,
        )
        for d in dirs
    ]


def generate_client_config(
    client: str,
    *,
    tool_mode: str = "full",
    port: int = 9877,
    transport: str = "stdio",
    http_port: int = 8765,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    root = str(Path(repo_root or REPO_ROOT).resolve())
    client_key = client.strip().lower()
    if transport == "streamable-http":
        http_entry = {
            "url": f"http://127.0.0.1:{int(http_port)}/mcp",
            "transport": "streamable-http",
        }
        if client_key == "codex":
            toml = (
                "[mcp_servers.houdinilens]\n"
                f'url = "http://127.0.0.1:{int(http_port)}/mcp"\n'
            )
            return {"format": "toml", "config": toml}
        if client_key == "vscode":
            return {"format": "json", "config": {"servers": {"houdinilens": {"type": "http", "url": http_entry["url"]}}}}
        return {"format": "json", "config": {"mcpServers": {"houdinilens": http_entry}}}

    env_block = {
        "HOUDINILENS_TOOL_MODE": tool_mode,
    }
    if int(port) != 9877:
        env_block["HOUDINILENS_PORT"] = str(int(port))
    args = ["--directory", root, "run", "python", "houdini_mcp_server.py"]
    if transport == "sse":
        args += ["--transport", "sse"]
        env_block["HOUDINILENS_TRANSPORT"] = "sse"
    entry = {
        "command": "uv",
        "args": args,
        "env": env_block,
    }
    if client_key in {"claude-code", "claude-desktop", "cursor", "gemini", "antigravity"}:
        return {"format": "json", "config": {"mcpServers": {"houdinilens": entry}}}
    if client_key == "vscode":
        return {"format": "json", "config": {"servers": {"houdinilens": {"type": "stdio", **entry}}}}
    if client_key == "codex":
        args_toml = ", ".join(json.dumps(a) for a in entry["args"])
        port_line = f'HOUDINILENS_PORT = "{int(port)}"\n' if int(port) != 9877 else ""
        toml = (
            "[mcp_servers.houdinilens]\n"
            f'command = "uv"\n'
            f"args = [{args_toml}]\n\n"
            "[mcp_servers.houdinilens.env]\n"
            f"{port_line}"
            f'HOUDINILENS_TOOL_MODE = "{tool_mode}"\n'
        )
        return {"format": "toml", "config": toml}
    raise ValueError(
        f"Unsupported client '{client}'. Choose one of: "
        "claude-code, claude-desktop, cursor, codex, vscode, gemini, antigravity."
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="houdinilens",
        description="HoudiniLens v3.2.1 standalone live-GUI management CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_srv = sub.add_parser(
        "serve",
        help="Run standalone auto-latching HoudiniLens Server (installs uiready.py autostart package by default).",
    )
    p_srv.add_argument("--host", default=os.getenv("HOUDINILENS_HTTP_HOST", "127.0.0.1"))
    p_srv.add_argument("--http-port", type=int, default=int(os.getenv("HOUDINILENS_HTTP_PORT", "8765")))
    p_srv.add_argument("--transport", default="streamable-http", choices=["streamable-http", "sse", "stdio"])
    p_srv.add_argument("--tool-mode", default=os.getenv("HOUDINILENS_TOOL_MODE", "full"), choices=["full", "compact", "tool_search"])
    p_srv.add_argument("--port", type=int, default=int(os.getenv("HOUDINILENS_PORT", "9877")))
    p_srv.add_argument("--no-install-package", action="store_true", help="Skip automatic Houdini uiready.py package setup.")

    p_doc = sub.add_parser("doctor", help="Check hardware, Houdini binaries, packages, live GUI sessions, and port status.")
    p_doc.add_argument("--json", action="store_true", dest="as_json")
    p_doc.add_argument("--port", type=int, default=int(os.getenv("HOUDINILENS_PORT", "9877")))

    p_inst = sub.add_parser("install-package", help="Install zero-clobber Houdini GUI autostart package manifest.")
    p_inst.add_argument("--autostart", action="store_true", dest="autostart", default=True)
    p_inst.add_argument("--no-autostart", action="store_false", dest="autostart")
    p_inst.add_argument("--houdini-version", default="auto", help="Specific version (e.g. 22.0) or 'auto'.")
    p_inst.add_argument("--all-versions", action="store_true", help="Install into all discovered Houdini preference dirs.")
    p_inst.add_argument("--pref-dir", default=None)
    p_inst.add_argument("--port", type=int, default=9877)
    p_inst.add_argument("--dry-run", action="store_true")
    p_inst.add_argument("--uninstall", action="store_true")

    p_cfg = sub.add_parser("generate-config", help="Generate MCP client configuration snippet.")
    p_cfg.add_argument(
        "--client",
        required=True,
        choices=["claude-code", "claude-desktop", "cursor", "codex", "vscode", "gemini", "antigravity"],
    )
    p_cfg.add_argument("--tool-mode", default="full", choices=["full", "compact", "tool_search"])
    p_cfg.add_argument("--port", type=int, default=9877)
    p_cfg.add_argument("--transport", default="stdio", choices=["stdio", "sse", "streamable-http"])
    p_cfg.add_argument("--http-port", type=int, default=8765)
    p_cfg.add_argument("--write", default=None, help="Optional file path to write the config.")

    p_sess = sub.add_parser("sessions", help="List or prune registered live Houdini GUI sessions.")
    p_sess.add_argument("--list", action="store_true", dest="do_list")
    p_sess.add_argument("--prune", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "serve":
        if not args.no_install_package:
            installed = ensure_packages_installed(autostart=True, port=args.port)
            targets = ", ".join(item["target"] for item in installed)
            print(f"HoudiniLens v3.2.1 autostart package ready: {targets}")
        os.environ["HOUDINILENS_TOOL_MODE"] = args.tool_mode
        if args.transport == "streamable-http":
            print(f"HoudiniLens v3.2.1 standalone server starting on http://{args.host}:{args.http_port}/mcp (health: /health)")
            print("Waiting passively to detect and latch onto any live interactive Houdini GUI session...")
        import houdini_mcp_server
        houdini_mcp_server.main([
            "--transport", args.transport,
            "--http-host", args.host,
            "--http-port", str(args.http_port),
        ])
        return 0

    if args.command == "doctor":
        report = build_doctor_report(port=args.port)
        if args.as_json:
            print(json.dumps(report, indent=2))
        else:
            hw = report["hardware"]
            cpu = hw["cpu"]
            mem = hw["memory"]
            budget = hw["budget_gui_active"]
            print(f"HoudiniLens v{report['houdinilens_version']} ({report['repo_root']}) [live-GUI-only]")
            print(f"  Python: {report['python']} | MCP installed: {report['mcp_package_installed']}")
            print(f"  CPU: {cpu['logical_cores']} logical / {cpu['physical_cores']} physical ({cpu['architecture']})")
            print(f"  RAM: {mem['total_ram_mb']} MB total / {mem['available_ram_mb']} MB available")
            print(f"  GPUs: {len(hw['gpus'])} detected | Karma recommendation: {budget['recommended_karma_engine']}")
            print(f"  Background render threads (GUI headroom reserved): {budget['recommended_bg_render_threads']}")
            print(f"  Ports: {args.port} listening={report['command_port_listening']} | {args.port + 1} listening={report['status_port_listening']}")
            print(f"  Installed autostart packages: {len(report['installed_packages'])}")
            for pkg_path in report["installed_packages"]:
                print(f"    - {pkg_path}")
            print(f"  Live GUI sessions: {len(report['registered_sessions'])}")
            for sess in report["registered_sessions"]:
                print(f"    - {sess.get('session_id')} @ {sess.get('host')}:{sess.get('port')} hip={sess.get('hip_file') or '(untitled)'}")
        return 0

    if args.command == "install-package":
        if args.pref_dir:
            res = install_package(
                autostart=args.autostart,
                pref_dir=args.pref_dir,
                port=args.port,
                dry_run=args.dry_run,
                uninstall=args.uninstall,
            )
            print(json.dumps(res, indent=2))
        elif args.all_versions or str(args.houdini_version).strip().lower() == "auto":
            if args.uninstall:
                results = [
                    install_package(
                        pref_dir=str(d),
                        dry_run=args.dry_run,
                        uninstall=True,
                    )
                    for d in discover_houdini_pref_dirs()
                ]
            else:
                results = ensure_packages_installed(
                    autostart=args.autostart,
                    port=args.port,
                    dry_run=args.dry_run,
                )
            print(json.dumps(results if len(results) != 1 else results[0], indent=2))
        else:
            res = install_package(
                autostart=args.autostart,
                houdini_version=args.houdini_version,
                port=args.port,
                dry_run=args.dry_run,
                uninstall=args.uninstall,
            )
            print(json.dumps(res, indent=2))
        return 0

    if args.command == "generate-config":
        generated = generate_client_config(
            args.client,
            tool_mode=args.tool_mode,
            port=args.port,
            transport=args.transport,
            http_port=args.http_port,
        )
        text = (
            json.dumps(generated["config"], indent=2) + "\n"
            if generated["format"] == "json"
            else str(generated["config"])
        )
        if args.write:
            out_path = Path(args.write)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(text, encoding="utf-8")
            print(f"Wrote {args.client} config to {out_path}")
        else:
            print(text, end="")
        return 0

    if args.command == "sessions":
        registry = SessionRegistry()
        sessions = registry.list_sessions(prune_dead=True, probe_live=False)
        print(json.dumps({"session_count": len(sessions), "sessions": sessions}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
