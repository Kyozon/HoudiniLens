import json
import os
import tempfile
import unittest
from pathlib import Path

from houdinilens_cli import (
    build_doctor_report,
    discover_houdini_pref_dirs,
    ensure_packages_installed,
    generate_client_config,
    install_package,
    main as cli_main,
)


class CliTests(unittest.TestCase):
    def test_doctor_report_fields(self):
        report = build_doctor_report(port=19877)
        self.assertEqual(report["houdinilens_version"], "3.2.1")
        self.assertTrue(report["mcp_package_installed"])
        self.assertIn("installed_packages", report)
        self.assertIn("hardware", report)
        self.assertIn("command_port_listening", report)

    def test_install_package_dry_run_install_and_uninstall(self):
        with tempfile.TemporaryDirectory() as tmp:
            dry = install_package(pref_dir=tmp, port=9888, dry_run=True)
            self.assertFalse(os.path.exists(dry["target"]))
            self.assertTrue(dry["manifest"]["enable"])
            self.assertIn({"HOUDINILENS_AUTOSTART": "1"}, dry["manifest"]["env"])

            installed = install_package(pref_dir=tmp, port=9888, dry_run=False)
            self.assertTrue(os.path.isfile(installed["target"]))
            with open(installed["target"], "r", encoding="utf-8") as handle:
                data = json.load(handle)
            self.assertIn({"HOUDINILENS_PORT": "9888"}, data["env"])
            self.assertIn({"HOUDINILENS_AUTOSTART": "1"}, data["env"])

            disabled = install_package(autostart=False, pref_dir=tmp, port=9888, dry_run=False)
            with open(disabled["target"], "r", encoding="utf-8") as handle:
                disabled_data = json.load(handle)
            self.assertNotIn({"HOUDINILENS_AUTOSTART": "1"}, disabled_data["env"])

            removed = install_package(pref_dir=tmp, uninstall=True)
            self.assertTrue(removed["existed"])
            self.assertFalse(os.path.exists(removed["target"]))

    def test_discover_and_ensure_packages_installed(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "Library" / "Preferences" / "houdini" / "22.0").mkdir(parents=True)
            (home / "houdini21.0").mkdir(parents=True)
            (home / "houdini18.5").mkdir(parents=True)  # Too old (< 19.5), ignored.

            dirs = discover_houdini_pref_dirs(base_home=home)
            self.assertEqual(
                dirs,
                [
                    home / "Library" / "Preferences" / "houdini" / "22.0",
                    home / "houdini21.0",
                ],
            )

            installed = ensure_packages_installed(autostart=True, port=9877, base_home=home)
            self.assertEqual(len(installed), 2)
            for item in installed:
                self.assertTrue(os.path.isfile(item["target"]))

            # CLI auto mode honors HOUDINI_USER_PREF_DIR cleanly without touching real ~.
            pref_override = home / "override_pref"
            prev_env = os.environ.get("HOUDINI_USER_PREF_DIR")
            os.environ["HOUDINI_USER_PREF_DIR"] = str(pref_override)
            try:
                self.assertEqual(cli_main(["install-package", "--houdini-version", "auto"]), 0)
                self.assertTrue((pref_override / "packages" / "HoudiniLens.json").is_file())
            finally:
                if prev_env is None:
                    os.environ.pop("HOUDINI_USER_PREF_DIR", None)
                else:
                    os.environ["HOUDINI_USER_PREF_DIR"] = prev_env

    def test_generate_config_all_clients(self):
        default_cc = generate_client_config("claude-code")
        self.assertNotIn(
            "HOUDINILENS_PORT",
            default_cc["config"]["mcpServers"]["houdinilens"]["env"],
        )
        default_codex = generate_client_config("codex")
        self.assertNotIn("HOUDINILENS_PORT", default_codex["config"])

        for client in ("claude-code", "claude-desktop", "cursor", "codex", "vscode", "gemini", "antigravity"):
            cfg = generate_client_config(client, tool_mode="tool_search", port=9901)
            if client == "codex":
                self.assertEqual(cfg["format"], "toml")
                self.assertIn('HOUDINILENS_TOOL_MODE = "tool_search"', cfg["config"])
                self.assertIn('HOUDINILENS_PORT = "9901"', cfg["config"])
            elif client == "vscode":
                self.assertEqual(cfg["config"]["servers"]["houdinilens"]["type"], "stdio")
                self.assertEqual(cfg["config"]["servers"]["houdinilens"]["env"]["HOUDINILENS_PORT"], "9901")
            else:
                self.assertEqual(
                    cfg["config"]["mcpServers"]["houdinilens"]["env"]["HOUDINILENS_PORT"],
                    "9901",
                )

    def test_cli_main_entrypoint(self):
        self.assertEqual(cli_main(["doctor", "--json", "--port", "19877"]), 0)
        self.assertEqual(cli_main(["sessions", "--list"]), 0)


if __name__ == "__main__":
    unittest.main()
