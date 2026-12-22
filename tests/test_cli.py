import json
import os
import tempfile
import unittest

from houdinilens_cli import (
    build_doctor_report,
    generate_client_config,
    install_package,
    main as cli_main,
)


class CliTests(unittest.TestCase):
    def test_doctor_report_fields(self):
        report = build_doctor_report(port=19877)
        self.assertEqual(report["houdinilens_version"], "3.1.0")
        self.assertTrue(report["mcp_package_installed"])
        self.assertIn("hardware", report)
        self.assertIn("command_port_listening", report)

    def test_install_package_dry_run_install_and_uninstall(self):
        with tempfile.TemporaryDirectory() as tmp:
            dry = install_package(autostart=True, pref_dir=tmp, port=9888, dry_run=True)
            self.assertFalse(os.path.exists(dry["target"]))
            self.assertTrue(dry["manifest"]["enable"])

            installed = install_package(autostart=True, pref_dir=tmp, port=9888, dry_run=False)
            self.assertTrue(os.path.isfile(installed["target"]))
            with open(installed["target"], "r", encoding="utf-8") as handle:
                data = json.load(handle)
            self.assertIn({"HOUDINILENS_PORT": "9888"}, data["env"])
            self.assertIn({"HOUDINILENS_AUTOSTART": "1"}, data["env"])

            removed = install_package(pref_dir=tmp, uninstall=True)
            self.assertFalse(os.path.exists(removed["target"]))

    def test_generate_config_all_clients(self):
        for client in ("claude-code", "claude-desktop", "cursor", "codex", "vscode", "gemini", "antigravity"):
            cfg = generate_client_config(client, tool_mode="tool_search", port=9901)
            if client == "codex":
                self.assertEqual(cfg["format"], "toml")
                self.assertIn('HOUDINILENS_TOOL_MODE = "tool_search"', cfg["config"])
            elif client == "vscode":
                self.assertEqual(cfg["config"]["servers"]["houdinilens"]["type"], "stdio")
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
