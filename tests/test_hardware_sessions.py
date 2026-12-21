import os
import tempfile
import unittest

from houdinilens_hardware import compute_worker_budget, detect_hardware_profile
from houdinilens_sessions import SessionRegistry, pid_is_alive


class HardwareTests(unittest.TestCase):
    def test_detect_hardware_profile_structure(self):
        profile = detect_hardware_profile(refresh=True)
        self.assertGreaterEqual(profile["cpu"]["logical_cores"], 1)
        self.assertGreaterEqual(profile["cpu"]["physical_cores"], 1)
        self.assertIn("memory", profile)
        self.assertIn("gpus", profile)
        self.assertIn("houdini_binaries", profile)
        self.assertIn("budget_gui_active", profile)
        self.assertIn("budget_headless_only", profile)

    def test_budget_reserves_headroom_for_gui_and_selects_karma_xpu_nvidia(self):
        profile = {
            "cpu": {"logical_cores": 16, "physical_cores": 8},
            "memory": {"total_ram_mb": 65536, "available_ram_mb": 48000},
            "gpus": [{"index": 0, "name": "RTX 4090", "vendor": "nvidia", "vram_total_mb": 24576}],
            "opencl": {"available": False},
        }
        gui_budget = compute_worker_budget(profile, gui_active=True)
        hl_budget = compute_worker_budget(profile, gui_active=False)
        self.assertEqual(gui_budget["recommended_karma_engine"], "xpu")
        self.assertTrue(gui_budget["supports_opencl"])
        self.assertGreaterEqual(hl_budget["schedulable_cores"], gui_budget["schedulable_cores"])
        self.assertGreaterEqual(gui_budget["recommended_hython_workers"], 1)
        self.assertGreaterEqual(gui_budget["recommended_threads_per_worker"], 1)

    def test_budget_apple_silicon_and_cpu_fallback(self):
        apple_profile = {
            "cpu": {"logical_cores": 12, "physical_cores": 12},
            "memory": {"total_ram_mb": 32768, "available_ram_mb": 24000},
            "gpus": [{"index": 0, "name": "Apple M3 Max", "vendor": "apple", "vram_total_mb": 32768}],
            "opencl": {},
        }
        self.assertEqual(compute_worker_budget(apple_profile)["recommended_karma_engine"], "xpu")

        cpu_only = {
            "cpu": {"logical_cores": 4, "physical_cores": 4},
            "memory": {"total_ram_mb": 16384, "available_ram_mb": 12000},
            "gpus": [],
            "opencl": {},
        }
        budget = compute_worker_budget(cpu_only)
        self.assertEqual(budget["recommended_karma_engine"], "cpu")
        self.assertGreaterEqual(budget["recommended_hython_workers"], 1)

    def test_budget_small_nvidia_vram_falls_back_to_cpu(self):
        small_gpu = {
            "cpu": {"logical_cores": 8, "physical_cores": 4},
            "memory": {"total_ram_mb": 16384, "available_ram_mb": 12000},
            "gpus": [{"index": 0, "name": "GTX 1050", "vendor": "nvidia", "vram_total_mb": 4096}],
            "opencl": {},
        }
        self.assertEqual(compute_worker_budget(small_gpu)["recommended_karma_engine"], "cpu")


class SessionRegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.registry = SessionRegistry(runtime_dir=self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_register_priority_order_update_and_unregister(self):
        self.registry.register_session(
            session_id="worker-1", port=19001, kind="headless_worker", pid=os.getpid()
        )
        self.registry.register_session(
            session_id="primary-1", port=19003, kind="headless_primary", pid=os.getpid()
        )
        self.registry.register_session(
            session_id="gui-1", port=19005, kind="gui", pid=os.getpid(), hip_file="/shots/a.hip"
        )
        sessions = self.registry.list_sessions()
        self.assertEqual([s["session_id"] for s in sessions], ["gui-1", "primary-1", "worker-1"])

        resolved = self.registry.resolve_session()
        self.assertEqual(resolved["session_id"], "gui-1")

        updated = self.registry.update_session("gui-1", hip_file="/shots/b.hip", metadata={"frame": 42})
        self.assertEqual(updated["hip_file"], "/shots/b.hip")
        self.assertEqual(updated["metadata"]["frame"], 42)

        self.assertTrue(self.registry.unregister_session("gui-1"))
        self.assertEqual(self.registry.resolve_session()["session_id"], "primary-1")

    def test_prunes_dead_pids(self):
        self.assertTrue(pid_is_alive(os.getpid()))
        self.assertFalse(pid_is_alive(999999999))
        self.registry.register_session(
            session_id="dead-1", port=19010, kind="gui", pid=999999999
        )
        self.assertEqual(self.registry.list_sessions(prune_dead=True), [])
        self.assertEqual(list(os.listdir(self.tmp.name)), [])

    def test_resolve_fallback_when_empty(self):
        fallback = self.registry.resolve_session(default_host="127.0.0.1", default_port=9900)
        self.assertTrue(fallback["fallback"])
        self.assertEqual(fallback["port"], 9900)
        self.assertEqual(fallback["status_port"], 9901)

    def test_rejects_invalid_kind_and_missing_session(self):
        with self.assertRaises(ValueError):
            self.registry.register_session(kind="bogus")
        with self.assertRaises(ValueError):
            self.registry.resolve_session(session_id="missing-id")


if __name__ == "__main__":
    unittest.main()
