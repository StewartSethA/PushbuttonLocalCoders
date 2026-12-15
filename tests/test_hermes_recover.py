"""Offline tests for operator recovery gates (no production process or service access)."""
import importlib.machinery
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

path = Path(__file__).resolve().parents[1] / "hermes-recover"
loader = importlib.machinery.SourceFileLoader("recovery", str(path))
spec = importlib.util.spec_from_loader(loader.name, loader)
r = importlib.util.module_from_spec(spec)
loader.exec_module(r)


class RecoveryTests(unittest.TestCase):
    def test_exact_fleet_home(self):
        h = Path("/home/test/fleet")
        a = ["/usr/bin/python3", "/old/hermes_ollama_fleet.py", "--fleet-service",
             "--fleet-home", str(h), "--gpus", "14"]
        result = r.replacement_argv(a, "/usr/bin/python3", h, Path("/release"))
        self.assertEqual(result[1], "/release/lib/hermes_ollama_fleet.py")
        self.assertEqual(result[2:], a[2:])
        with self.assertRaises(r.RecoveryError):
            r.replacement_argv(a, "/usr/bin/python3", Path("/wrong"), Path("/release"))

    def test_duplicate_home_refused(self):
        with self.assertRaises(r.RecoveryError):
            r.option(["--fleet-home", "/a", "--fleet-home=/b"], "--fleet-home")

    def test_socket_gate(self):
        rows = ['LISTEN 0 5 127.0.0.1:19296 0.0.0.0:* users:(("python",pid=12,fd=4))',
                'ESTAB 0 0 127.0.0.1:10000 127.0.0.1:19282 users:(("python",pid=12,fd=5))',
                'ESTAB 0 0 127.0.0.1:20000 127.0.0.1:19282 users:(("python",pid=123,fd=5))']
        self.assertEqual(r.listener_and_connections(rows, 12, 19296), (True, 1))
        self.assertEqual(r.listener_and_connections(rows, 123, 19296), (False, 1))

    def test_discovery_without_ready(self):
        row = 'LISTEN 0 5 127.0.0.1:19296 0.0.0.0:* users:(("python",pid=12,fd=4))'
        h = dict(status="ok", replicas=13, available_replicas=9, requests=7279,
                 prefix_affinity_hits=3309)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(r, "socket_rows", return_value=[row]), patch.object(r, "health", return_value=h):
                self.assertEqual(r.router_port(Path(tmp), pid=12), 19296)
                self.assertEqual(r.router_port(Path(tmp), 19296, 12), 19296)
                with self.assertRaises(r.RecoveryError):
                    r.router_port(Path(tmp), 19295, 12)

    def test_discovery_refuses_ambiguity_and_foreign_listener(self):
        rows = ['LISTEN 0 5 127.0.0.1:19296 0.0.0.0:* users:(("python",pid=12,fd=4))',
                'LISTEN 0 5 127.0.0.1:19297 0.0.0.0:* users:(("python",pid=12,fd=5))',
                'LISTEN 0 5 127.0.0.1:19298 0.0.0.0:* users:(("python",pid=123,fd=4))']
        h = dict(status="ok", replicas=1, available_replicas=1, requests=0, prefix_affinity_hits=0)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(r, "socket_rows", return_value=rows), patch.object(r, "health", return_value=h):
                with self.assertRaises(r.RecoveryError):
                    r.router_port(Path(tmp), pid=12)
                with self.assertRaises(r.RecoveryError):
                    r.router_port(Path(tmp), 19298, 12)
                self.assertEqual(r.router_port(Path(tmp), 19297, 12), 19297)

    def test_external_gateway_guard(self):
        with patch.object(r, "fleet_gateway_processes", return_value=[
            (100, ["/user.slice/fleet.service"]), (101, ["/user.slice/session.scope"]),
            (102, ["/user.slice/fleet.service/child"])]):
            self.assertEqual(r.external_gateways(Path("/fleet"), "/user.slice/fleet.service"), [101])

    def test_quote(self):
        self.assertEqual(r.systemd_quote("/a b/%"), '"/a b/%%"')
        with self.assertRaises(r.RecoveryError):
            r.systemd_quote("bad\nvalue")

    def test_activation_requires_checkpoint(self):
        from types import SimpleNamespace
        with patch.object(r, "load_prepared") as load:
            with self.assertRaises(r.RecoveryError):
                r.activate(SimpleNamespace(checkpointed=False), Path("/home/test"), "x", Path("/state"))
            load.assert_not_called()

    def test_uncheckpointed_requires_interrupt_consent(self):
        from types import SimpleNamespace
        with patch.object(r, "load_prepared") as load:
            with self.assertRaises(r.RecoveryError):
                r.activate(SimpleNamespace(checkpointed=False, accept_uncheckpointed=True,
                           interrupt_active=False), Path("/home/test"), "x", Path("/state"))
            load.assert_not_called()
            load.side_effect = r.RecoveryError("test preflight stop")
            with self.assertRaisesRegex(r.RecoveryError, "test preflight stop"):
                r.activate(SimpleNamespace(checkpointed=False, accept_uncheckpointed=True,
                           interrupt_active=True), Path("/home/test"), "x", Path("/state"))
            load.assert_called_once()

    def test_stopped_failed_service(self):
        with patch.object(r.Path, "iterdir", return_value=[]):
            self.assertTrue(r.stopped_fleet({"ActiveState": "failed", "MainPID": "0", "ControlPID": "0"}, "fleet.service"))
            self.assertFalse(r.stopped_fleet({"ActiveState": "failed", "MainPID": "0", "ControlPID": "12"}, "fleet.service"))
            self.assertFalse(r.stopped_fleet({"ActiveState": "activating", "MainPID": "0"}, "fleet.service"))

    def test_continue_requires_explicit_consent(self):
        from types import SimpleNamespace
        with patch.object(r, "load_prepared") as load:
            with self.assertRaises(r.RecoveryError):
                r.continue_activation(SimpleNamespace(accept_uncheckpointed=False, interrupt_active=True), Path("/fleet"), "unit", Path("/state"))
            load.assert_not_called()

    def test_handoff_requires_stopped_fleet(self):
        with patch.object(r, "unit_properties", return_value={"ActiveState": "active", "MainPID": "12"}), patch.object(r, "fleet_gateway_processes") as scan:
            with self.assertRaises(r.RecoveryError):
                r.cold_handoff(Path("/fleet"), "unit")
            scan.assert_not_called()

    def test_handoff_refuses_respawn(self):
        with patch.object(r, "unit_properties", return_value={"ActiveState": "inactive", "MainPID": "0"}), patch.object(r, "fleet_gateway_processes", side_effect=[[], [(123, [])]]), patch.object(r, "terminate_external_gateway") as kill:
            with self.assertRaisesRegex(r.RecoveryError, "appeared"):
                r.cold_handoff(Path("/fleet"), "unit")
            kill.assert_not_called()

    def test_handoff_quiet(self):
        with patch.object(r, "unit_properties", return_value={"ActiveState": "inactive", "MainPID": "0"}), patch.object(r, "fleet_gateway_processes", return_value=[]), patch.object(r.time, "sleep") as sleep:
            r.cold_handoff(Path("/fleet"), "unit")
            self.assertEqual(sleep.call_count, 5)

    def test_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "nested" / "file"
            r.atomic(p, "first")
            r.atomic(p, "second")
            self.assertEqual(p.read_text(), "second")


if __name__ == "__main__":
    unittest.main()
