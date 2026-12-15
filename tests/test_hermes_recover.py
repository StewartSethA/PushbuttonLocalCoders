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

    def test_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "nested" / "file"
            r.atomic(p, "first")
            r.atomic(p, "second")
            self.assertEqual(p.read_text(), "second")


if __name__ == "__main__":
    unittest.main()
