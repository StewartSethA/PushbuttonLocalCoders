import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ollama_user_install as install


class UserInstallTests(unittest.TestCase):
    def test_release_tag_version(self):
        self.assertEqual(install.version("v0.40.21"), (0, 40, 21))
        self.assertEqual(install.version("Warning: client version is 0.40.21"), (0, 40, 21))

    def test_actual_write_access(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "models"
            self.assertEqual(install.writable_directory(path), path.resolve())
            self.assertEqual(list(path.iterdir()), [])
            obstruction = path / "file"
            obstruction.write_text("keep")
            with self.assertRaisesRegex(RuntimeError, "cannot write"):
                install.writable_directory(obstruction)
            self.assertEqual(obstruction.read_text(), "keep")

    def test_current_or_newer_system_binary_is_reused(self):
        with patch.object(install.shutil, "which", return_value="/usr/bin/ollama"), \
             patch.object(install, "binary_version", return_value=(0, 40, 22)), \
             patch.object(install, "latest_release", return_value={"tag_name": "v0.40.21"}), \
             patch.object(install, "provision") as provision:
            self.assertEqual(install.ensure_ollama(), "/usr/bin/ollama")
            provision.assert_not_called()

    def test_missing_or_stale_uses_user_prefix(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "private"
            for system, installed in [(None, None), ("/usr/bin/ollama", (0, 1, 0))]:
                with self.subTest(system=system), \
                     patch.dict(os.environ, {"OLLAMA_FLEET_INSTALL_DIR": str(root)}), \
                     patch.object(install.shutil, "which", return_value=system), \
                     patch.object(install, "binary_version", side_effect=lambda p: installed if str(p) == system else None), \
                     patch.object(install, "latest_release", return_value={"tag_name": "v0.40.21"}), \
                     patch.object(install, "provision", return_value=root / "v0.40.21/bin/ollama") as provision:
                    self.assertEqual(install.ensure_ollama(), str(root / "v0.40.21/bin/ollama"))
                    provision.assert_called_once_with(root.resolve(), {"tag_name": "v0.40.21"})

    def test_offline_reuses_working_binary(self):
        with patch.object(install.shutil, "which", return_value="/usr/bin/ollama"), \
             patch.object(install, "binary_version", return_value=(0, 40, 21)), \
             patch.object(install, "latest_release", side_effect=OSError("offline")):
            self.assertEqual(install.ensure_ollama(), "/usr/bin/ollama")

    def test_no_update_skips_network(self):
        with patch.object(install.shutil, "which", return_value="/usr/bin/ollama"), \
             patch.object(install, "binary_version", return_value=(0, 40, 21)), \
             patch.object(install, "latest_release") as latest:
            self.assertEqual(install.ensure_ollama(no_update=True), "/usr/bin/ollama")
            latest.assert_not_called()

if __name__ == "__main__":
    unittest.main()
