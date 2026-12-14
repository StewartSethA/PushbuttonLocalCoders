import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
INSTALLERS = ("install.sh", "install-claude-local.sh",
              "install-hermes-local.sh", "install-coder-local.sh")

def block(name):
    content = (ROOT / name).read_text()
    return content.split("# BEGIN PORTABLE BOOTSTRAP", 1)[1].split("# END PORTABLE BOOTSTRAP", 1)[0].split("\n", 1)[1]

class BootstrapTests(unittest.TestCase):
    def git(self, *args):
        subprocess.run(["git", *map(str, args)], check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.remote = self.root / "source"
        self.remote.mkdir()
        self.git("init", "-b", "main", self.remote)
        (self.remote / "lib").mkdir()
        (self.remote / "lib/pushbutton_folders.sh").write_text("# fixture\n")
        self.git("-C", self.remote, "add", ".")
        self.git("-C", self.remote, "-c", "user.name=Test", "-c",
                 "user.email=test@example.invalid", "commit", "-m", "initial")
        self.install = self.root / "install"

    def run_bootstrap(self, policy="safe", remote=None):
        env = dict(os.environ, REPO_URL=str(remote or self.remote), REF="main")
        env.pop("PUSHBUTTON_REF", None)
        return subprocess.run(["bash", "-c", "set -euo pipefail\n" + block("install.sh") +
                               '\npb_bootstrap "$1" "$2"\nprintf "DEST=%s\\n" "$DEST"\n',
                               "bootstrap", str(self.install), policy],
                              text=True, capture_output=True, env=env)

    def test_blocks_identical(self):
        for name in INSTALLERS:
            self.assertEqual(block(name), block("install.sh"), name)

    def test_missing_git_never_elevates_by_default(self):
        for installer in INSTALLERS:
            with self.subTest(installer=installer):
                script = block(installer) + """
unset PUSHBUTTON_ALLOW_SYSTEM_INSTALL
git() { return 127; }
sudo() { echo unexpected-elevation >&2; return 99; }
apt-get() { echo unexpected-package-manager >&2; return 99; }
dnf() { echo unexpected-package-manager >&2; return 99; }
pb_require_git
"""
                result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("git is required", result.stderr)
                self.assertNotIn("unexpected-", result.stderr)

    def test_fresh_then_existing_state(self):
        self.install.mkdir()
        state = self.install / "claude-local"
        state.mkdir()
        (state / "session").write_text("keep")
        for _ in range(2):
            result = self.run_bootstrap()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("DEST=" + str(self.install / "PushbuttonLocalCoders"), result.stdout)
        self.assertEqual((state / "session").read_text(), "keep")

    def test_legacy_root_reused(self):
        self.git("clone", self.remote, self.install)
        result = self.run_bootstrap()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("DEST=" + str(self.install) + "\n", result.stdout)
        self.assertFalse((self.install / "PushbuttonLocalCoders").exists())

    def test_obstruction_preserved_and_recovery_reused(self):
        obstruction = self.install / "PushbuttonLocalCoders"
        obstruction.mkdir(parents=True)
        (obstruction / "important").write_text("keep")
        recovery = self.install / "PushbuttonLocalCoders-recovery-1"
        for _ in range(2):
            result = self.run_bootstrap()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("DEST=" + str(recovery), result.stdout)
        self.assertEqual((obstruction / "important").read_text(), "keep")
        self.assertFalse((self.install / "PushbuttonLocalCoders-recovery-2").exists())

    def test_empty_destination(self):
        (self.install / "PushbuttonLocalCoders").mkdir(parents=True)
        result = self.run_bootstrap()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.install / "PushbuttonLocalCoders/.git").exists())

    def test_failed_clone_preserves_obstruction_and_diagnostic(self):
        self.install.mkdir()
        (self.install / "PushbuttonLocalCoders").write_text("keep")
        result = self.run_bootstrap(remote=self.root / "missing")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("fatal:", result.stderr)
        self.assertEqual((self.install / "PushbuttonLocalCoders").read_text(), "keep")

if __name__ == "__main__":
    unittest.main()
