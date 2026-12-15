"""Actual Git application/rollback tests in a disposable local repository."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("queue_patch", Path(__file__).resolve().parents[1] / "lib/hermes_queue_patch.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class Lifecycle(unittest.TestCase):
    def test_check_apply_rollback_preserve_unrelated_edit_and_refuse_live_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            def git(*args):
                return subprocess.check_output(["git", "-C", str(source), *args], stderr=subprocess.STDOUT)
            git("init")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.invalid")
            (source / "old.py").write_text("x = 1\n")
            (source / "goal.py").write_text("budget = 20\n")
            git("add", ".")
            git("commit", "-m", "fixture")
            revision = git("rev-parse", "HEAD").decode().strip()
            (source / "goal.py").write_text("budget = 1000000\n")
            patches = root / "patches"
            patches.mkdir()
            (patches / "fixture.patch").write_text(
                "diff --git a/old.py b/old.py\n--- a/old.py\n+++ b/old.py\n"
                "@@ -1 +1 @@\n-x = 1\n+x = 2\n"
                "diff --git a/new.py b/new.py\nnew file mode 100644\n"
                "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+y = 3\n")
            with patch.multiple(mod, ROOT=root, PATCHES={revision:"fixture.patch"},
                                EXISTING=("old.py",), NEW=("new.py",), TARGETS=("old.py","new.py")):
                self.assertEqual(mod.change(source, "check"), "clean")
                with self.assertRaisesRegex(RuntimeError, "offline-maintenance"):
                    mod.change(source, "apply")
                with patch.object(mod, "active_owners", return_value=["123"]):
                    with self.assertRaisesRegex(RuntimeError, "live Hermes"):
                        mod.change(source, "apply", True)
                self.assertEqual((source/"old.py").read_text(), "x = 1\n")
                with patch.object(mod, "active_owners", return_value=[]):
                    self.assertEqual(mod.change(source, "apply", True), "patched")
                    self.assertEqual(mod.change(source, "apply", True), "patched")
                    self.assertEqual(mod.change(source, "rollback", True), "clean")
                self.assertEqual((source/"goal.py").read_text(), "budget = 1000000\n")
                self.assertFalse((source/"new.py").exists())
                (source/"old.py").write_text("x = 9\n")
                with self.assertRaisesRegex(RuntimeError, "locally modified"):
                    mod.change(source, "check")
                self.assertEqual((source/"old.py").read_text(), "x = 9\n")

    def test_bundle_exact_source_and_partial_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            def git(*args):
                return subprocess.check_output(["git", "-C", str(source), *args], stderr=subprocess.STDOUT)
            git("init")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.invalid")
            for name in ("queue", "goal"):
                (source / (name + ".py")).write_text("x = 1\n")
            git("add", ".")
            git("commit", "-m", "fixture")
            revision = git("rev-parse", "HEAD").decode().strip()
            patches = root / "patches"
            patches.mkdir()
            for name in ("queue", "goal"):
                p = name + ".py"
                (patches / (name + ".patch")).write_text(
                    f"diff --git a/{p} b/{p}\n--- a/{p}\n+++ b/{p}\n@@ -1 +1 @@\n-x = 1\n+x = 2\n")
            with patch.multiple(mod, ROOT=root, PATCHES={revision: "queue.patch"},
                                GOAL_PATCHES={revision: "goal.patch"}, EXISTING=("queue.py",), NEW=(),
                                GOAL_EXISTING=("goal.py",), GOAL_NEW=()), patch.object(mod, "active_owners", return_value=[]):
                self.assertEqual(mod.change_bundle(source, "check"), ("clean", "clean"))
                mod.change(source, "apply", True)
                self.assertEqual(mod.change_bundle(source, "check"), ("patched", "clean"))
                with self.assertRaisesRegex(RuntimeError, "offline-maintenance"):
                    mod.change_bundle(source, "apply")
                self.assertEqual(mod.change_bundle(source, "apply", True), ("patched", "patched"))
                self.assertEqual(mod.change_bundle(source, "rollback", True), ("clean", "clean"))

if __name__ == "__main__":
    unittest.main()
