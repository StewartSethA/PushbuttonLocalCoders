"""Portable launch routing, native context preflight and durable session tests."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
import hermes_local_ollama as native


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        tree = self.root / "checkout with spaces"
        tree.mkdir()
        (tree / "lib").mkdir()
        shutil.copy2(ROOT / "hermes-local", tree / "hermes-local")
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.launcher = self.bin / "hermes-local"
        self.launcher.symlink_to(tree / "hermes-local")
        for module in ("hermes_local_ollama", "hermes_ollama_fleet"):
            (tree / "lib" / (module + ".py")).write_text(
                f"import json, sys\nprint(json.dumps([{module!r}, *sys.argv[1:]]))\n")
        self.env = dict(os.environ, PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
                        HOME=str(self.root / "home"))
        self.env.pop("CUDA_VISIBLE_DEVICES", None)
        # macOS readlink without GNU -f support and no usable NVIDIA driver.
        for name, script in {"uname": 'echo "${FAKE_OS:-Darwin}"',
                             "readlink": f'[[ "$1" != -f ]] || exit 9\nexec {shutil.which("readlink")} "$@"',
                             "nvidia-smi": 'exit 1'}.items():
            path = self.bin / name
            path.write_text("#!/bin/bash\n" + script + "\n")
            path.chmod(0o755)

    def invoke(self, *args, **changes):
        result = subprocess.run(["bash", str(self.launcher), *args], env=dict(self.env, **changes),
                                text=True, capture_output=True, check=True, timeout=5)
        return json.loads(result.stdout)

    def test_mac_installed_symlink_and_resume(self):
        self.assertEqual(self.invoke("qwen3.8:27b", "--tui", "--resume"),
                         ["hermes_local_ollama", "qwen3.8:27b", "--tui", "--resume"])
        self.assertEqual(self.invoke(), ["hermes_local_ollama"])

    def test_cpu_linux_uses_native_without_nvidia(self):
        self.assertEqual(self.invoke("q38", "--resume", FAKE_OS="Linux"),
                         ["hermes_local_ollama", "q38", "--resume"])

    def test_explicit_fleet_flag_in_either_position(self):
        expected = ["hermes_ollama_fleet", "qwen3.8:27b", "--persistent", "--tui", "--resume", "latest"]
        self.assertEqual(self.invoke("qwen3.8:27b", "--ollama-fleet", "--persistent", "--tui", "--resume"), expected)
        self.assertEqual(self.invoke("--ollama-fleet", "qwen3.8:27b", "--persistent", "--tui", "--resume", "latest"), expected)

    def test_native_override_and_nvidia_default(self):
        (self.bin / "nvidia-smi").write_text("#!/bin/bash\nexit 0\n")
        self.assertEqual(self.invoke("q38", "--ollama", "--tui", FAKE_OS="Linux"),
                         ["hermes_local_ollama", "q38", "--tui"])
        result = subprocess.run(["bash", str(self.launcher), "q38", "--tui"],
                                env=dict(self.env, FAKE_OS="Linux"), capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("claude_local_plan.py", result.stderr)
        self.assertNotIn("hermes_local_ollama", result.stdout)


class NativeTests(unittest.TestCase):
    def test_context_auto_and_explicit(self):
        with mock.patch.object(native, "available_memory_mib", return_value=49152):
            self.assertEqual(native.choose_context("auto", [native.DEFAULT_MODEL], 1), 262144)
            self.assertEqual(native.choose_context("auto", ["other:model"], 1), 65536)
        with mock.patch.object(native, "available_memory_mib", return_value=8192):
            self.assertEqual(native.choose_context("auto", [native.DEFAULT_MODEL], 1), 65536)
        self.assertEqual(native.choose_context("131072", ["model"], 2), 131072)
        with self.assertRaises(ValueError):
            native.choose_context("4096", ["model"], 1)

    def test_role_mapping_and_model_validation(self):
        self.assertEqual(native.role_models(["a", "b", "c", "d"]), ("b", "a", "b", "c", "d"))
        self.assertEqual(native.normalized_tag("q38"), native.DEFAULT_MODEL)
        with self.assertRaises(ValueError):
            native.normalized_tag("bad:cloud")
        with self.assertRaises(ValueError):
            native.normalized_tag("qwen@quant=Q4")

    def test_preflight_checks_default_openai_context_without_override(self):
        def response(_url, path, data=None, timeout=5):
            if path == "/api/tags":
                return {"models": [{"name": "qwen3.8:27b"}]}
            if path == "/api/show":
                return {"model_info": {"qwen.context_length": 262144}}
            if path == "/v1/chat/completions":
                self.assertNotIn("options", data)
                self.assertNotIn("num_ctx", data)
                return {"choices": [{}]}
            if path == "/api/ps":
                return {"models": [{"name": "qwen3.8:27b", "context_length": self.actual, "size_vram": 1}]}
            self.fail(path)
        self.actual = 262144
        with mock.patch.object(native, "api", side_effect=response), mock.patch.object(native.subprocess, "run") as run:
            native.verify_models("ollama", "http://127.0.0.1:1", {}, [native.DEFAULT_MODEL], 262144)
            run.assert_not_called()
            self.actual = 4096
            with self.assertRaisesRegex(RuntimeError, "context_length=4096"):
                native.verify_models("ollama", "http://127.0.0.1:1", {}, [native.DEFAULT_MODEL], 262144)

    def test_launch_then_resume_uses_same_profile_and_model(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.dict(os.environ, {
                "CLAUDE_LOCAL_STATE": temp, "CLAUDE_LOCAL_CONTEXT": "65536"}, clear=True):
            with mock.patch.object(native, "ensure_hermes", return_value="hermes"), \
                 mock.patch.object(native, "ensure_native_ollama", return_value="ollama"), \
                 mock.patch.object(native, "start_daemon", return_value=("http://127.0.0.1:1", {}, mock.Mock())), \
                 mock.patch.object(native, "verify_models") as verify, \
                 mock.patch.object(native, "configure_profiles", return_value="pushbutton-manager") as configure, \
                 mock.patch.object(native.subprocess, "call", return_value=0) as launch:
                self.assertEqual(native.main([native.DEFAULT_MODEL, "--tui"]), 0)
                launch.assert_called_with(["hermes", "-p", "pushbutton-manager", "--tui"])
                self.assertEqual(native.main(["--tui", "--resume", "latest"]), 0)
                launch.assert_called_with(["hermes", "-p", "pushbutton-manager", "--tui", "--resume", "latest"])
                self.assertEqual(verify.call_args.args[3], [native.DEFAULT_MODEL])
                self.assertEqual(configure.call_args.args[1:3], ("pushbutton", [native.DEFAULT_MODEL]))
                self.assertEqual(json.loads((Path(temp) / "hermes-native/pushbutton/models.json").read_text()), [native.DEFAULT_MODEL])

    def test_auto_context_retries_but_explicit_context_fails(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.dict(os.environ, {"CLAUDE_LOCAL_STATE": temp}, clear=True):
            with mock.patch.object(native, "ensure_hermes", return_value="hermes"), \
                 mock.patch.object(native, "ensure_native_ollama", return_value="ollama"), \
                 mock.patch.object(native, "available_memory_mib", return_value=49152), \
                 mock.patch.object(native, "start_daemon", return_value=("http://127.0.0.1:1", {}, mock.Mock())) as start, \
                 mock.patch.object(native, "verify_models", side_effect=[native.ContextProbeError("not enough memory"), None]) as verify, \
                 mock.patch.object(native, "configure_profiles", return_value="pushbutton-manager") as configure, \
                 mock.patch.object(native.subprocess, "call", return_value=0):
                self.assertEqual(native.main([native.DEFAULT_MODEL, "--tui"]), 0)
                self.assertEqual([call.args[2] for call in start.call_args_list], [262144, 131072])
                self.assertEqual(configure.call_args.args[4]["context"], 131072)
                start.reset_mock()
                verify.side_effect = native.ContextProbeError("not enough memory")
                with self.assertRaises(native.ContextProbeError):
                    native.main([native.DEFAULT_MODEL, "--tui", "--context", "262144"])
                start.assert_called_once()

    def test_existing_profiles_are_not_recreated(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.dict(os.environ, {"HERMES_HOME": temp}):
            for role in native.ROLE_NAMES:
                profile = Path(temp) / "profiles" / f"pushbutton-{role}"
                profile.mkdir(parents=True)
                (profile / "SOUL.md").write_text("my instructions")
            args = native.parse_args([native.DEFAULT_MODEL, "--tui"])
            with mock.patch.object(native.subprocess, "run") as run:
                native.configure_profiles("hermes", "pushbutton", [native.DEFAULT_MODEL], "http://127.0.0.1:1",
                                          native.resolve_budget(65536), args)
            self.assertTrue(all(call.args[0][1] == "-p" for call in run.call_args_list))
            self.assertEqual((Path(temp) / "profiles/pushbutton-manager/SOUL.md").read_text(), "my instructions")


if __name__ == "__main__":
    unittest.main()
