import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

class ExplicitQuickModelTests(unittest.TestCase):
    def test_piped_quick_setup_uses_only_requested_tag(self):
        # Exercise the actual quick entrypoint and selector with stubbed
        # provisioning. No downloads, inference, or interactive input needed.
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, HOME=tmp)
            script = (ROOT / "install.sh").read_text()
            start = script.index("mode_quick() {")
            end = script.index("\nmode_explore() {", start)
            body = script[start:end]
            shell = r'''
set -euo pipefail
source "$1/lib/select_model.sh"
tui_info(){ :; }
tui_header(){ :; }
tui_warn(){ :; }
print_model_recommendation(){ echo UNEXPECTED_RECOMMENDATION; return 91; }
configure_model_plan(){ echo UNEXPECTED_PLAN; return 91; }
setup_ollama(){ printf 'PULL:%s\n' "$@"; }
benchmark_selected_models(){ echo UNEXPECTED_BENCHMARK; return 91; }
maybe_run_post_setup_benchmark(){ echo UNEXPECTED_BENCHMARK; return 91; }
setup_claude(){ :; }
claude_ollama_base_url(){ echo http://127.0.0.1:11434; }
launch_interactive_claude_session(){ printf 'LAUNCH:%s\n' "$1"; }
MODEL_EXPLICIT=true
SELECTED_MODEL=qwen4
RUN_BENCHMARK=ask
BENCHMARK_FRAMEWORK=ollama
BENCHMARK_CONTEXT_SWEEP=no
ENTRY_SCRIPT=install.sh
RUNTIME_ENV_FILE=runtime.env
'''
            collector = script[script.index("collect_requested_models() {"):script.index("\nprint_help() {")]
            result = subprocess.run(["bash", "-c", shell + collector + "\n" + body + "\nmode_quick\n",
                                     "test", str(ROOT)], env=env, text=True,
                                    input="", capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual([line for line in result.stdout.splitlines()
                              if line.startswith("PULL:")], ["PULL:qwen4"])
            self.assertIn("LAUNCH:qwen4", result.stdout)
            self.assertNotIn("UNEXPECTED", result.stdout)

if __name__ == "__main__":
    unittest.main()
