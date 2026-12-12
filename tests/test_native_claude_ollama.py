import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

class NativeClaudeTests(unittest.TestCase):
    def run_launch(self, available=True, exit_code=0):
        with tempfile.TemporaryDirectory() as tmp:
            shell = r'''
set -euo pipefail
source "$1/lib/install_claude.sh"
claude_has_controlling_tty(){ return 0; }
tui_info(){ :; }
tui_header(){ :; }
tui_error(){ printf '%s\n' "$*" >&2; }
run_direct_ollama_session(){ echo UNEXPECTED_FALLBACK; return 91; }
run_claude_on_tty(){
    printf 'LAUNCH:%s %s\n' "$1" "$2"
    printf 'ENDPOINT:%s\n' "$ANTHROPIC_BASE_URL"
    printf 'TOKEN:%s\n' "$ANTHROPIC_AUTH_TOKEN"
    printf 'API_KEY:%s\n' "$ANTHROPIC_API_KEY"
    printf 'CLIENT_CLASSIFIER:%s MODEL:%s\n' "$CLAUDE_CODE_AUTO_MODE_SERVER" "$CLAUDE_CODE_AUTO_MODE_MODEL"
    return "$3"  # replaced below with test exit status
}
'''
            shell = shell.replace('return "$3"  # replaced below with test exit status',
                                  f"return {exit_code}")
            if available:
                shell += "\nclaude(){ :; }\n"
            else:
                shell += "\ncommand(){ if [[ \"$*\" == '-v claude' ]]; then return 1; fi; builtin command \"$@\"; }\n"
            shell += '\nlaunch_interactive_claude_session qwen4 "$HOME"\n'
            env = dict(os.environ, HOME=tmp, PUSHBUTTON_CONFIG_DIR=tmp,
                       OLLAMA_HOST="127.0.0.1:11434", ANTHROPIC_API_KEY="cloud-secret")
            env.pop("CLAUDE_CODE_AUTO_MODE_SERVER", None)
            env.pop("CLAUDE_CODE_AUTO_MODE_MODEL", None)
            return subprocess.run(["bash", "-c", shell, "test", str(ROOT)],
                                  env=env, text=True, capture_output=True)

    def test_actual_claude_with_local_endpoint(self):
        result = self.run_launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("LAUNCH:--model qwen4", result.stdout)
        self.assertIn("ENDPOINT:http://127.0.0.1:11434", result.stdout)
        self.assertIn("TOKEN:ollama", result.stdout)
        self.assertIn("API_KEY:\n", result.stdout)
        self.assertIn("CLIENT_CLASSIFIER:0 MODEL:qwen4", result.stdout)
        self.assertNotIn("cloud-secret", result.stdout)

    def test_missing_claude_is_failure_not_chat(self):
        result = self.run_launch(available=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Claude Code is unavailable", result.stderr)
        self.assertNotIn("UNEXPECTED_FALLBACK", result.stdout)

    def test_agent_failure_is_propagated(self):
        result = self.run_launch(exit_code=17)
        self.assertEqual(result.returncode, 17)
        self.assertNotIn("UNEXPECTED_FALLBACK", result.stdout)

if __name__ == "__main__":
    unittest.main()
