#!/usr/bin/env bash
# Run on macOS after exiting Claude; restart only the user's Ollama app.
set -euo pipefail
[[ "$(uname -s)" == Darwin ]] || { echo "macOS required"; exit 1; }
command -v ollama >/dev/null
command -v python3 >/dev/null
model=qwen4
ref=main
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
base="https://raw.githubusercontent.com/StewartSethA/PushbuttonLocalCoders/$ref"
curl -fsSL "$base/lib/ollama_parallel_probe.py" -o "$tmp/probe.py"
curl -fsSL "$base/lib/mac_claude_probe.py" -o "$tmp/claude-probe.py"
# Do not restart a service on another host or a manually managed daemon.
case "${OLLAMA_HOST:-127.0.0.1:11434}" in
  127.0.0.1:11434|localhost:11434|http://127.0.0.1:11434|http://localhost:11434) ;;
  *) echo "Unsupported OLLAMA_HOST; use the local Ollama app."; exit 1;;
esac
export OLLAMA_HOST=127.0.0.1:11434
launchctl setenv OLLAMA_NUM_PARALLEL 2
launchctl setenv OLLAMA_CONTEXT_LENGTH 65536
if pgrep -x Ollama >/dev/null 2>&1; then
  osascript -e 'quit app "Ollama"'
fi
for i in {1..30}; do
  if ! curl -fsS --max-time 1 http://127.0.0.1:11434/api/version >/dev/null 2>&1; then break; fi
  sleep 1
done
if curl -fsS --max-time 1 http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
  echo "FAIL: existing Ollama server still responds. Stop its owner safely; no processes killed."
  exit 1
fi
open -a Ollama
for i in {1..60}; do
  if curl -fsS --max-time 1 http://127.0.0.1:11434/api/version >/dev/null 2>&1; then break; fi
  sleep 1
done
curl -fsS --max-time 3 http://127.0.0.1:11434/api/version >/dev/null
# Verify the existing tag, do not download another model during this test.
ollama show "$model" >/dev/null
echo "PASS  Ollama restarted with requested two slots."
python3 "$tmp/probe.py" http://127.0.0.1:11434 "$model" --anthropic --context 65536
export CLAUDE_CODE_AUTO_MODE_SERVER=0
export CLAUDE_CODE_AUTO_MODE_MODEL="$model"
export CLAUDE_CODE_MAX_TOOL_USE_CONCURRENCY=1
export API_TIMEOUT_MS=1800000
echo "PASS  Native Anthropic API concurrency."
report="$HOME/.local/state/pushbutton/mac-claude-tests"
mkdir -p "$report"
python3 "$tmp/claude-probe.py" "$model" "$report"
echo "Resuming your existing Claude conversation in Auto mode."
# Resume using the original native Ollama launcher and its original session directory.
ollama launch claude --model "$model" --yes -- --resume --permission-mode auto </dev/tty >/dev/tty 2>/dev/tty
