#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/lib/install_ollama.sh"

# The rootless Linux provisioner must be used even when sudo is present.
(
    detect_os() { echo linux; }
    sudo() { echo "unexpected sudo" >&2; return 91; }
    curl() { echo "unexpected legacy installer" >&2; return 92; }
    python3() { [[ "$1" == "$ROOT/lib/ollama_user_install.py" ]] || return 93; printf "%s\n" "$(command -v bash)"; }
    ensure_ollama_installed
)

REMOTE_PAYLOAD='{"models":[{"name":"qwen3.8:27b"}]}'
CURL_URL_FILE="$(mktemp)"
trap 'rm -f "$CURL_URL_FILE"' EXIT
ERRORS=""
LOCAL_CALLS=()

curl() {
    local url="${!#}"
    printf '%s' "$url" > "$CURL_URL_FILE"
    [[ "$url" == *"/api/tags" ]] || return 2
    printf '%s' "$REMOTE_PAYLOAD"
}
tui_error() { ERRORS+="$*\n"; }
tui_success() { :; }
ensure_ollama_installed() { LOCAL_CALLS+=(install); }
start_ollama_service() { LOCAL_CALLS+=(start); }
pull_model() { LOCAL_CALLS+=("pull:$1"); }

OLLAMA_HOST="https://192.168.1.20:11434"
setup_ollama qwen3.8:27b
[[ "$(cat "$CURL_URL_FILE")" == "https://192.168.1.20:11434/api/tags" ]]
[[ ${#LOCAL_CALLS[@]} -eq 0 ]]

ERRORS=""
if setup_ollama missing-model; then
    echo "expected missing remote model to fail" >&2
    exit 1
fi
[[ "$ERRORS" == *"not found on remote Ollama"* ]]
[[ ${#LOCAL_CALLS[@]} -eq 0 ]]

REMOTE_PAYLOAD='invalid-json'
ERRORS=""
if setup_ollama; then
    echo "expected invalid remote response to fail" >&2
    exit 1
fi
[[ "$ERRORS" == *"invalid model list"* ]]

unset OLLAMA_HOST
LOCAL_CALLS=()
setup_ollama qwen3.8:27b
[[ "${LOCAL_CALLS[*]}" == "install start pull:qwen3.8:27b" ]]
