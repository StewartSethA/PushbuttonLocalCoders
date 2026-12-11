#!/usr/bin/env bash
# install_ollama.sh — Install Ollama on Linux or Mac, then pull the chosen model.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OLLAMA_INSTALL_LIB="$SCRIPT_DIR"
source "$SCRIPT_DIR/detect_hardware.sh"
source "$SCRIPT_DIR/tui.sh"

OLLAMA_MIN_VERSION="0.3.0"

# ── Remote service helpers ──────────────────────────────────────────────────────
ollama_api_base() {
    local host="${OLLAMA_HOST:-http://localhost:11434}"
    [[ "$host" == http://* || "$host" == https://* ]] || host="http://$host"
    printf '%s' "${host%/}"
}

is_remote_ollama() {
    [[ -n "${OLLAMA_HOST:-}" ]] || return 1
    python3 - "$OLLAMA_HOST" <<'PY'
from urllib.parse import urlsplit
import sys

value = sys.argv[1]
parts = urlsplit(value if "://" in value else f"http://{value}")
host = (parts.hostname or "").lower()
sys.exit(1 if host in {"localhost", "127.0.0.1", "::1"} else 0)
PY
}

check_remote_ollama() {
    local endpoint payload missing
    local model_tags=("$@")
    endpoint="$(ollama_api_base)"

    if ! payload=$(curl -fsS --max-time "${OLLAMA_CONNECT_TIMEOUT:-5}" "$endpoint/api/tags" 2>/dev/null); then
        tui_error "Cannot reach remote Ollama at $endpoint. Check the address and server firewall."
        return 1
    fi

    if ! missing=$(printf '%s' "$payload" | python3 -c '
import json
import sys

try:
    models = json.load(sys.stdin).get("models", []) or []
except Exception:
    raise SystemExit(1)

available = {model.get("name", "") for model in models if model.get("name")}
requested = sys.argv[1:]
print(", ".join(model for model in requested if model not in available))
' "${model_tags[@]}"); then
        tui_error "Remote Ollama at $endpoint returned an invalid model list."
        return 1
    fi

    if [[ -n "$missing" ]]; then
        tui_error "Model(s) not found on remote Ollama: $missing. Pull them on the serving machine first."
        return 1
    fi

    tui_success "Using remote Ollama at $endpoint ✓"
}

# ── Version helpers ────────────────────────────────────────────────────────────
version_gte() {
    # Returns 0 (true) if $1 >= $2 in semver
    local a b
    IFS='.' read -ra a <<< "$1"
    IFS='.' read -ra b <<< "$2"
    local i
    for (( i=0; i<3; i++ )); do
        local av=${a[$i]:-0}
        local bv=${b[$i]:-0}
        (( av > bv )) && return 0
        (( av < bv )) && return 1
    done
    return 0
}

# ── Installation ───────────────────────────────────────────────────────────────
install_ollama_linux() {
    local executable
    command -v python3 >/dev/null 2>&1 || {
        tui_error "Python 3 is required for user-local Ollama installation."
        return 1
    }
    # Official release archive, installed in the user's writable prefix.
    # Never invoke Ollama's system installer or request elevated privileges.
    if ! executable="$(python3 "$OLLAMA_INSTALL_LIB/ollama_user_install.py")"; then
        return 1
    fi
    [[ -x "$executable" ]] || { tui_error "No working Ollama executable: $executable"; return 1; }
    export PATH="$(dirname "$executable"):$PATH"
    hash -r
}

install_ollama_mac() {
    tui_step "Installing Ollama for macOS…"
    if command -v brew &>/dev/null; then
        brew install ollama
    else
        tui_info "Homebrew not found — downloading Ollama.app directly…"
        local tmp_dmg
        tmp_dmg=$(mktemp /tmp/ollama-XXXXXX.dmg)
        curl -fsSL "https://ollama.com/download/Ollama-darwin.dmg" -o "$tmp_dmg"
        hdiutil attach "$tmp_dmg" -quiet
        cp -R /Volumes/Ollama/Ollama.app /Applications/
        hdiutil detach /Volumes/Ollama -quiet
        rm -f "$tmp_dmg"
        # Add CLI to PATH
        if [[ ! -f /usr/local/bin/ollama ]]; then
            ln -sf /Applications/Ollama.app/Contents/Resources/ollama /usr/local/bin/ollama || true
        fi
    fi
}

ensure_ollama_installed() {
    local os
    os=$(detect_os)

    if [[ "$os" == linux ]]; then
        install_ollama_linux || return 1
        tui_success "User-accessible Ollama ready"
        return 0
    fi

    if command -v ollama &>/dev/null; then
        local current_ver
        current_ver=$(ollama --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || echo "0.0.0")
        if version_gte "$current_ver" "$OLLAMA_MIN_VERSION"; then
            tui_success "Ollama $current_ver already installed ✓"
            return 0
        else
            tui_warn "Ollama $current_ver is older than required $OLLAMA_MIN_VERSION — upgrading…"
        fi
    fi

    case "$os" in
        linux)   install_ollama_linux ;;
        mac)     install_ollama_mac   ;;
        windows) tui_error "Windows automatic install not yet supported. Download from https://ollama.com/download" ; return 1 ;;
        *)       tui_error "Unsupported OS: $os" ; return 1 ;;
    esac

    tui_success "Ollama installed ✓"
}

# ── Service management ─────────────────────────────────────────────────────────
start_ollama_service() {
    local endpoint logdir logfile attempts=0
    endpoint="$(ollama_api_base)"
    if curl -sf --max-time 3 "$endpoint/api/tags" &>/dev/null; then
        tui_success "Ollama service already running"
        return 0
    fi
    # No systemctl, sudo, or shared log files. The daemon runs as this user.
    logdir="${OLLAMA_LOCAL_LOG_DIR:-$HOME/.local/share/pushbutton/ollama/logs}"
    mkdir -p "$logdir" || return 1
    logfile="$logdir/serve.log"
    (umask 077; : >> "$logfile") || return 1
    export OLLAMA_HOST="$endpoint"
    nohup ollama serve >>"$logfile" 2>&1 &
    local pid=$!
    disown "$pid" 2>/dev/null || true
    tui_step "Waiting for user-owned Ollama service..."
    until curl -sf --max-time 3 "$endpoint/api/tags" &>/dev/null; do
        if ! kill -0 "$pid" 2>/dev/null; then
            tui_error "Ollama exited during startup. See $logfile"
            return 1
        fi
        sleep 1
        attempts=$((attempts + 1))
        if (( attempts > 30 )); then
            tui_error "Ollama did not start within 30 seconds. See $logfile"
            return 1
        fi
    done
    tui_success "Ollama service running"
}

# ── Model pull ─────────────────────────────────────────────────────────────────
pull_model() {
    local model_tag="$1"
    local exact_tag="$model_tag"
    [[ "${exact_tag##*/}" == *:* ]] || exact_tag="$exact_tag:latest"
    if ollama list 2>/dev/null | awk -v tag="$exact_tag" 'NR > 1 && $1 == tag { found=1 } END { exit !found }'; then
        tui_success "Model $model_tag already present ✓"
        return 0
    fi

    tui_step "Pulling model: $model_tag (this may take a while)…"
    ollama pull "$model_tag" || return 1
    tui_success "Model $model_tag pulled ✓"
}

# ── Entrypoint ─────────────────────────────────────────────────────────────────
setup_ollama() {
    local model_tags=("$@")
    if is_remote_ollama; then
        check_remote_ollama "${model_tags[@]}"
        return $?
    fi

    ensure_ollama_installed || return 1
    start_ollama_service || return 1
    local model_tag
    for model_tag in "${model_tags[@]}"; do
        [[ -z "$model_tag" ]] && continue
        pull_model "$model_tag" || return 1
    done
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    setup_ollama "${1:-}"
fi
