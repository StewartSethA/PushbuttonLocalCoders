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
# GGML schedulers may count CPU plus every visible GPU against a 16-backend
# limit. Do not reuse an unverified daemon on a host with >=16 NVIDIA devices.
# An explicitly narrow CUDA mask is honored; otherwise the quick single-agent
# path uses one GPU. The separate fleet launcher supplies one daemon per card.
private_ollama_endpoint() {
    local port
    port="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')" || return 1
    export OLLAMA_HOST="http://127.0.0.1:$port"
    OLLAMA_PRIVATE_GPU_DAEMON=1
    tui_info "Isolated Ollama endpoint: $OLLAMA_HOST (parallel=${OLLAMA_NUM_PARALLEL:-backend default}, context=${OLLAMA_CONTEXT_LENGTH:-backend default})"
}

prepare_ollama_local_endpoint() {
    OLLAMA_PRIVATE_GPU_DAEMON=0
    if [[ "$(detect_os)" != linux ]] || ! command -v nvidia-smi >/dev/null 2>&1; then
        if [[ "${PUSHBUTTON_QUICK_PRIVATE_OLLAMA:-0}" == 1 ]]; then private_ollama_endpoint || return 1; fi
        return 0
    fi
    local devices gpu count=0 mask_count=0 item
    local -a all_devices=() selected=()
    if ! devices="$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null)"; then
        if [[ "${PUSHBUTTON_QUICK_PRIVATE_OLLAMA:-0}" == 1 ]]; then private_ollama_endpoint || return 1; fi
        return 0
    fi
    while IFS= read -r gpu; do
        [[ -n "$gpu" ]] && all_devices+=("$gpu")
    done <<< "$devices"
    count=${#all_devices[@]}
    if (( count < 16 )); then
        if [[ "${PUSHBUTTON_QUICK_PRIVATE_OLLAMA:-0}" == 1 ]]; then private_ollama_endpoint || return 1; fi
        return 0
    fi
    if [[ "${CUDA_VISIBLE_DEVICES+x}" == x ]]; then
        if [[ -n "$CUDA_VISIBLE_DEVICES" && "$CUDA_VISIBLE_DEVICES" != -1 ]]; then
            IFS=, read -r -a selected <<< "$CUDA_VISIBLE_DEVICES"
            mask_count=${#selected[@]}
            if (( mask_count >= 16 )); then
                export CUDA_VISIBLE_DEVICES="${selected[0]}"
                tui_warn "CUDA mask contains $mask_count GPUs; limiting the single-agent daemon to $CUDA_VISIBLE_DEVICES to avoid GGML scheduler overflow."
            fi
        fi
    else
        export CUDA_VISIBLE_DEVICES="${all_devices[0]}"
        tui_warn "$count NVIDIA GPUs detected; quick single-agent Ollama will use $CUDA_VISIBLE_DEVICES. Use --ollama-fleet for independent workers."
    fi
    export OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1 OLLAMA_SCHED_SPREAD=false
    # The old daemon may have been started before the mask was set. A fresh
    # loopback port avoids silently reconnecting to it or modifying its state.
    private_ollama_endpoint
}

cleanup_private_ollama() {
    if [[ -n "${OLLAMA_PRIVATE_GPU_PID:-}" ]]; then
        kill "$OLLAMA_PRIVATE_GPU_PID" 2>/dev/null || true
        wait "$OLLAMA_PRIVATE_GPU_PID" 2>/dev/null || true
        OLLAMA_PRIVATE_GPU_PID=""
    fi
}

probe_ollama_inference() {
    local model="$1" endpoint payload
    endpoint="$(ollama_api_base)"
    payload="$(python3 -c 'import json,sys; print(json.dumps({"model":sys.argv[1],"prompt":"Hi","stream":False,"options":{"num_predict":1}}))' "$model")" || return 1
    tui_info "Testing actual local inference for $model before agent launch..."
    if ! curl -fsS --max-time "${OLLAMA_PROBE_TIMEOUT:-300}" -H 'Content-Type: application/json' -d "$payload" "$endpoint/api/generate" >/dev/null; then
        tui_error "Inference probe failed for $model at $endpoint. Check the Ollama daemon log; no agent will be launched."
        return 1
    fi
}

start_ollama_service() {
    local endpoint logdir logfile attempts=0
    prepare_ollama_local_endpoint || return 1
    endpoint="$(ollama_api_base)"
    if [[ "$OLLAMA_PRIVATE_GPU_DAEMON" == 0 ]] && curl -sf --max-time 3 "$endpoint/api/tags" &>/dev/null; then
        tui_success "Ollama service already running"
        return 0
    fi
    # No systemctl, sudo, or shared log files. The daemon runs as this user.
    logdir="${OLLAMA_LOCAL_LOG_DIR:-$HOME/.local/share/pushbutton/ollama/logs}"
    mkdir -p "$logdir" || return 1
    logfile="$logdir/serve.log"
    if [[ "$OLLAMA_PRIVATE_GPU_DAEMON" == 1 ]]; then logfile="$logdir/serve-${endpoint##*:}.log"; fi
    (umask 077; : >> "$logfile") || return 1
    export OLLAMA_HOST="$endpoint"
    nohup ollama serve </dev/null >>"$logfile" 2>&1 &
    local pid=$!
    if [[ "$OLLAMA_PRIVATE_GPU_DAEMON" == 1 ]]; then
        OLLAMA_PRIVATE_GPU_PID="$pid"
        trap cleanup_private_ollama EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM
        trap 'exit 129' HUP
    else
        disown "$pid" 2>/dev/null || true
    fi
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
    tui_success "Ollama service running (log: $logfile)"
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
        if [[ "${OLLAMA_PRIVATE_GPU_DAEMON:-0}" == 1 ]]; then
            probe_ollama_inference "$model_tag" || return 1
        fi
    done
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    setup_ollama "${1:-}"
fi
