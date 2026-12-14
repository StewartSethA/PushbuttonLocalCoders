#!/usr/bin/env bash
# install_claude.sh — Install Claude Code and bridge it to a local Ollama model.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/detect_hardware.sh"
source "$SCRIPT_DIR/tui.sh"

PUSHBUTTON_CONFIG_DIR="${PUSHBUTTON_CONFIG_DIR:-$HOME/.config/pushbutton}"
CLAUDE_GATEWAY_PORT="${PUSHBUTTON_CLAUDE_GATEWAY_PORT:-4000}"
CLAUDE_GATEWAY_HOST="${PUSHBUTTON_CLAUDE_GATEWAY_HOST:-127.0.0.1}"
CLAUDE_GATEWAY_MODEL="${PUSHBUTTON_CLAUDE_GATEWAY_MODEL:-pushbutton-local}"
LITELLM_PYPI_SPEC="${LITELLM_PYPI_SPEC:-litellm[proxy]==1.98.0}"

prepend_python_user_bin_to_path() {
    if ! command -v python3 &>/dev/null; then
        return 0
    fi

    local user_base
    user_base="$(python3 -m site --user-base 2>/dev/null || true)"
    if [[ -n "$user_base" ]]; then
        export PATH="$user_base/bin:$PATH"
    fi
}

generate_local_claude_api_key() {
    if command -v openssl &>/dev/null; then
        openssl rand -hex 16
        return 0
    fi

    printf 'pushbutton-local-%s-%s\n' "$$" "$(date +%s)"
}

# ── Installation ───────────────────────────────────────────────────────────────
install_claude_cli() {
    export PATH="$HOME/.local/bin:$PATH"
    if command -v claude >/dev/null 2>&1; then
        tui_success "Claude Code already installed"
        return 0
    fi
    tui_step "Installing native Claude Code..."
    if ! curl -fsSL https://claude.ai/install.sh | bash; then
        tui_error "Native Claude Code installation failed; see installer output above."
        return 1
    fi
    hash -r
    command -v claude >/dev/null 2>&1 || {
        tui_error "Claude Code executable not found after installation."
        return 1
    }
    tui_success "Claude Code installed"
}

install_nodejs() {
    local os="$1"
    command -v node >/dev/null 2>&1 && command -v npm >/dev/null 2>&1 && return 0
    if ! [[ "${PUSHBUTTON_ALLOW_SYSTEM_INSTALL:-0}" == 1 ]]; then
        tui_warn "Node.js/npm missing; load a site module or install them in your user environment."
        return 1
    fi
    case "$os" in
        linux)
            if command -v apt-get &>/dev/null; then
                curl -fsSL https://deb.nodesource.com/setup_lts.x | sudo -E bash - 2>/dev/null
                sudo apt-get install -y nodejs 2>/dev/null
            elif command -v dnf &>/dev/null; then
                sudo dnf module install nodejs:lts -y 2>/dev/null
            elif command -v brew &>/dev/null; then
                brew install node
            else
                tui_warn "Cannot auto-install Node.js. Visit https://nodejs.org"
            fi
            ;;
        mac)
            if command -v brew &>/dev/null; then
                brew install node
            else
                tui_warn "Homebrew not found. Visit https://nodejs.org to install Node.js"
            fi
            ;;
    esac
}

# ── API key configuration ──────────────────────────────────────────────────────
configure_claude_api_key() {
    if [[ -n "${ANTHROPIC_API_KEY:-}" ]]; then
        tui_success "ANTHROPIC_API_KEY already set ✓"
        return 0
    fi

    local config_file="$PUSHBUTTON_CONFIG_DIR/claude.env"
    mkdir -p "$(dirname "$config_file")"

    if [[ -f "$config_file" ]]; then
        # shellcheck source=/dev/null
        source "$config_file"
        if [[ -n "${ANTHROPIC_API_KEY:-}" ]]; then
            export ANTHROPIC_API_KEY
            tui_success "ANTHROPIC_API_KEY loaded from $config_file ✓"
            return 0
        fi
    fi

    if [[ "${PUSHBUTTON_PROMPT_FOR_ANTHROPIC_KEY:-0}" == "1" ]] && [[ -r /dev/tty ]]; then
        printf "\n" > /dev/tty
        printf "Enter your Anthropic API key (leave blank to skip):\n" > /dev/tty
        read -r -s ANTHROPIC_API_KEY < /dev/tty
        printf "\n" > /dev/tty
        if [[ -n "$ANTHROPIC_API_KEY" ]]; then
            printf 'ANTHROPIC_API_KEY=%q\n' "$ANTHROPIC_API_KEY" > "$config_file"
            chmod 600 "$config_file"
            export ANTHROPIC_API_KEY
            tui_success "API key saved to $config_file"
            return 0
        fi
    fi

    tui_info "No Anthropic API key configured; local Claude Code sessions will use the Ollama bridge."
}

# ── Cloud model aliases ────────────────────────────────────────────────────────
# Returns the best available Claude model for the given role.
# Roles: orchestrator | developer | reviewer
claude_model_for_role() {
    local role="${1:-orchestrator}"
    # Prefer the latest available model; fall back gracefully
    local default_model="claude-opus-4-5"
    case "$role" in
        orchestrator) echo "${CLAUDE_ORCHESTRATOR_MODEL:-claude-opus-4-5}" ;;
        developer)    echo "${CLAUDE_DEVELOPER_MODEL:-claude-sonnet-4-5}"  ;;
        reviewer)     echo "${CLAUDE_REVIEWER_MODEL:-claude-haiku-4-5}"    ;;
        *)            echo "$default_model" ;;
    esac
}

ensure_litellm_proxy() {
    prepend_python_user_bin_to_path

    if command -v litellm &>/dev/null; then
        tui_success "LiteLLM proxy available ✓"
        return 0
    fi

    if ! command -v python3 &>/dev/null; then
        tui_warn "python3 not found; cannot install LiteLLM bridge for local Claude Code."
        return 1
    fi

    if ! command -v pip3 &>/dev/null; then
        tui_warn "pip3 not found; cannot install LiteLLM bridge for local Claude Code."
        return 1
    fi

    tui_step "Installing LiteLLM proxy…"
    local install_log="$PUSHBUTTON_CONFIG_DIR/litellm-install.log"
    mkdir -p "$PUSHBUTTON_CONFIG_DIR"
    if ! pip3 install --user "$LITELLM_PYPI_SPEC" >>"$install_log" 2>&1; then
        if ! pip3 install "$LITELLM_PYPI_SPEC" 2>&1 | tee -a "$install_log"; then
            tui_warn "LiteLLM install failed; falling back to direct Ollama chat."
            return 1
        fi
    fi

    prepend_python_user_bin_to_path

    if command -v litellm &>/dev/null; then
        tui_success "LiteLLM proxy installed ✓"
        return 0
    fi

    tui_warn "LiteLLM installed but not found in PATH."
    return 1
}

write_local_claude_gateway_config() {
    local model_tag="${1:?model_tag required}"
    local gateway_config="$PUSHBUTTON_CONFIG_DIR/litellm.local.yaml"
    local ollama_host="${OLLAMA_HOST:-http://127.0.0.1:11434}"

    mkdir -p "$PUSHBUTTON_CONFIG_DIR"
    cat > "$gateway_config" <<EOF
model_list:
  - model_name: $CLAUDE_GATEWAY_MODEL
    litellm_params:
      model: ollama_chat/$model_tag
      api_base: ${ollama_host%/}
EOF

    echo "$gateway_config"
}

start_local_claude_gateway() {
    local model_tag="${1:?model_tag required}"
    local pid_file="$PUSHBUTTON_CONFIG_DIR/litellm.pid"
    local log_file="$PUSHBUTTON_CONFIG_DIR/litellm.log"
    local base_url="http://$CLAUDE_GATEWAY_HOST:$CLAUDE_GATEWAY_PORT"
    local gateway_config

    if ! [[ "$CLAUDE_GATEWAY_PORT" =~ ^[0-9]+$ ]] || (( CLAUDE_GATEWAY_PORT < 1 || CLAUDE_GATEWAY_PORT > 65535 )); then
        tui_warn "Invalid PUSHBUTTON_CLAUDE_GATEWAY_PORT: $CLAUDE_GATEWAY_PORT"
        return 1
    fi

    gateway_config="$(write_local_claude_gateway_config "$model_tag")"

    ensure_litellm_proxy || return 1

    if [[ -f "$pid_file" ]]; then
        local existing_pid
        existing_pid="$(<"$pid_file")"
        if [[ -n "$existing_pid" ]] && kill -0 "$existing_pid" 2>/dev/null; then
            kill "$existing_pid" 2>/dev/null || true
            local shutdown_attempts=0
            while kill -0 "$existing_pid" 2>/dev/null; do
                sleep 1
                shutdown_attempts=$((shutdown_attempts + 1))
                if (( shutdown_attempts > 5 )); then
                    tui_warn "Timed out waiting for the previous LiteLLM bridge to stop."
                    break
                fi
            done
        fi
        rm -f "$pid_file"
    fi

    tui_step "Starting local Claude Code gateway on $base_url …"
    nohup litellm --config "$gateway_config" --host "$CLAUDE_GATEWAY_HOST" --port "$CLAUDE_GATEWAY_PORT" \
        >"$log_file" 2>&1 &
    echo "$!" > "$pid_file"

    local attempts=0
    until curl -sf "$base_url/health/liveliness" &>/dev/null || curl -sf "$base_url/health" &>/dev/null; do
        sleep 1
        attempts=$((attempts + 1))
        if (( attempts > 30 )); then
            tui_warn "Local Claude Code gateway did not start. Check $log_file"
            return 1
        fi
    done

    tui_success "Local Claude Code gateway running ✓"
}

run_direct_ollama_session() {
    local model_tag="${1:?model_tag required}"
    local session_dir="${2:-$PWD}"
    if ! command -v ollama &>/dev/null; then
        tui_warn "Ollama CLI is unavailable; use the configured Claude gateway or install the Ollama CLI for direct sessions."
        return 1
    fi
    (cd "$session_dir" && ollama run "$model_tag" < /dev/tty > /dev/tty 2> /dev/tty)
}

# Use Ollama's native Anthropic-compatible endpoint. Do not launch a different
# application on failure, and never route a local session to Anthropic.
claude_ollama_base_url() {
    local host="${OLLAMA_HOST:-http://127.0.0.1:11434}"
    case "$host" in http://*|https://*) ;; *) host="http://$host";; esac
    printf '%s\n' "${host%/}"
}

claude_has_controlling_tty() {
    ( : </dev/tty >/dev/tty ) 2>/dev/null
}

run_claude_on_tty() {
    claude "$@" </dev/tty >/dev/tty 2>/dev/tty
}

launch_interactive_claude_session() {
    local model_tag="${1:?model_tag required}"
    local session_dir="${2:-$PWD}"
    local base_url
    base_url="$(claude_ollama_base_url)"
    command -v claude >/dev/null 2>&1 || {
        tui_error "Claude Code is unavailable. Install Claude Code and rerun; no Ollama chat fallback."
        return 1
    }
    claude_has_controlling_tty || {
        tui_error "Claude Code needs a controlling terminal. Run this installer from a terminal."
        return 1
    }
    tui_header "Starting Claude Code"
    tui_info "Workspace: $session_dir"
    tui_info "Model: $model_tag (native Ollama Anthropic API at $base_url)"
    (
        cd "$session_dir" || exit 1
        # Keep local settings/sessions separate from the user's cloud account.
        export CLAUDE_CONFIG_DIR="${PUSHBUTTON_OLLAMA_CLAUDE_CONFIG_DIR:-$PUSHBUTTON_CONFIG_DIR/claude-ollama}"
        mkdir -p "$CLAUDE_CONFIG_DIR" || exit 1
        unset CLAUDE_CODE_USE_BEDROCK CLAUDE_CODE_USE_VERTEX CLAUDE_CODE_USE_FOUNDRY
        unset ANTHROPIC_CUSTOM_HEADERS
        export ANTHROPIC_BASE_URL="$base_url"
        export ANTHROPIC_AUTH_TOKEN=ollama
        export ANTHROPIC_API_KEY=""
        export ANTHROPIC_MODEL="$model_tag"
        export ANTHROPIC_DEFAULT_HAIKU_MODEL="$model_tag"
        export ANTHROPIC_DEFAULT_SONNET_MODEL="$model_tag"
        export ANTHROPIC_DEFAULT_OPUS_MODEL="$model_tag"
        export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
        # Ollama has no Anthropic-hosted command-safety classifier.
        # Use Claude's real client-side classifier, never disable approvals.
        export CLAUDE_CODE_AUTO_MODE_SERVER="${CLAUDE_CODE_AUTO_MODE_SERVER:-0}"
        export CLAUDE_CODE_AUTO_MODE_MODEL="${CLAUDE_CODE_AUTO_MODE_MODEL:-$model_tag}"
        export CLAUDE_CODE_MAX_TOOL_USE_CONCURRENCY="${CLAUDE_CODE_MAX_TOOL_USE_CONCURRENCY:-1}"
        export API_TIMEOUT_MS="${API_TIMEOUT_MS:-1800000}"
        export CLAUDE_STREAM_IDLE_TIMEOUT_MS="${CLAUDE_STREAM_IDLE_TIMEOUT_MS:-900000}"
        local -a launch_args=(--model "$model_tag")
        if [[ -n "${PUSHBUTTON_QUICK_PERMISSION_MODE:-}" ]]; then
            launch_args+=(--permission-mode "$PUSHBUTTON_QUICK_PERMISSION_MODE")
        fi
        if [[ -n "${PUSHBUTTON_QUICK_RESUME:-}" ]]; then
            launch_args+=(--resume "$PUSHBUTTON_QUICK_RESUME")
        elif [[ "${PUSHBUTTON_QUICK_CONTINUE:-0}" == 1 ]]; then
            launch_args+=(--continue)
        fi
        run_claude_on_tty "${launch_args[@]}"
    )
}

setup_claude() {
    install_claude_cli
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    setup_claude
fi
