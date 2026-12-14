#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════════════════
# PushbuttonLocalCoders — One-shot bootstrap installer
#
# Quick start (curl install):
#   curl -fsSL https://raw.githubusercontent.com/StewartSethA/PushbuttonLocalCoders/main/install.sh | bash
#
# Or clone and run:
#   git clone https://github.com/StewartSethA/PushbuttonLocalCoders.git
#   cd PushbuttonLocalCoders && bash install.sh [options]
#
# Modes:
#   --quick          Just get me running (default): install Ollama + Claude CLI,
#                    prompt before pulling modern coder models.
#   --explore        Explore better/faster models: run hardware ablation to find
#                    the optimal model and quantisation for this machine.
#   --agent          Wrap a project directory in a sandboxed Docker agent team.
#   --monitor        Launch live GPU/CPU/node monitor TUI.
#   --build-llamacpp Build llama.cpp with GPU optimisations.
#   --submit-benchmarks  Prepare a benchmark contribution file for a PR.
#   --help           Show this help.
# ═══════════════════════════════════════════════════════════════════════════════
set -euo pipefail

REPO_URL="${PUSHBUTTON_REPO_URL:-https://github.com/StewartSethA/PushbuttonLocalCoders.git}"
REF="${PUSHBUTTON_REF:-main}"
INSTALL_DIR="${PUSHBUTTON_DIR:-$HOME/.local/share/pushbutton}"
CONFIG_DIR="$HOME/.config/pushbutton"
SCRIPT_DIR=""

if [[ ${BASH_SOURCE[0]+set} ]]; then
    SCRIPT_PATH="${BASH_SOURCE[0]}"
elif [[ -n "${0:-}" ]] && [[ -f "$0" ]]; then
    SCRIPT_PATH="$0"
fi

if [[ -n "${SCRIPT_PATH:-}" ]]; then
    SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
fi

# ── Determine lib directory ────────────────────────────────────────────────────
# When run via curl pipe the script is downloaded to a tmp file without the lib/
# directory next to it, so we clone the repo first.
# BEGIN PORTABLE BOOTSTRAP (kept identical in curl-safe installers)
# The install root may contain persistent state, or be a legacy checkout.
# Never remove or rename an existing path to make room for a clone.
pb_usable_checkout() {
    [[ -f "$1/lib/pushbutton_folders.sh" || ( -f "$1/install.sh" && -f "$1/lib/tui.sh" ) ]]
}
pb_own_checkout() {
    local origin expected
    [[ -e "$1/.git" ]] || return 1
    git -C "$1" rev-parse --git-dir >/dev/null 2>&1 || return 1
    origin="$(git -C "$1" remote get-url origin 2>/dev/null || true)"
    if [[ -n "$origin" ]]; then
        origin="$(printf '%s' "$origin" | tr '[:upper:]' '[:lower:]')"
        expected="$(printf '%s' "$REPO_URL" | tr '[:upper:]' '[:lower:]')"
        origin="${origin%.git}"; expected="${expected%.git}"
        # Recognize HTTPS and SSH spellings of the same GitHub repository.
        case "$origin" in git@github.com:*) origin="https://github.com/${origin#git@github.com:}";; ssh://git@github.com/*) origin="https://github.com/${origin#ssh://git@github.com/}";; esac
        [[ "$origin" == "$expected" ]] && return 0
        return 1
    fi
    pb_usable_checkout "$1"
}
pb_require_git() {
    git --version >/dev/null 2>&1 && return 0
    if ! [[ "${PUSHBUTTON_ALLOW_SYSTEM_INSTALL:-0}" == 1 ]]; then
        printf '%s\n' '[pushbutton] git is required; load or install Git in your user environment and rerun.' >&2
        return 1
    fi
    if [[ "$(uname -s)" == Darwin ]]; then
        if ! git --version >/dev/null 2>&1; then
            if command -v brew >/dev/null 2>&1; then brew install git || return 1
            else
                printf '%s\n' '[pushbutton] Git requires Xcode Command Line Tools. Run xcode-select --install, then rerun the installer.' >&2
                return 1
            fi
        fi
    fi
    if ! command -v git >/dev/null 2>&1; then
        if command -v apt-get >/dev/null 2>&1; then
            sudo apt-get update || true
            sudo apt-get install -y git ca-certificates || return 1
        elif command -v dnf >/dev/null 2>&1; then
            sudo dnf install -y git ca-certificates || return 1
        fi
    fi
    git --version >/dev/null 2>&1 || { printf '%s\n' '[pushbutton] Git is unavailable; install Git and rerun.' >&2; return 1; }
}
pb_bootstrap() {
    local root="$1" policy="$2" candidate suffix=0
    pb_require_git || return 1
    # A direct checkout override and the old root-as-checkout layout both work.
    if pb_own_checkout "$root/PushbuttonLocalCoders"; then
        DEST="$root/PushbuttonLocalCoders"
    elif pb_own_checkout "$root"; then
        DEST="$root"
    else
        mkdir -p "$root" || return 1
        candidate="$root/PushbuttonLocalCoders"
        while [[ -e "$candidate" || -L "$candidate" ]]; do
            if pb_own_checkout "$candidate"; then break; fi
            if [[ -d "$candidate" && ! -L "$candidate" && -z "$(ls -A "$candidate")" ]]; then break; fi
            printf '[pushbutton] Preserving existing path: %s\n' "$candidate" >&2
            suffix=$((suffix + 1))
            candidate="$root/PushbuttonLocalCoders-recovery-$suffix"
        done
        DEST="$candidate"
    fi
    if pb_own_checkout "$DEST"; then
        printf '[pushbutton] Updating existing checkout at %s (%s)\n' "$DEST" "$REF"
        if git -C "$DEST" fetch "$REPO_URL" "$REF"; then
            # Keep historical installer-managed replacement semantics only
            # for the canonical managed checkout, never for a legacy root.
            if [[ "$policy" == managed && "$DEST" == "$root/PushbuttonLocalCoders" ]]; then
                git -C "$DEST" checkout -q -f --detach FETCH_HEAD || return 1
            elif [[ "$policy" == detached && "$DEST" == "$root/PushbuttonLocalCoders" ]]; then
                git -C "$DEST" checkout -q --detach FETCH_HEAD || return 1
            elif ! git -C "$DEST" merge --ff-only FETCH_HEAD; then
                printf '%s\n' '[pushbutton] Local checkout could not be fast-forwarded; keeping it unchanged.' >&2
                pb_usable_checkout "$DEST" || return 1
            fi
        else
            if [[ -n "${PUSHBUTTON_REF:-}" ]] || ! pb_usable_checkout "$DEST"; then return 1; fi
            printf '%s\n' '[pushbutton] Update failed; reusing the existing checkout without deleting any files.' >&2
        fi
    else
        printf '[pushbutton] Cloning PushbuttonLocalCoders to %s (%s)\n' "$DEST" "$REF"
        git clone --depth=1 --branch "$REF" "$REPO_URL" "$DEST" || {
            printf '[pushbutton] Clone failed at %s; see Git diagnostic above. No existing files were deleted.\n' "$DEST" >&2
            return 1
        }
    fi
    pb_usable_checkout "$DEST" || {
        printf '[pushbutton] Incomplete checkout at %s; launcher assets are missing.\n' "$DEST" >&2
        return 1
    }
}
# END PORTABLE BOOTSTRAP

bootstrap_repo() {
    if [[ -n "$SCRIPT_DIR" ]] && [[ -d "$SCRIPT_DIR/lib" ]]; then
        LIB_DIR="$SCRIPT_DIR/lib"
        AGENTS_DIR="$SCRIPT_DIR/agents"
        ENTRY_SCRIPT="$SCRIPT_DIR/install.sh"
        return 0
    fi

    pb_bootstrap "$INSTALL_DIR" safe || exit 1
    LIB_DIR="$DEST/lib"
    AGENTS_DIR="$DEST/agents"
    ENTRY_SCRIPT="$DEST/install.sh"
}

bootstrap_repo

# ── Load libraries ─────────────────────────────────────────────────────────────
source "$LIB_DIR/tui.sh"
source "$LIB_DIR/detect_hardware.sh"
source "$LIB_DIR/select_model.sh"
source "$LIB_DIR/install_ollama.sh"
source "$LIB_DIR/install_claude.sh"
source "$LIB_DIR/install_llamacpp.sh"
source "$LIB_DIR/benchmark.sh"
source "$LIB_DIR/docker_agent.sh"
source "$LIB_DIR/ablation.sh"
source "$LIB_DIR/network_nodes.sh"
source "$LIB_DIR/orchestrator.sh"

mkdir -p "$CONFIG_DIR"

# ── Argument parsing ───────────────────────────────────────────────────────────
MODE="quick"
PROJECT_DIR=""
TASK=""
NUM_DEVS=1
MONITOR_INTERVAL=2
NODES_SUBCMD="live"
NODES_ARG=""
RUN_BENCHMARK="ask"
BENCHMARK_CONTEXT_SWEEP="ask"
BENCHMARK_FRAMEWORK="ollama"
MODE_EXPLICIT=false
MODEL_EXPLICIT=false

collect_requested_models() {
    local models=()
    local seen="|"
    local candidate

    for candidate in "${PRIMARY_CODER_MODEL:-}" "${ORCHESTRATOR_MODEL:-}"; do
        [[ -z "$candidate" ]] && continue
        if [[ "$seen" != *"|$candidate|"* ]]; then
            models+=("$candidate")
            seen="${seen}${candidate}|"
        fi
    done

    if [[ -n "${ADDITIONAL_CODER_MODELS:-}" ]]; then
        local extras=()
        IFS=',' read -r -a extras <<< "$ADDITIONAL_CODER_MODELS"
        for candidate in "${extras[@]}"; do
            [[ -z "$candidate" ]] && continue
            if [[ "$seen" != *"|$candidate|"* ]]; then
                models+=("$candidate")
                seen="${seen}${candidate}|"
            fi
        done
    fi

    printf '%s\n' "${models[@]}"
}

print_help() {
    cat <<HELP
${BOLD}PushbuttonLocalCoders${RESET} — Local AI coding assistant bootstrap

Usage: install.sh [MODE] [OPTIONS]

Modes:
  --quick              (default) Install Ollama + Claude Code, bridge it to the local model, and launch it
  --explore            Run hardware ablation to find optimal model/quant
  --agent              Wrap project in Docker agent sandbox
  --team               Launch multi-agent team via Docker Compose
  --monitor            Live GPU/CPU/node monitor
  --build-llamacpp     Build llama.cpp with GPU/CPU optimisations
  --benchmark          Run an Ollama speed benchmark and save the runtime profile
  --nodes              Network node monitor (add/list/scan/live)
  --orchestrator       Start local orchestrator + developer agents
  --submit-benchmarks  Prepare a benchmark report file for PR submission
  --help               Show this help

Options:
  --project  <dir>     Project directory for agent/team mode
  --task     <text>    Task description for agent/team mode
  --devs     <n>       Number of developer agents (default: 1)
  --interval <s>       Monitor refresh interval in seconds (default: 2)
  --model    <tag>     Override model tag (Ollama format)
  --framework <name>   Benchmark framework: ollama or ollama-cpu
  --run-benchmark      Force the post-setup benchmark in quick mode
  --skip-benchmark     Skip the post-setup benchmark prompt
  --slots N            Quick Claude Ollama parallel slots (default: 2)
  --context N          Quick Claude Ollama context per slot (default: 65536)
  --permission-mode M  Pass permission mode to Claude Code
  --continue           Resume the latest local Claude conversation
  --resume ID          Resume a specific local Claude conversation
  --context-sweep      Run the longer context sweep after the quick benchmark

Environment:
  ANTHROPIC_API_KEY    Anthropic API key for Claude cloud features
  OLLAMA_HOST          Ollama API host (default: http://localhost:11434)
  DEVELOPER_MODEL      Override primary developer model
  ORCHESTRATOR_MODEL   Override orchestrator model
  PUSHBUTTON_CLAUDE_GATEWAY_PORT  LiteLLM bridge port (default: 4000)
  PUSHBUTTON_ACCEPT_MODEL_PLAN=1   Accept the shown plan non-interactively

HELP
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --quick)           MODE="quick"          ; MODE_EXPLICIT=true ; shift ;;
        --explore)         MODE="explore"        ; MODE_EXPLICIT=true ; shift ;;
        --agent)           MODE="agent"          ; MODE_EXPLICIT=true ; shift ;;
        --team)            MODE="team"           ; MODE_EXPLICIT=true ; shift ;;
        --monitor)         MODE="monitor"        ; MODE_EXPLICIT=true ; shift ;;
        --build-llamacpp)  MODE="llamacpp"       ; MODE_EXPLICIT=true ; shift ;;
        --benchmark)       MODE="benchmark"       ; MODE_EXPLICIT=true ; shift ;;
        --nodes)           MODE="nodes"          ; shift
                           MODE_EXPLICIT=true
                           # Capture optional subcommand (add/rm/list/live)
                           if [[ $# -gt 0 ]] && [[ "$1" != --* ]]; then
                               NODES_SUBCMD="$1"; shift
                               # Some subcommands take an extra argument (IP)
                               if [[ "$NODES_SUBCMD" =~ ^(add|rm)$ ]] && [[ $# -gt 0 ]] && [[ "$1" != --* ]]; then
                                   NODES_ARG="$1"; shift
                               fi
                           fi
                           ;;
        --orchestrator)    MODE="orchestrator"   ; MODE_EXPLICIT=true ; shift ;;
        --submit-benchmarks) MODE="submit-benchmarks" ; MODE_EXPLICIT=true ; shift ;;
        --help|-h)         print_help ; exit 0   ;;
        --project)         PROJECT_DIR="$2"      ; shift 2 ;;
        --task)            TASK="$2"             ; shift 2 ;;
        --devs)            NUM_DEVS="$2"         ; shift 2 ;;
        --interval)        MONITOR_INTERVAL="$2" ; shift 2 ;;
        --model)           [[ $# -ge 2 && "$2" != --* && "$2" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_./:-]*$ ]] || { tui_error "--model requires a valid Ollama model tag"; exit 2; }
                           SELECTED_MODEL="$2"; MODEL_EXPLICIT=true; shift 2 ;;
        --slots)           [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || { tui_error "Invalid --slots"; exit 2; }
                           export PUSHBUTTON_QUICK_SLOTS="$2"; shift 2 ;;
        --context)         [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || { tui_error "Invalid --context"; exit 2; }
                           export PUSHBUTTON_QUICK_CONTEXT="$2"; shift 2 ;;
        --permission-mode) [[ ${2:-} =~ ^[a-zA-Z]+$ ]] || { tui_error "Invalid permission mode"; exit 2; }
                           export PUSHBUTTON_QUICK_PERMISSION_MODE="$2"; shift 2 ;;
        --continue)        export PUSHBUTTON_QUICK_CONTINUE=1; shift ;;
        --resume)          [[ -n "${2:-}" && "$2" != --* ]] || { tui_error "--resume requires a session ID"; exit 2; }
                           export PUSHBUTTON_QUICK_RESUME="$2"; shift 2 ;;
        --framework)       BENCHMARK_FRAMEWORK="$2" ; shift 2 ;;
        --run-benchmark)   RUN_BENCHMARK="yes"      ; shift ;;
        --skip-benchmark)  RUN_BENCHMARK="no"       ; shift ;;
        --context-sweep)   BENCHMARK_CONTEXT_SWEEP="yes" ; shift ;;
        *)                 tui_warn "Unknown option: $1" ; shift ;;
    esac
done

# ── Mode implementations ───────────────────────────────────────────────────────

mode_quick() {
    tui_header "PushbuttonLocalCoders — Quick Setup"

    # 1. Detect hardware and confirm a model plan
    if [[ "$MODEL_EXPLICIT" == true ]]; then
        configure_explicit_quick_model "$SELECTED_MODEL" || return 1
    else
        print_model_recommendation
        configure_model_plan || {
            tui_warn "Cancelled before installing models."
            return 1
        }
    fi

    tui_info "Primary coder: $PRIMARY_CODER_MODEL"

    # 2. Install Ollama and pull selected models
    local requested_models=()
    while IFS= read -r model_tag; do
        [[ -n "$model_tag" ]] && requested_models+=("$model_tag")
    done < <(collect_requested_models)
    # A server's parallelism is a launch-time setting, not a client variable.
    # Quick Claude owns its local daemon rather than silently reusing a one-slot app.
    export PUSHBUTTON_QUICK_PRIVATE_OLLAMA=1
    export OLLAMA_NUM_PARALLEL="${PUSHBUTTON_QUICK_SLOTS:-2}"
    export OLLAMA_CONTEXT_LENGTH="${PUSHBUTTON_QUICK_CONTEXT:-65536}"
    export OLLAMA_MAX_LOADED_MODELS=1
    export OLLAMA_FLASH_ATTENTION=1
    export OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-q8_0}"
    if [[ "$OLLAMA_NUM_PARALLEL" == 1 && "${PUSHBUTTON_QUICK_PERMISSION_MODE:-}" == auto ]]; then
        tui_error "Auto mode needs classifier capacity: use --slots 2 or more."
        return 1
    fi
    setup_ollama "${requested_models[@]}" || return 1
    if [[ "${OLLAMA_PRIVATE_GPU_DAEMON:-0}" == 1 && "$OLLAMA_NUM_PARALLEL" -ge 2 ]]; then
        python3 "$LIB_DIR/ollama_parallel_probe.py" "$(ollama_api_base)" "$SELECTED_MODEL" --anthropic --context "$OLLAMA_CONTEXT_LENGTH" || return 1
    elif is_remote_ollama; then
        tui_warn "Remote Ollama capacity is controlled by its operator; checking parallel inference."
        if [[ "$OLLAMA_NUM_PARALLEL" -ge 2 ]]; then
            python3 "$LIB_DIR/ollama_parallel_probe.py" "$(ollama_api_base)" "$SELECTED_MODEL" --anthropic --context "$OLLAMA_CONTEXT_LENGTH" || return 1
        fi
    fi

    # 3. Record estimated vs actual PP/TG
    if [[ "$MODEL_EXPLICIT" != true && "$RUN_BENCHMARK" != no ]]; then
        benchmark_selected_models "${requested_models[@]}"
    fi

    # 4. Install Claude CLI
    setup_claude || return 1

    # 5. Offer a quick speed benchmark and persist the runtime profile
    if [[ "$MODEL_EXPLICIT" != true || "$RUN_BENCHMARK" == yes ]]; then
        maybe_run_post_setup_benchmark "$SELECTED_MODEL" "$BENCHMARK_FRAMEWORK" "$RUN_BENCHMARK" "$BENCHMARK_CONTEXT_SWEEP"
    fi

    tui_header "Setup Complete"
    echo ""
    echo "  Claude Code :  ANTHROPIC_AUTH_TOKEN=ollama ANTHROPIC_API_KEY= ANTHROPIC_BASE_URL=$(claude_ollama_base_url) claude --model $SELECTED_MODEL"
    if command -v ollama &>/dev/null; then
        echo "  Run a query :  ollama run $SELECTED_MODEL \"Write a hello world in Python\""
    else
        echo "  Ollama API  :  ${OLLAMA_HOST:-http://localhost:11434} (configured model endpoint)"
    fi
    echo "  Monitor     :  bash $ENTRY_SCRIPT --monitor"
    echo "  Agent mode  :  bash $ENTRY_SCRIPT --agent --project /your/project --task 'Improve this code'"
    echo "  Explore     :  bash $ENTRY_SCRIPT --explore"
    echo "  Runtime env :  source $RUNTIME_ENV_FILE"
    echo ""

    launch_interactive_claude_session "$SELECTED_MODEL" "$PWD"
}

mode_explore() {
    tui_header "PushbuttonLocalCoders — Explore Mode"
    tui_info "Running modern PP/TG benchmarks and recording estimate accuracy…"

    setup_ollama  # ensure Ollama is running
    run_hardware_ablation
}

mode_agent() {
    tui_header "PushbuttonLocalCoders — Agent Mode"
    [[ -z "$PROJECT_DIR" ]] && PROJECT_DIR="$(pwd)"
    [[ -z "$TASK"        ]] && TASK="Improve code quality and fix any issues"

    configure_model_plan || {
        tui_warn "Cancelled before installing models."
        return 0
    }

    local requested_models=()
    while IFS= read -r model_tag; do
        [[ -n "$model_tag" ]] && requested_models+=("$model_tag")
    done < <(collect_requested_models)
    setup_ollama "${requested_models[@]}"
    benchmark_selected_models "$PRIMARY_CODER_MODEL"

    run_agent_sandbox "$PROJECT_DIR" "$TASK" "$PRIMARY_CODER_MODEL"
}

mode_team() {
    tui_header "PushbuttonLocalCoders — Agent Team Mode"
    [[ -z "$PROJECT_DIR" ]] && PROJECT_DIR="$(pwd)"
    [[ -z "$TASK"        ]] && TASK="Develop and iterate on this codebase"

    configure_model_plan || {
        tui_warn "Cancelled before installing models."
        return 0
    }

    local requested_models=()
    while IFS= read -r model_tag; do
        [[ -n "$model_tag" ]] && requested_models+=("$model_tag")
    done < <(collect_requested_models)
    setup_ollama "${requested_models[@]}"
    benchmark_selected_models "${requested_models[@]}"

    start_agent_team "$PROJECT_DIR" "$TASK"
}

mode_monitor() {
    monitor_live "$MONITOR_INTERVAL"
}

mode_llamacpp() {
    tui_header "PushbuttonLocalCoders — Build llama.cpp"
    build_llamacpp
}

mode_nodes() {
    case "$NODES_SUBCMD" in
        add)  add_node "${NODES_ARG:?IP required}"    ;;
        rm)   remove_node "${NODES_ARG:?IP required}" ;;
        list) read_nodes                               ;;
        scan) scan_nodes_models                        ;;
        *)    monitor_nodes_live "$MONITOR_INTERVAL"   ;;
    esac
}

mode_orchestrator() {
    tui_header "PushbuttonLocalCoders — Local Orchestrator"
    [[ -z "$TASK" ]] && TASK="Improve this codebase"
    configure_model_plan || {
        tui_warn "Cancelled before installing models."
        return 0
    }
    local requested_models=()
    while IFS= read -r model_tag; do
        [[ -n "$model_tag" ]] && requested_models+=("$model_tag")
    done < <(collect_requested_models)
    setup_ollama "${requested_models[@]}"
    benchmark_selected_models "${requested_models[@]}"
    run_orchestrator "$TASK" "$NUM_DEVS"
}

mode_benchmark() {
    tui_header "PushbuttonLocalCoders — Benchmark"
    if [[ -z "${SELECTED_MODEL:-}" ]]; then
        auto_select_model
    fi
    setup_ollama "$SELECTED_MODEL"
    maybe_run_post_setup_benchmark "$SELECTED_MODEL" "$BENCHMARK_FRAMEWORK" "yes" "$BENCHMARK_CONTEXT_SWEEP"
}

mode_submit_benchmarks() {
    tui_header "PushbuttonLocalCoders — Submit Benchmarks"
    prepare_system_benchmark_submission
}

# ── Dispatch ───────────────────────────────────────────────────────────────────
case "$MODE" in
    quick)        mode_quick       ;;
    explore)      mode_explore     ;;
    agent)        mode_agent       ;;
    team)         mode_team        ;;
    monitor)      mode_monitor     ;;
    llamacpp)     mode_llamacpp    ;;
    benchmark)    mode_benchmark   ;;
    nodes)        mode_nodes        ;;
    orchestrator) mode_orchestrator ;;
    submit-benchmarks) mode_submit_benchmarks ;;
    *)
        tui_error "Unknown mode: $MODE"
        print_help
        exit 1
        ;;
esac
