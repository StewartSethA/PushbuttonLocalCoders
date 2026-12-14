#!/usr/bin/env bash
set -euo pipefail
REPO_URL="${PUSHBUTTON_REPO_URL:-https://github.com/StewartSethA/PushbuttonLocalCoders.git}"
REF="${PUSHBUTTON_REF:-main}"
ROOT="${PUSHBUTTON_DIR:-$HOME/.local/share/pushbutton}"
DEST="$ROOT/PushbuttonLocalCoders"
SYSTEM=0
SELECT=0
INSTALL_ONLY="${PUSHBUTTON_INSTALL_ONLY:-0}"
while (($#)); do
  case "$1" in
    --system) SYSTEM=1; shift;;
    --select) SELECT=1; shift;;
    --install-only) INSTALL_ONLY=1; shift;;
    -h|--help) echo "Usage: install-coder-local.sh [--system] [--install-only] [--select] [MODEL ...] [options]"; exit 0;;
    *) break;;
  esac
done
if ((SELECT)) && [[ ! -t 0 || ! -t 1 ]]; then
  echo "Run --select in an interactive terminal, or supply a MODEL without --select. Piped installs without arguments only install and print help." >&2
  exit 1
fi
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
if ! command -v python3 >/dev/null 2>&1 && [[ "${PUSHBUTTON_ALLOW_SYSTEM_INSTALL:-0}" == 1 ]]; then
  if command -v brew >/dev/null 2>&1; then brew install python
  elif command -v apt-get >/dev/null 2>&1; then sudo apt-get install -y python3
  elif command -v dnf >/dev/null 2>&1; then sudo dnf install -y python3
  fi
fi
command -v python3 >/dev/null || { echo "python3 is required for folder configuration" >&2; exit 1; }
ROOT="$(python3 -c 'import os,sys; print(os.path.realpath(os.path.expanduser(sys.argv[1])))' "$ROOT")"
pb_bootstrap "$ROOT" managed || exit 1
for asset in lib/pushbutton_capacity.py lib/pushbutton_request_budget.py lib/pushbutton_capacity_proxy.py; do
  [[ -f "$DEST/$asset" ]] || { echo "missing capacity runtime asset: $asset" >&2; exit 1; }
done
source "$DEST/lib/pushbutton_folders.sh"
PUSHBUTTON_CODE_DIR="$DEST"
configure_folders
printf '[pushbutton] Configuration saved at %s/folders.json\n' "$CONFIG_DIR"
chmod +x \
  "$DEST/pushbutton" "$DEST/pushbutton-instance" "$DEST/pushbutton-broker" "$DEST/pushbutton-proxy" \
  "$DEST/claude-local" "$DEST/claude-local-safe" "$DEST/coder-local" "$DEST/qwen-local" \
  "$DEST/opencode-local" "$DEST/deepseek-local" "$DEST/mini-swe-local" \
  "$DEST/pushbutton-backend" "$DEST/pushbutton-bench" "$DEST/pushbutton-select" "$DEST/pushbutton-observe"

install_wrapper(){
  local target="$1" body="$2" tmp="$ROOT/.coder-shim.$$"
  local config_default
  config_default="$(printf '%q' "$CONFIG_DIR")"
  if [[ "$CONFIG_DIR" == "$(python3 -c 'import os; print(os.path.realpath(os.path.expanduser("~/.config/pushbutton-local")))')" ]]; then
    config_default='"$HOME/.config/pushbutton-local"'
  fi
  printf '#!/usr/bin/env bash\nDEFAULT_CONFIG_DIR=%s\nexport PUSHBUTTON_CONFIG_DIR="${PUSHBUTTON_CONFIG_DIR:-$DEFAULT_CONFIG_DIR}"\nexec %s "$@"\n' \
    "$config_default" "$body" >"$tmp"
  chmod +x "$tmp"
  if [[ "$target" == /usr/local/bin/* ]]; then sudo install -m755 "$tmp" "$target"; else mkdir -p "$(dirname "$target")"; mv "$tmp" "$target"; fi
  rm -f "$tmp" 2>/dev/null || true
}

qwen_defaults="$(printf '%q' "$DEST/configs/qwen-local-defaults.json")"
claude_body="$(printf '%q' "$DEST/claude-local-safe")"
qwen_body="env QWEN_CODE_SYSTEM_DEFAULTS_PATH=$qwen_defaults $(printf '%q' "$DEST/qwen-local")"
opencode_body="$(printf '%q' "$DEST/opencode-local")"
deepseek_body="$(printf '%q' "$DEST/deepseek-local")"
mini_body="$(printf '%q' "$DEST/mini-swe-local")"
pushbutton_body="$(printf '%q' "$DEST/pushbutton")"
instance_body="$(printf '%q' "$DEST/pushbutton-instance")"
broker_body="$(printf '%q' "$DEST/pushbutton-broker")"
proxy_body="$(printf '%q' "$DEST/pushbutton-proxy")"
backend_body="$(printf '%q' "$DEST/pushbutton-backend")"
bench_body="$(printf '%q' "$DEST/pushbutton-bench")"
select_body="$(printf '%q' "$DEST/pushbutton-select")"
observe_body="$(printf '%q' "$DEST/pushbutton-observe")"

for spec in \
 "$HOME/.local/bin/pushbutton|$pushbutton_body" \
 "$HOME/.local/bin/claude-local|$claude_body" \
 "$HOME/.local/bin/pushbutton-instance|$instance_body" \
 "$HOME/.local/bin/pushbutton-broker|$broker_body" \
 "$HOME/.local/bin/pushbutton-proxy|$proxy_body" \
 "$HOME/.local/bin/qwen-local|$qwen_body" \
 "$HOME/.local/bin/opencode-local|$opencode_body" \
 "$HOME/.local/bin/deepseek-local|$deepseek_body" \
 "$HOME/.local/bin/mini-swe-local|$mini_body" \
 "$HOME/.local/bin/pushbutton-backend|$backend_body" \
 "$HOME/.local/bin/pushbutton-bench|$bench_body" \
 "$HOME/.local/bin/pushbutton-select|$select_body" \
 "$HOME/.local/bin/pushbutton-observe|$observe_body"; do
  install_wrapper "${spec%%|*}" "${spec#*|}"
done

if ((SYSTEM)); then
  install_wrapper /usr/local/bin/pushbutton "$pushbutton_body"
  install_wrapper /usr/local/bin/claude-local "$claude_body"
  install_wrapper /usr/local/bin/pushbutton-instance "$instance_body"
  install_wrapper /usr/local/bin/pushbutton-broker "$broker_body"
  install_wrapper /usr/local/bin/pushbutton-proxy "$proxy_body"
  install_wrapper /usr/local/bin/qwen-local "$qwen_body"
  install_wrapper /usr/local/bin/opencode-local "$opencode_body"
  install_wrapper /usr/local/bin/deepseek-local "$deepseek_body"
  install_wrapper /usr/local/bin/mini-swe-local "$mini_body"
  install_wrapper /usr/local/bin/pushbutton-backend "$backend_body"
  install_wrapper /usr/local/bin/pushbutton-bench "$bench_body"
  install_wrapper /usr/local/bin/pushbutton-select "$select_body"
  install_wrapper /usr/local/bin/pushbutton-observe "$observe_body"
fi

printf '[pushbutton] Installed unified runtime: pushbutton\n'
printf '[pushbutton] Installed Claude Code local frontend: claude-local (llama.cpp/HF GGUF; Ollama-isolated; JSON tool calls)\n'
printf '[pushbutton] Expert frontends/tools remain available: qwen-local, opencode-local, deepseek-local, mini-swe-local, pushbutton-select, pushbutton-bench, pushbutton-observe\n'

export QWEN_CODE_SYSTEM_DEFAULTS_PATH="$DEST/configs/qwen-local-defaults.json"
if ((INSTALL_ONLY)); then exit 0; fi
if ((SELECT)); then exec "$DEST/qwen-local" --select "$@"; fi
if (($#)); then exec "$DEST/pushbutton" "$@"; fi
if [[ -t 0 && -t 1 ]]; then exec "$DEST/qwen-local"; fi
exec "$DEST/qwen-local" --help
