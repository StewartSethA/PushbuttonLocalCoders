#!/usr/bin/env bash
# Curl-safe bootstrap for the hermes-local frontend.
set -euo pipefail

REPO_URL="${PUSHBUTTON_REPO_URL:-https://github.com/StewartSethA/PushbuttonLocalCoders.git}"
REF="${PUSHBUTTON_REF:-main}"
INSTALL_ROOT="${PUSHBUTTON_DIR:-$HOME/.local/share/pushbutton}"
DEST="$INSTALL_ROOT/PushbuttonLocalCoders"
SYSTEM_INSTALL=0
SELECT=0

say() { printf '\033[1;35m[pushbutton]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[pushbutton]\033[0m %s\n' "$*" >&2; }
die() { printf '\033[1;31m[pushbutton]\033[0m %s\n' "$*" >&2; exit 1; }

while (($#)); do
    case "$1" in
        --system) SYSTEM_INSTALL=1; shift;;
        --select) SELECT=1; shift;;
        -h|--help) echo "Usage: install-hermes-local.sh [--system] [--select] [MODEL ...] [options]"; exit 0;;
        *) break;;
    esac
done
# Catch accidental pasting of a second installer after --resume, before
# printing any stdout that an unintended downstream bash could interpret.
for arg in "$@"; do
    case "$arg" in
        *raw.githubusercontent.com/StewartSethA/PushbuttonLocalCoders/*/install-hermes-local.sh)
            die "Two installer commands were concatenated. Clear your shell input and run one command only.";;
    esac
done
if ((SELECT)) && [[ ! -t 0 || ! -t 1 ]]; then
    die "run --select in an interactive terminal, or supply a MODEL without --select. Piped installs without arguments only install and print help."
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

install_commands() {
    mkdir -p "$HOME/.local/bin"
    ln -sfn "$DEST/hermes-local" "$HOME/.local/bin/hermes-local"
    ln -sfn "$DEST/hermes-python" "$HOME/.local/bin/hermes-python"
    ln -sfn "$DEST/pushbutton-select" "$HOME/.local/bin/pushbutton-select"
    if (( SYSTEM_INSTALL )); then
        sudo ln -sfn "$DEST/hermes-local" /usr/local/bin/hermes-local
        sudo ln -sfn "$DEST/pushbutton-select" /usr/local/bin/pushbutton-select
        say "Installed system command: /usr/local/bin/hermes-local"
    else
        say "Installed user command: $HOME/.local/bin/hermes-local"
    fi
}

pb_bootstrap "$INSTALL_ROOT" detached || exit 1

chmod +x "$DEST/hermes-local" "$DEST/pushbutton-select"
for asset in lib/pushbutton_metrics.py lib/cpu_platform.py lib/coder_local_plan.py lib/claude_local_plan.py lib/pushbutton_capacity.py lib/pushbutton_request_budget.py lib/pushbutton_capacity_proxy.py configs/backend-registry.json; do
    [[ -f "$DEST/$asset" ]] || die "missing launcher asset: $asset"
done
install_commands

if ((SELECT)); then exec "$DEST/hermes-local" --select "$@"; fi
if [[ $# -eq 0 ]]; then
    if [[ -t 0 && -t 1 ]]; then exec "$DEST/hermes-local"; fi
    exec "$DEST/hermes-local" --help
fi

exec "$DEST/hermes-local" "$@"
