#!/usr/bin/env bash
# One command, sequential stages, no interactive Hermes sessions.
set -u
full=0
case "${1:-}" in
  "") ;;
  --full) full=1; shift ;;
  *) echo "Usage: test-fleet.sh [--full]"; exit 2;;
esac
[[ $# == 0 ]] || exit 2
[[ "$(uname -s)" == Linux ]] || { echo "Linux NVIDIA host required"; exit 1; }
command -v nvidia-smi >/dev/null || exit 1
root="$HOME/.local/state/pushbutton/acceptance"
mkdir -p "$root" || exit 1
report="$(mktemp -d "$root/run-$(date +%Y%m%d-%H%M%S)-XXXXXX")" || exit 1
installer="$report/install-hermes-local.sh"
curl -fsSL https://raw.githubusercontent.com/StewartSethA/PushbuttonLocalCoders/main/install-hermes-local.sh -o "$installer" || exit 1
failed=0
run_stage() {
    local name="$1" rc
    shift
    echo "=== $name ==="
    bash "$installer" --ollama-fleet "$@" --self-test --protect-processes >"$report/$name.log" 2>&1
    rc=$?
    if [[ "$name" == full-fleet ]]; then
        grep -E '^(PASS|FAIL|SKIP|SUMMARY)' "$report/$name.log" || true
    else
        grep -E '^(FAIL|SUMMARY)' "$report/$name.log" || true
    fi
    if ((rc==0)); then
        echo "PASS  Stage $name"
    else
        echo "FAIL  Stage $name (exit $rc)"
        tail -4 "$report/$name.log" | cut -c1-180
        failed=1
    fi
}
trap 'echo "Interrupted; partial report: $report"; exit 130' INT TERM HUP
echo "Run on an idle fleet. No unrelated jobs are stopped. Report: $report"
run_stage full-fleet qwen4 --gpus 16 --context auto --mtp 3 --approval-slots 2 --approval-context 65536
if ((full)); then
    run_stage single-GPU qwen4 --gpus 1 --context 65536 --mtp 0
    run_stage prefill-batch1024 qwen4 --gpus 2 --context 65536 --mtp 3 --batch 1024 --approval-slots 2 --approval-context 65536
    run_stage million-context qwen4 --gpus 2 --context 1048576 --mtp 0 --approval-slots 2 --approval-context 65536 --min-free-vram-mib 31000
    # The full suite explicitly permits the separate vision model download.
    models="${OLLAMA_MODELS:-$HOME/.ollama/models}"
    mkdir -p "$models" || exit 1
    available="$(df -Pk "$models" | awk 'NR==2 {print $4}')"
    manifest="$models/manifests/registry.ollama.ai/fabricaai/qwen4-quasar/q3_k_xl"
    if [[ -f "$manifest" ]] || [[ "$available" =~ ^[0-9]+$ && "$available" -ge 41943040 ]]; then
        run_stage vision qwen4-vision --gpus 2 --context 65536 --approval-model qwen4 --mtp 0 --approval-slots 2 --approval-context 65536
    else
        echo "SKIP  Vision: no cached manifest and less than 40 GiB disk free."
    fi
else
    echo "SKIP  Extra stages (single GPU, batch tuning, 1M, vision): use --full to include."
fi
echo "Full logs: $report"
exit "$failed"
