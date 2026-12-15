# Experimental Hermes operator queue patch

This opt-in patch supports two exact Hermes upstream commits:

| Hermes revision | Patch |
| --- | --- |
| `f53fea45ee6e5a74cd44d80b1ee448a0a74877dd` | `patches/hermes-operator-queue.patch` |
| `0d1146454c1f98757ec420f14ab480c29dc8367e` (candlelight installation) | `patches/hermes-operator-queue-0d114645.patch` |

The installed revision uses the older synchronous persistence API via `asyncio.to_thread` for admission preflight. Its dedicated patch uses the same API rather than the newer awaitable repository methods. The other production patch hunks are identical. Both revisions run the isolated and upstream-ledger CI jobs. Select the exact revision; never use a fuzzy apply or replace a locally modified production source file.

The policy changes the gateway's shared admission scheduler and SQLite claim together, reserves eight slots for non-automation inputs, folds adjacent anonymous local Kanban results using the existing transaction, and suppresses exactly equivalent already-queued anonymous local goal continuations. Every fifth execution generation serves the FIFO head. Diagnostic/nonroutine rows are barriers, not dropped or overtaken. Operator priority is based on authority-assigned uid/sid/messaging principals, not on prompt text. The existing execution fences, explicit stop hold and unknown-execution guards remain in force.

The patch is not installed automatically. Do not patch a production checkout or restart a running gateway until the isolated tests pass and the installed revision is checked. It makes no schema changes. It does not rewrite or cancel existing queued human input.

## Isolated testing

    git clone https://github.com/NousResearch/hermes-agent.git /tmp/hermes-queue-test
    git -C /tmp/hermes-queue-test checkout --detach f53fea45ee6e5a74cd44d80b1ee448a0a74877dd
    git -C /tmp/hermes-queue-test apply --check "$PWD/patches/hermes-operator-queue.patch"
    git -C /tmp/hermes-queue-test apply "$PWD/patches/hermes-operator-queue.patch"
    python3 tests/hermes_queue_policy_check.py /tmp/hermes-queue-test

Then run the patched upstream tests/gateway/test_pushbutton_queue_policy.py in the upstream pytest environment alongside the existing admission cap, queue hold and continuation tests. The included CI performs source application, dependency-free stress tests and a separate upstream ledger regression job using the locked Hermes test environment. A source-compatible application to a different installed commit is not evidence of full compatibility.

For candlelight, substitute the installed revision and the matching suffixed patch path in the commands above. The local `hermes_cli/goals/manager.py` budget repair is outside both patches and must remain intact.

## Deployment and rollback

Use a new worktree/checkout with the exact installed Hermes revision; apply --check, run all relevant tests, and verify an isolated gateway with a disposable HERMES_HOME before planning a maintenance window. Preserve local changes (including any standing-goal budget patches). The gateway is the execution owner and must reload the patched code for it to take effect; a frontend-only restart is not sufficient. Gateway recovery can interrupt worker sessions even if the GPU backends stay loaded, so this patch deliberately does not request a live reload. Roll back by restoring the previous gateway source/checkout; never delete or replace the live admission ledger. Check queued admissions and goal state after deployment and after rollback.

## Scope and remaining work

This is an incremental repair of the demonstrated operator starvation and routine wake flood. It does not make a separate priority channel for critical events, does not implement mid-turn steering or out-of-band goal pause changes, and does not change dispatcher task identity. It batches only adjacent local result notices (up to 16 or 65,536 characters), preserving event IDs and exact payload text. It does not discard stale but distinct events, does not fold across a human instruction, and does not coalesce nonlocal adapter paths or explicit request IDs. Equivalent continuation suppression covers only an exact text match in the same route/target while queued, not a universal per-goal generation fence. Prior queued rows are not retroactively folded. Capacity reserve applies to the trusted automation principal; other nonhuman principals can still fill capacity. Fairness is at the execution generation level, not a real-time latency guarantee. The patch keeps chronological receipt listings unchanged; actual dispatch order can differ. UI priority labels, queue age telemetry, atomically deduplicated task creation, and broader stress tests remain follow-up work.

## Managed rootless lifecycle

Run `python3 lib/hermes_queue_patch.py check --source "$HOME/.hermes/hermes-agent"` from PushbuttonLocalCoders. This selects the exact revision, reconstructs pristine and patched bytes in a temporary directory, compiles the staged files, and refuses mixed or locally modified patch targets. Unrelated changes, such as `hermes_cli/goals/manager.py`, are untouched. The check is safe with a running gateway.

At a coordinated offline maintenance window, after all processes using the shared Hermes source and their automatic respawn are stopped, use `python3 lib/hermes_queue_patch.py apply --offline-maintenance`. Roll back using `python3 lib/hermes_queue_patch.py rollback --offline-maintenance`. Both operations refuse possible live same-user Hermes owners on Linux; the process check cannot prevent concurrent launch, so the operator must disable automatic respawn first. No process is signaled, no service is restarted, and no database is changed. Check again after every Hermes upgrade; unsupported revisions fail closed. This tool deliberately does not automatically modify a shared upstream checkout on fleet attachment or start.
