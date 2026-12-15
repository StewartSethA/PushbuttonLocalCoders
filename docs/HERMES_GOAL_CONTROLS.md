# Experimental Hermes goal controls

Targets Hermes upstream commit `f53fea45ee6e5a74cd44d80b1ee448a0a74877dd`, the same revision as the operator-queue draft PR #52. The patches touch different files. Neither is a live deployment.

## Changes

- `/goal --turns 100000 <objective>` and `/goal --turns=100000 <objective>` parse a leading explicit budget (1 to 1,000,000), rather than silently incorporating it in the goal text. Use `/goal -- <literal objective>` for a literal flag or control word.
- `/goal budget 1000000` changes only the persisted budget of an existing active or paused objective using an exact compare-and-swap. It does not reset consumed turns, resume a paused objective, rewrite the legacy objective text, or enqueue a continuation. Retry if concurrent state changed. This is deliberately distinct from `/goal resume` and preserves explicit operator pauses.
- Slow judge saves are fenced by budget and status as well as goal identity/round, to prevent a stale verdict from undoing the new budget or operator pause.
- A blocked subtask is not necessarily a blocked objective. A judge BLOCKED or NEEDS_USER verdict while session-local async delegation batches remain active parks for up to 600 seconds (or until a batch returns); it does not hard-pause. Gates and exhausted budgets still apply. Without live delegations the existing pause behavior remains.

## Isolated validation

    git clone https://github.com/NousResearch/hermes-agent.git /tmp/hermes-goal-test
    git -C /tmp/hermes-goal-test checkout --detach f53fea45ee6e5a74cd44d80b1ee448a0a74877dd
    git -C /tmp/hermes-goal-test apply --check "$PWD/patches/hermes-goal-controls.patch"
    git -C /tmp/hermes-goal-test apply "$PWD/patches/hermes-goal-controls.patch"

Use the pinned upstream test environment and run `tests/hermes_cli/test_pushbutton_goal_controls.py` and the existing goal suite. The workflow performs this in an isolated checkout. Before deployment also test the exact installed revision, gateway/TUI control dispatch, compression/session migration, slow-judge versus operator races, and the combination with PR #52. Preserve existing local modifications and queued inputs. Do not restart a live fleet or overwrite its database to apply this patch.

## Remaining scope

- PR #52 addresses dispatch priority and limited wake batching; neither patch guarantees mid-turn operator latency.
- The delegation guard does not count independent Kanban board workers. Such workers must be associated with the correct objective/session through durable ownership, not inferred from a global board count.
- Persistent evaluator transport failures retain the upstream five-strike contract. Automatic recovery requires a durable evaluator-health state with bounded retry, independent of objective success or manual pauses.
- Foreground turn bounds, interrupt-safe checkpointing, dedicated control-plane capacity, end-to-end router cancellation, and coordinated deployment need integration tests beyond this patch.
- No production source, goal data, or processes have been changed by adding these files to this branch.
