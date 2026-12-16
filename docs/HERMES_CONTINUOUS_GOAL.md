# Continuous orchestration goal mode (opt-in)

The ordinary Hermes goal judge may park on a background PID, process session, or timer. In continuous research orchestration, a permanent sampler or a single blocked experimental lane must not suspend independent work. This patch normalizes automatic WAIT to CONTINUE before the verdict is recorded and before a barrier is created, only for goals that have this exact persisted subgoal:

    /goal add Continuous orchestration: do not automatically park this goal.

Once the patched gateway is running, add that criterion to the standing goal, then clear any pre-existing barrier once:

    /goal unwait

Check /goal subgoals and /goal status. The criterion survives reload and context compaction because it lives in goal state; removing it restores normal automatic WAIT behavior. Existing barriers are intentionally not erased automatically, since the old state cannot distinguish a user-requested barrier from a judge-created barrier. Explicit /goal wait, /goal pause, clear, budget exhaustion, judge failure handling, DONE, BLOCKED, NEEDS_USER, and scientific verification gates retain upstream semantics. This prevents auto-WAIT, not every possible pause. The judge still runs, and the ordinary queue still governs continuations; a persistent goal can create unnecessary turns if there is genuinely no actionable work. The queue repair is separate and recommended.

## Supported versions

The patch's context is shared by Hermes revisions 0d1146454c1f98757ec420f14ab480c29dc8367e and f53fea45ee6e5a74cd44d80b1ee448a0a74877dd. The CI matrix tests both. Do not force-apply to other revisions or overwrite local edits.

In a disposable checkout of one exact revision:

    git apply --check /absolute/path/patches/hermes-continuous-goal.patch
    git apply /absolute/path/patches/hermes-continuous-goal.patch
    uv run --no-sync python -m pytest -q tests/hermes_cli/test_pushbutton_continuous_goal.py

The full dependency environment is installed by CI using the pinned upstream lock. Do not edit production files while any gateway/agent can import them; stage and verify separately, then schedule maintenance or use an independently verified source-switch mechanism. Reloading the gateway may affect in-flight agent executions. This patch neither restarts a service nor edits the live admission ledger. Roll back with git apply --reverse only after checking exact patch targets and quiescing users of the source.

## Limits

The patch prevents the demonstrated automatic WAIT control-plane behavior. It does not prove agents choose productive experiments, force a blocked scientific gate open, guarantee operator input latency, remove existing queue entries, or fix the scheduler's notification flood. Those require separate policies and tests. Do not deploy until CI and local source compatibility checks pass.
