# Responsive persistent Hermes fleets

The ordinary persistent launcher is the entry point. A new managed multi-replica
fleet uses an interactive director lane, a separate worker inference lane, a
native local-only cron supervisor and native persistent Kanban dispatch. Workers
and the supervisor never borrow the director's reserved backend. A single coding
replica cannot offer this isolation; the launcher reports that limitation.

## Defaults

* Missing interactive busy mode defaults to `interrupt`, with acknowledgment.
  Explicit existing choices are preserved; a running viewer can cache its setting.
* One concurrent request per coding replica; capacity waits are bounded. A
  disconnected downstream closes its upstream HTTP connection, including during
  header wait. Actual model cancellation depends on the upstream server.
* Missing `kanban.auto_subscribe_on_create` defaults to false. Explicit existing
  subscriptions are not deleted or silently converted.
* A new managed cron supervisor runs every 15 minutes on the worker lane with
  local-only delivery. Existing active operator cron jobs prevent duplicate
  automatic provisioning. Explicitly paused managed jobs stay paused. Its
  authority comes only from durable user-authorized Kanban objectives; it must
  not invent new work when there is no objective.
* Independent Kanban workers retain their role-specific profiles. The director's
  managed persona records long-running objectives as Kanban roots instead of
  relying on an occupied foreground goal loop.
* No model inference is needed for private local research snapshots or admission
  auditing.

## Native source compatibility

The queue and goal patches are tested together against the exact Hermes revisions
`0d1146454c1f98757ec420f14ab480c29dc8367e` and
`f53fea45ee6e5a74cd44d80b1ee448a0a74877dd`. Source installation is deliberately
a separate maintenance operation: a shared live Hermes source must not be edited
while a gateway or worker may import it.

Read-only inspection from the Pushbutton checkout:

```bash
python3 lib/hermes_queue_patch.py check --bundle --source "$HOME/.hermes/hermes-agent"
```

After verified backups, a controlled drain of all users of that source, and
disabled automatic respawn, apply both patches once using the same command with
`apply --bundle --offline-maintenance`. Roll back with `rollback --bundle
--offline-maintenance`. The helper refuses mixed or unrecognized source bytes.
Do not apply against a checkout still used by another host on shared storage.
Do not use a forced process kill to bypass the check.

Existing running fleets are **not** automatically restarted by an update or
reattach. Review existing foreground objectives and wake subscriptions before
retiring them; a paused goal must never be silently resumed. Check
`hermes-recover status` for recovery diagnostics. The native `/goal budget N`
command changes an existing budget without losing its objective or counters once
the compatible patch is active. These are migration controls, not commands the
operator should need for routine interactions.

## Research records and sharing

On a persistent fleet with a specific project workspace (not the home directory
or filesystem root), a non-LLM collector saves snapshots every 15 minutes under
`$HERMES_HOME/research-share/snapshots/<timestamp>/`. Each contains
`RESEARCH_DIGEST.md` and `EVIDENCE.json`. The atomically updated `LATEST` pointer
identifies the current snapshot. The collector selects bounded, named scientific
record files, keeps source paths, line numbers and content hashes, and does not
scan raw datasets, model weights, logs, or credentials by design. These are
extractive source-reported observations, not independently established findings.

For explicitly authorized peer sharing, create the private
`$HERMES_HOME/research-share-config.json` on each host once, with a common
user-owned mode-0700 shared directory accessible to all peers, and a distinct
identity. Example (replace the illustrative values with the real private mount
and identity):

```json
{"shared": "/private/shared/research-evidence", "identity": "machine-one"}
```

The next snapshot publishes only the selected research evidence to that location
and builds a deduplicated local meta-summary under
`research-share/meta/<timestamp>/META_SUMMARY.md`; `LATEST_META` points at it.
Previous snapshots are retained. Do not configure a public share. Redaction is
heuristic, not a confidentiality guarantee: review the source evidence before
enabling sharing. A common filesystem must actually be available; independent
unconnected directories with the same name do not synchronize. On machines
without a shared filesystem, copy reviewed `EVIDENCE.json` snapshots to the
controller and use `python3 lib/hermes_research_share.py aggregate --storage
<private-controller-directory> <record1> <record2> ...`. No findings are pushed
to Git by this feature.

## Instruction durability and limits

`$HERMES_HOME/operator-audit/CURRENT.json` reports current pending, unknown,
failed, rejected and interrupted human/unclassified admissions, and per-admission
observations survive subsequent ledger compaction once collected. It is private,
never part of research sharing. The report cannot recover old compacted receipts
or inputs refused before admission. A completed receipt is not proof of scientific
success. Do not automatically replay instructions whose tools may already have
had side effects. Unresolved execution requires reconciliation.

The combined regression workflow uses isolated upstream checkouts and fake HTTP
inference backends; a production canary must still verify real GPU execution,
actual provider cancellation, existing-session notification migration, goal
handoff, external supervisor recovery and cross-host sharing. Native cron jobs
and personas do not alone guarantee a model will correctly translate every
objective into durable tasks. The release does not promise bounded substantive
responses under a stalled model or unavailable hardware.
