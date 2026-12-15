"""Read-only inspection of unresolved human or unclassified admissions.

A failed or interrupted request is not necessarily safe to replay: its tools
might already have performed side effects. This report never retries, clears,
or writes the Hermes session database.
"""
import datetime as dt
import json
from pathlib import Path
import sqlite3
from hermes_research_share import atomic, private_dir


def is_automation(row, payload):
    return (row.get("principal_id", "").startswith("automation:") or
            bool(payload.get("local_automation_v1") or
                 (payload.get("native_text_v1") or {}).get("automation")))


def outstanding(db):
    connection = sqlite3.connect(db.resolve(strict=True).as_uri() + "?mode=ro", uri=True, timeout=3)
    try:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("""
            SELECT admission_id, target_session_id, principal_id, status, outcome, payload_json
            FROM session_admissions
            WHERE status IN ('queued', 'started', 'unknown')
               OR (status='terminal' AND outcome IN ('failed', 'rejected', 'interrupted'))
            ORDER BY admission_id
            """)
        report = []
        for row in rows:
            row = dict(row)
            try:
                payload = json.loads(row.pop("payload_json"))
                if not isinstance(payload, dict):
                    raise ValueError("not a mapping")
            except (ValueError, TypeError):
                payload = {}
            if is_automation(row, payload):
                continue
            report.append({**row, "text": payload.get("text"),
                           "disposition": "review outcome; do not blindly replay"})
        return report
    finally:
        connection.close()


def save_audit(home):
    db = home / "state.db"
    if not db.is_file():
        return None
    target = private_dir(home / "operator-audit")
    rows = outstanding(db)
    # Stable per-admission files retain observations after the live ledger
    # compacts; the current report is not a definitive success history.
    entries = private_dir(target / "observations")
    for row in rows:
        aid = row["admission_id"]
        if not isinstance(aid, str) or not aid.isalnum():
            continue
        filename = entries / (aid + "-" + row["status"] + "-" + str(row["outcome"]) + ".json")
        if not filename.exists():
            try:
                with filename.open("x", encoding="utf-8") as f:
                    json.dump(row, f, indent=2)
            except FileExistsError:
                pass
    data = {"observed_at": dt.datetime.now(dt.timezone.utc).isoformat(), "rows": rows,
            "limitation": "Live admission table only. A completed receipt is not proof of task success. "
                          "Old compacted receipts and refusals before admission may be absent."}
    atomic(target / "CURRENT.json", json.dumps(data, indent=2))
    return len(rows)
