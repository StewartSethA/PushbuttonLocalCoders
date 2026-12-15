#!/usr/bin/env python3
"""Private, extractive research snapshots. No inference, database writes or network by default."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import tempfile
import uuid

MAX_BYTES = 512_000
MAX_FILES = 200
MAX_ROWS = 120
MEASURED = re.compile(r"(?i)\b(result|finding|measured|observed|baseline|accuracy|precision|recall|F1|chance|hypothesis|replicat\w*|ablation|negative|failed|confidence|limitation|blocked|conclusion|p-value)\b|\d+\s*(?:%|/\s*\d+)")
SENSITIVE = re.compile(r"(?i)api[_ -]?key|password|bearer\s+\S+|private[_ -]?key|access[_ -]?token|secret\s*[:=]")
EVIDENCE_NAMES = {"knowledge_ledger.md", "methods_ledger.md", "research_digest.md", "rediscovery_results.md",
                  "results.md", "results.json", "metrics.json", "findings.md", "negative_results.md",
                  "analysis.md", "replication.md", "conclusions.md", "summary.md"}
SKIP = {"data", "datasets", "models", "checkpoints", "logs", "cache", "node_modules", "venv", "research-share"}

def stamp():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid.uuid4().hex[:8]

def private_dir(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise RuntimeError("Research storage must be a private user-owned directory: " + str(path))
    return path

def atomic(path, text):
    fd, tmp = tempfile.mkstemp(prefix=".publish-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def collect_evidence(workspace):
    root = workspace.resolve(strict=True)
    if not root.is_dir() or root in (Path.home(), Path("/")):
        raise ValueError("Explicit project workspace required.")
    candidates = []
    for folder, dirs, files in os.walk(root, followlinks=False):
        directory = Path(folder)
        depth = len(directory.relative_to(root).parts)
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP
                         and not (directory / d).is_symlink()) if depth < 7 else []
        for name in sorted(files):
            path = directory / name
            if name.lower() not in EVIDENCE_NAMES or path.is_symlink():
                continue
            try:
                if path.is_file() and path.resolve().is_relative_to(root) and 0 < path.stat().st_size <= MAX_BYTES:
                    candidates.append(path)
            except OSError:
                continue
        if len(candidates) >= 5000:
            break
    # Prefer root ledgers, then evidence files, with stable order.
    candidates.sort(key=lambda p: (len(p.relative_to(root).parts), str(p.relative_to(root))))
    rows = []
    seen = set()
    for path in candidates[:MAX_FILES]:
        try:
            with path.open("rb") as stream:
                raw = stream.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                continue
            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            picked = []
            for line_no, line in enumerate(raw.decode("utf-8", "replace").splitlines(), 1):
                line = line.strip()
                if not line or len(line) > 1000 or SENSITIVE.search(line) or not MEASURED.search(line):
                    continue
                score = int(bool(re.search(r"\d", line))) * 3 + int(bool(re.search(r"(?i)observed|measured|result|baseline|chance|negative", line))) * 2
                picked.append((score, line_no, line))
            for score, line_no, line in sorted(picked, key=lambda x: (-x[0], x[1]))[:8]:
                rows.append({"source": str(path.relative_to(root)), "sha256": digest, "line": line_no,
                             "text": line, "score": score})
        except OSError:
            continue
    rows.sort(key=lambda r: (-r["score"], r["source"], r["line"]))
    return rows[:MAX_ROWS]

def render(title, rows, coverage):
    lines = ["# " + title, "", coverage, "",
             "Extractive, source-reported evidence; not independently verified conclusions. "
             "Hypotheses, negative results and limitations are retained. Identical artifacts do not establish independent replication.",
             "", "## Recorded findings and limitations", ""]
    for r in rows:
        prefix = (r["host"] + ": ") if "host" in r else ""
        lines.append(f"- {r['text']}  ({prefix}{r['source']}:L{r['line']}, SHA-256 {r['sha256']})")
    if not rows:
        lines.append("No qualifying evidence found in the bounded scan.")
    return "\n".join(lines) + "\n"

def snapshot(workspace, storage, *, host=None):
    storage = private_dir(storage)
    host = host or socket.gethostname()
    now = stamp()
    rows = collect_evidence(workspace)
    record = {"schema": 1, "host": host, "stamp": now, "rows": rows}
    directory = private_dir(storage / "snapshots") / now
    directory.mkdir(mode=0o700)
    (directory / "EVIDENCE.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    (directory / "RESEARCH_DIGEST.md").write_text(render("Research digest: " + host, rows, "UTC snapshot: " + now), encoding="utf-8")
    atomic(storage / "LATEST", now + "\n")
    return directory

def latest(storage):
    value = (storage / "LATEST").read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"\d{8}T\d{12}Z-[0-9a-f]{8}", value):
        raise ValueError("Invalid snapshot pointer.")
    directory = storage / "snapshots" / value
    if directory.is_symlink() or not directory.resolve().is_relative_to(storage.resolve()):
        raise ValueError("Unsafe snapshot path.")
    return directory

def read_record(path):
    if path.is_symlink() or path.stat().st_size > 1_000_000:
        raise ValueError("Unsafe or oversized evidence record.")
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record.get("schema") != 1 or not isinstance(record.get("host"), str) or
            not isinstance(record.get("stamp"), str) or not isinstance(record.get("rows"), list) or
            len(record["rows"]) > MAX_ROWS):
        raise ValueError("Unsupported evidence schema.")
    for r in record["rows"]:
        if (not isinstance(r, dict) or not isinstance(r.get("source"), str) or
            not re.fullmatch("[0-9a-f]{64}", r.get("sha256", "")) or type(r.get("line")) is not int or
            not isinstance(r.get("text"), str) or len(r["text"]) > 1000):
            raise ValueError("Invalid evidence row.")
    return record

def consolidate(paths, destination):
    destination = private_dir(destination)
    records = [read_record(p) for p in paths]
    seen = set()
    rows = []
    for record in records:
        for row in record["rows"]:
            # Same exact artifact and line are one observation, not replication.
            key = (row["sha256"], row["line"])
            if key not in seen:
                seen.add(key)
                rows.append(dict(row, host=record["host"]))
    rows.sort(key=lambda r: (-r.get("score", 0), r["host"], r["source"], r["line"]))
    now = stamp()
    directory = private_dir(destination / "meta") / now
    directory.mkdir(mode=0o700)
    coverage = "Snapshots: " + ", ".join(f"{r['host']} ({r['stamp']})" for r in records)
    (directory / "META_SUMMARY.md").write_text(render("Cross-machine research meta-summary", rows[:80], coverage), encoding="utf-8")
    (directory / "EVIDENCE.json").write_text(json.dumps({"schema": 1, "sources": records}, indent=2), encoding="utf-8")
    atomic(destination / "LATEST_META", now + "\n")
    return directory

def publish(local, shared, identity):
    """Explicitly configured, private shared storage only. Never publish to Git."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", identity) or identity in (".", ".."):
        raise ValueError("Invalid peer identity.")
    shared = private_dir(shared)
    peer = private_dir(private_dir(shared / "peers") / identity)
    src = latest(local)
    dst = private_dir(peer / "snapshots") / src.name
    if not dst.exists():
        dst.mkdir(mode=0o700)
        for name in ("EVIDENCE.json", "RESEARCH_DIGEST.md"):
            # Preserve exact content and never overwrite prior snapshots.
            (dst / name).write_bytes((src / name).read_bytes())
    atomic(peer / "LATEST", src.name + "\n")
    records = []
    for directory in sorted((shared / "peers").iterdir()):
        if directory.is_dir() and not directory.is_symlink() and (directory / "LATEST").is_file():
            records.append(latest(directory) / "EVIDENCE.json")
    return consolidate(records, local)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--workspace", type=Path, required=True)
    c.add_argument("--storage", type=Path, required=True)
    c.add_argument("--shared", type=Path)
    c.add_argument("--identity", default=socket.gethostname())
    a = sub.add_parser("aggregate")
    a.add_argument("--storage", type=Path, required=True)
    a.add_argument("records", type=Path, nargs="+")
    args = p.parse_args()
    if args.action == "collect":
        print(snapshot(args.workspace, args.storage))
        if args.shared:
            print(publish(args.storage, args.shared, args.identity))
    else:
        print(consolidate(args.records, args.storage))

if __name__ == "__main__":
    main()
