#!/usr/bin/env python3
"""Revision-pinned queue repair lifecycle; never restarts any process or service."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PATCHES = {
    "0d1146454c1f98757ec420f14ab480c29dc8367e": "hermes-operator-queue-0d114645.patch",
    "f53fea45ee6e5a74cd44d80b1ee448a0a74877dd": "hermes-operator-queue.patch",
}
EXISTING = (
    "gateway/session_authority.py",
    "gateway/session_automation.py",
    "persistence/sqlite/authority/_admission_store.py",
)
NEW = (
    "persistence/authority/pushbutton_queue_policy.py",
    "tests/gateway/test_pushbutton_queue_policy.py",
)
TARGETS = EXISTING + NEW


def git(source, *args):
    return subprocess.run(["git", "-C", str(source), *args], check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout


def read_target(source, name):
    path = source / name
    if path.is_symlink() or not path.resolve().is_relative_to(source.resolve()):
        raise RuntimeError("Unsafe target path: " + name)
    return path.read_bytes() if path.exists() else None


def inspect(source):
    """Compare exact upstream and expected patched bytes, not fuzzy context."""
    revision = git(source, "rev-parse", "HEAD").decode().strip()
    if revision not in PATCHES:
        raise RuntimeError("Unsupported Hermes revision: " + revision)
    patch = ROOT / "patches" / PATCHES[revision]
    with tempfile.TemporaryDirectory(prefix="hermes-queue-policy-") as temp:
        stage = Path(temp)
        original = {name: git(source, "show", f"HEAD:{name}") for name in EXISTING}
        original.update({name: None for name in NEW})
        # No active source or database changes during staging.
        for name, content in original.items():
            if content is not None:
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
        git(stage, "apply", "--check", str(patch))
        git(stage, "apply", str(patch))
        patched = {name: read_target(stage, name) for name in TARGETS}
        for name, content in patched.items():
            if content is None:
                raise RuntimeError("Missing staged target: " + name)
            compile(content, name, "exec")
    live = {name: read_target(source, name) for name in TARGETS}
    if live == original:
        return revision, patch, "clean"
    if live == patched:
        return revision, patch, "patched"
    changed = [name for name in TARGETS if live[name] not in (original[name], patched[name])]
    raise RuntimeError("Mixed or locally modified patch targets; refusing to overwrite: "
                       + ", ".join(changed or TARGETS))


def active_owners(proc=Path("/proc")):
    """Conservative Linux check; the caller must also disable automatic respawn.

    A gateway may lazily import files, so never patch a live shared source.
    This is not a lock against an independently launched process.
    """
    if not proc.is_dir() or not hasattr(os, "getuid"):
        raise RuntimeError("Offline owner verification requires Linux /proc")
    owners = []
    for entry in proc.iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            args = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            raise RuntimeError("Cannot verify same-user process " + entry.name)
        if ("gateway" in args and "run" in args
                or any(Path(arg).name == "hermes_ollama_fleet.py" for arg in args)
                or any(Path(arg).name == "hermes" for arg in args)
                or any("hermes-agent" in arg and Path(arg).suffix == ".py" for arg in args)):
            owners.append(entry.name)
    return sorted(owners, key=int)


def change(source, action, offline=False):
    revision, patch, state = inspect(source)
    print(f"Hermes revision: {revision}; queue policy: {state}")
    if action == "check":
        return state
    target = "patched" if action == "apply" else "clean"
    if state == target:
        print("No change needed.")
        return state
    if not offline:
        raise RuntimeError("Mutations require --offline-maintenance and disabled automatic respawn")
    owners = active_owners()
    if owners:
        raise RuntimeError("Possible live Hermes owners; refusing to mutate: " + ", ".join(owners))
    args = ["apply"] + (["--reverse"] if action == "rollback" else [])
    git(source, *args, "--check", str(patch))
    git(source, *args, str(patch))
    _, _, verified = inspect(source)
    if verified != target:
        raise RuntimeError("Unexpected post-apply state; inspect manually")
    print(f"Verified {verified}; unrelated source, ledger, and fleet configuration untouched.")
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "apply", "rollback"), nargs="?", default="check")
    parser.add_argument("--source", type=Path, default=Path(
        os.environ.get("HERMES_INSTALL_DIR", str(Path.home() / ".hermes/hermes-agent"))))
    parser.add_argument("--offline-maintenance", action="store_true",
                        help="Confirm all users of this source and their automatic respawn are stopped")
    args = parser.parse_args()
    try:
        change(args.source.expanduser().resolve(), args.action, args.offline_maintenance)
    except (OSError, RuntimeError, subprocess.CalledProcessError, SyntaxError) as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        if isinstance(error, subprocess.CalledProcessError):
            print(error.stderr.decode(errors="replace"), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
