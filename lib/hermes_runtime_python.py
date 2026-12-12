#!/usr/bin/env python3
"""Run scripts importing Hermes with its installed Python, preserving HERMES_HOME."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def candidates(root, owner):
    """Prefer the PM-committed dependency environment over legacy venvs."""
    key = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
    for home in dict.fromkeys([owner, root.parent, Path.home() / ".hermes"]):
        facts = home / "installs" / key / "facts.json"
        if not facts.is_file():
            continue
        data = json.loads(facts.read_text(encoding="utf-8-sig"))
        selected = data.get("packages", {}).get("venv", {}).get("environment")
        if selected:
            if not isinstance(selected, str):
                raise RuntimeError(f"Invalid committed environment in {facts}")
            # Do not resolve the executable symlink: Python must see its venv path.
            yield Path(selected).expanduser() / "bin" / "python"
            return
    for path in (root / "venv/bin/python", root / ".venv/bin/python"):
        yield path


def select_runtime(root, owner, env):
    if not (root / "hermes_cli").is_dir():
        raise RuntimeError(f"Hermes source checkout not found: {root}; set HERMES_INSTALL_DIR.")
    pythonpath = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH", "")]))
    launch_env = dict(env, PYTHONPATH=pythonpath)
    # Prevent an inherited PYTHONHOME from redirecting the selected venv.
    launch_env.pop("PYTHONHOME", None)
    # Verify the exact dependency and API needed by the stress test, not just
    # whether a candidate executable exists or prints a version.
    probe = ("import sys, pathlib; import ruamel.yaml; import approval.smart as smart; "
             "assert callable(smart._smart_approve); "
             "assert pathlib.Path(smart.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]).resolve())")
    errors = []
    for python in candidates(root, owner):
        if not python.is_file() or not os.access(str(python), os.X_OK):
            errors.append(f"{python}: missing executable")
            continue
        try:
            result = subprocess.run([str(python), "-c", probe, str(root)], env=launch_env,
                                    capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            errors.append(f"{python}: {exc}")
            continue
        if result.returncode == 0:
            return str(python), launch_env
        errors.append(f"{python}: {(result.stderr or result.stdout).strip().splitlines()[-1:]}")
    raise RuntimeError("No usable Hermes runtime; run the official Hermes repair/update if its committed environment is broken. "
                       + "; ".join(errors))


def main():
    owner = Path(os.environ.get("PUSHBUTTON_HERMES_OWNER_HOME", str(Path.home() / ".hermes"))).expanduser()
    root = Path(os.environ.get("PUSHBUTTON_HERMES_INSTALL_DIR",
                os.environ.get("HERMES_INSTALL_DIR", str(owner / "hermes-agent")))).expanduser().resolve()
    try:
        python, env = select_runtime(root, owner, os.environ)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"hermes-python: {exc}", file=sys.stderr)
        return 1
    if sys.argv[1:] == ["--runtime-path"]:
        print(python)
        return 0
    if len(sys.argv) < 2:
        print("Usage: hermes-python SCRIPT [ARGS...] or hermes-python -c CODE", file=sys.stderr)
        return 2
    os.execve(python, [python] + sys.argv[1:], env)


if __name__ == "__main__":
    sys.exit(main())
