"""Launch an isolated Hermes session against a local, single-host Ollama fleet."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import urlopen, Request

from coder_local_lb import Handler, Pool, ThreadingHTTPServer
from ollama_user_install import ensure_ollama, writable_directory


def api(url, path, data=None, timeout=5):
    body = json.dumps(data).encode() if data is not None else None
    request = Request(url + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def start_worker(stack, gpu, port, model, context, logdir, ollama):
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OLLAMA_HOST=url,
               OLLAMA_VULKAN="0", GGML_VK_VISIBLE_DEVICES="-1", OLLAMA_SCHED_SPREAD="false",
               OLLAMA_CONTEXT_LENGTH=str(context), OLLAMA_NUM_PARALLEL="1",
               OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_KEEP_ALIVE="-1")
    logpath = logdir / f"ollama-{port}.log"
    print(f"Starting {gpu} at {url} (log {logpath})", flush=True)
    log = stack.enter_context(logpath.open("ab"))
    daemon = subprocess.Popen([ollama, "serve"], env=env, stdout=log, stderr=log)
    stack.callback(stop, daemon)
    for _ in range(120):
        if daemon.poll() is not None:
            raise RuntimeError(f"Ollama exited during startup. See {logpath}")
        try:
            api(url, "/api/version")
            break
        except OSError:
            time.sleep(0.25)
    else:
        raise RuntimeError(f"Ollama did not become ready. See {logpath}")
    names = {m["name"] for m in api(url, "/api/tags")["models"]}
    if model not in names and model + ":latest" not in names:
        subprocess.run([ollama, "pull", model], env=env, check=True)
    # A load-only request does not necessarily construct the inference graph.
    # Decode a token to catch scheduler assertions before opening the agent.
    try:
        api(url, "/api/generate", {"model": model, "prompt": "Hi", "stream": False,
                                   "keep_alive": -1, "options": {"num_ctx": context, "num_predict": 1}}, timeout=300)
    except OSError as exc:
        raise RuntimeError(f"Inference probe failed for {model} on {gpu}. See {logpath}: {exc}") from exc
    loaded = api(url, "/api/ps")["models"]
    worker = next((m for m in loaded if m["name"] in (model, model + ":latest")), None)
    if not worker or not (worker.get("size_vram", 0) >= worker["size"] > 0):
        raise RuntimeError(f"{model} did not load fully on {gpu}. Check {logpath}.")
    actual = worker.get("context_length")
    if not isinstance(actual, int) or actual < context:
        raise RuntimeError(f"{url}/api/ps reports context_length={actual} for {model}; "
                           f"requested {context}. Check the Ollama version and available VRAM.")
    return url


def ensure_hermes():
    """Find user-local Hermes or bootstrap it without interactive setup."""
    home = Path.home()
    hermes_home = Path(os.environ.get("HERMES_HOME", str(home / ".hermes"))).expanduser()
    install_dir = Path(os.environ.get("HERMES_INSTALL_DIR", str(hermes_home / "hermes-agent"))).expanduser()
    search_dirs = (home / ".local/bin", home / ".cargo/bin", install_dir / "venv/bin",
                   install_dir / ".venv/bin")
    # A piped installer cannot rely on shell startup files having sourced PATH.
    existing = os.environ.get("PATH", "").split(os.pathsep)
    for directory in search_dirs:
        if str(directory) not in existing:
            existing.append(str(directory))
    os.environ["PATH"] = os.pathsep.join(existing)
    executable = shutil.which("hermes")
    if executable:
        print(f"Using Hermes Agent: {executable}", flush=True)
        return executable

    print("Hermes Agent missing; installing official CLI non-interactively as the current user.", flush=True)
    if not shutil.which("curl") or not shutil.which("bash"):
        raise RuntimeError("Hermes Agent installation requires curl and bash.")
    # Official non-interactive installation does not ask for a sudo password
    # or provider credentials. A missing system library may still require an
    # administrator; do not start the GPU fleet if the installer fails.
    with tempfile.TemporaryDirectory(prefix="pushbutton-hermes-install-") as tmp:
        installer = Path(tmp) / "install.sh"
        subprocess.run(["curl", "-fsSL", "--retry", "2",
                        "https://hermes-agent.nousresearch.com/install.sh",
                        "-o", str(installer)], check=True, stdin=subprocess.DEVNULL)
        subprocess.run(["bash", str(installer), "--non-interactive",
                        "--skip-browser", "--skip-computer-use", "--no-gateway-service"],
                       check=True, stdin=subprocess.DEVNULL)
    executable = shutil.which("hermes")
    if not executable:
        raise RuntimeError("Official Hermes installer finished, but the CLI could not be found in PATH or user install directories.")
    print(f"Hermes Agent ready: {executable}", flush=True)
    return executable


def run(args, stack):
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("A working NVIDIA driver and nvidia-smi are required before starting the fleet.")
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).split()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        selected = []
        for item in visible.split(","):
            item = item.strip()
            if item in devices:
                selected.append(item)
            elif item.isdecimal() and int(item) < len(devices):
                selected.append(devices[int(item)])
            else:
                raise RuntimeError("CUDA_VISIBLE_DEVICES must contain GPU indices or full NVIDIA GPU UUIDs.")
        devices = selected
    count = min(len(devices), 16) if args.gpus is None else args.gpus
    if not 2 <= count <= min(16, len(devices)) or len(set(devices[:count])) != count:
        raise RuntimeError("Select 2–16 distinct available GPUs, including one for approvals.")
    if not 1 <= args.port_base <= 65535 - count:
        raise RuntimeError("Invalid port range or context length.")
    # Detect existing listeners before loading models on any card.
    for port in range(args.port_base, args.port_base + count + 1):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))

    # Check actual filesystem access before any model downloads. The fleet
    # never needs to elevate privileges or replace a system Ollama daemon.
    logdir = writable_directory(args.log_dir)
    models = writable_directory(os.environ.get("OLLAMA_MODELS", str(Path.home() / ".ollama/models")))
    os.environ["OLLAMA_MODELS"] = str(models)
    print(f"Permissions OK: UID {os.geteuid()}, {count} visible NVIDIA GPUs; "
          f"writable models={models}, logs={logdir}.", flush=True)
    hermes = ensure_hermes()
    ollama = ensure_ollama(no_update=args.ollama_no_update)
    home = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="pushbutton-hermes-")))
    urls = []
    for i, gpu in enumerate(devices[:count]):
        model = args.approval_model if i == count - 1 else args.model
        urls.append(start_worker(stack, gpu, args.port_base + i, model, args.context, logdir, ollama))
    approval_url = urls.pop()
    router = ThreadingHTTPServer(("127.0.0.1", args.port_base + count), Handler)
    stack.callback(router.server_close)
    router.pool = Pool([{"model": args.model, "url": url, "context_length": args.context} for url in urls], least_busy=True)
    router.verbose = False
    threading.Thread(target=router.serve_forever, daemon=True).start()
    stack.callback(router.shutdown)
    coder_url = f"http://127.0.0.1:{router.server_port}/v1"
    config = {
        "model": {"provider": "custom", "default": args.model, "base_url": coder_url,
                  "api_mode": "chat_completions", "context_length": args.context,
                  "ollama_num_ctx": args.context},
        "delegation": {"model": args.model, "base_url": coder_url,
                       "max_concurrent_children": max(1, len(urls) - 1), "max_spawn_depth": 1},
        "approvals": {"mode": "smart"},
        "auxiliary": {"approval": {"provider": "ollama", "model": args.approval_model,
                                   "base_url": approval_url + "/v1"}},
        "checkpoints": {"enabled": False},
    }
    (home / "config.yaml").write_text(json.dumps(config, indent=2))
    env = dict(os.environ, HERMES_HOME=str(home), OPENAI_API_KEY="pushbutton-local",
               OPENAI_BASE_URL=coder_url)
    print(f"{len(urls)} coding GPU(s) at {coder_url}; approvals at {approval_url}. "
          f"Temporary Hermes state: {home}", flush=True)
    # The curl | bash installer owns stdin until EOF. Reattach the interactive
    # agent to its controlling terminal rather than passing a consumed pipe.
    tty = None
    if not sys.stdin.isatty():
        try:
            tty = stack.enter_context(open("/dev/tty", "rb", buffering=0))
        except OSError:
            pass  # noninteractive automation/tests keep their inherited stdin
    cli = subprocess.Popen([hermes] + (["--tui"] if args.tui else []), env=env, stdin=tty)
    stack.callback(stop, cli)
    return cli.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="qwen3.8:27b")
    parser.add_argument("--gpus", type=int, help="total GPU count, including the reviewer (default: up to 16 visible GPUs)")
    parser.add_argument("--approval-model", help="Ollama reviewer tag (default: same as coder)")
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--port-base", type=int, default=19280)
    parser.add_argument("--log-dir", type=Path, default=Path(os.environ.get(
        "CLAUDE_LOCAL_STATE", "~/.local/share/pushbutton/claude-local")) / "hermes-fleet-logs")
    parser.add_argument("--tui", action="store_true")
    parser.add_argument("--ollama-no-update", action="store_true",
                        help="reuse a working installed Ollama without checking releases (install if absent)")
    args = parser.parse_args()
    if args.context < 64000:
        parser.error("Hermes requires --context of at least 64000 tokens")
    args.approval_model = args.approval_model or args.model
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        with ExitStack() as stack:
            return run(args, stack)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"hermes-local: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
