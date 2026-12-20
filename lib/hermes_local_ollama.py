#!/usr/bin/env python3
"""Ordinary Hermes sessions on native Ollama (Metal/MLX-capable macOS or CPU/other GPUs).

No fleet, systemd, or CUDA build is needed. The private loopback daemon uses the
normal Ollama model store and the existing durable Pushbutton Hermes profiles.
"""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler

from hermes_ollama_fleet import ensure_hermes, estimated_qwen38_vram
from ollama_user_install import download, ensure_ollama, latest_release
from pushbutton_capacity import resolve_budget
from ollama_parallel_probe import verify_overlap

DEFAULT_MODEL = "qwen3.8:27b"
MIN_CONTEXT = 64000
ROLE_NAMES = ("manager", "fast", "coder", "reviewer", "deep")
ROLE_DESCRIPTIONS = (
    "Project manager and orchestrator.", "Fast reconnaissance and triage.",
    "Implementation specialist for coding and testing.",
    "Independent reviewer for correctness and regressions.",
    "Deep architecture and difficult debugging.",
)
LOCAL_HTTP = build_opener(ProxyHandler({}))


class ContextProbeError(RuntimeError):
    """A model loaded or inference returned, but the intended local capacity was not verified."""


def api(url, path, payload=None, timeout=5):
    request = Request(url + path, data=json.dumps(payload).encode() if payload is not None else None,
                      headers={"Content-Type": "application/json"})
    try:
        with LOCAL_HTTP.open(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Ollama {path}: HTTP {exc.code}: {exc.read(4096).decode(errors='replace')}") from exc
    if result.get("error"):
        raise RuntimeError(f"Ollama {path}: {result['error']}")
    return result


def ensure_native_ollama():
    if platform.system() != "Darwin":
        return ensure_ollama(no_update=True)
    # Prefer the actual native binary, even when the app has not added its CLI
    # to PATH. Never change /Applications, install a privileged helper, or kill
    # the user's existing Ollama app.
    root = Path.home() / ".local/share/pushbutton/ollama-mac"
    app = root / "Ollama.app"
    candidates = (shutil.which("ollama"),
                  "/Applications/Ollama.app/Contents/Resources/ollama",
                  str(Path.home() / "Applications/Ollama.app/Contents/Resources/ollama"),
                  str(app / "Contents/Resources/ollama"))
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        binary = app / "Contents/Resources/ollama"
        if binary.is_file() and os.access(binary, os.X_OK):
            return str(binary)
        if app.exists():
            raise RuntimeError(f"Incomplete existing Ollama installation at {app}; move it aside and retry.")
        release = latest_release()
        asset = next((a for a in release.get("assets", []) if a.get("name") == "Ollama-darwin.zip"), None)
        if not asset or not asset.get("browser_download_url", "").startswith("https://github.com/ollama/ollama/releases/download/"):
            raise RuntimeError("Official Ollama release has no macOS app archive. Install Ollama from ollama.com/download.")
        print(f"Installing native Ollama in {root} (no sudo).", flush=True)
        with tempfile.TemporaryDirectory(prefix="install-", dir=root) as tmp:
            archive = Path(tmp) / asset["name"]
            download(asset, archive)
            subprocess.run(["ditto", "-x", "-k", str(archive), tmp], check=True)
            extracted = Path(tmp) / "Ollama.app"
            if not os.access(extracted / "Contents/Resources/ollama", os.X_OK):
                raise RuntimeError("Downloaded Ollama app has no executable CLI.")
            extracted.rename(app)
        return str(binary)


def available_memory_mib():
    if platform.system() == "Darwin":
        try:
            # Leave 25% of unified memory to macOS and other applications.
            total = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True))
            return total * 3 // 4 // (1024 * 1024)
        except (OSError, ValueError, subprocess.CalledProcessError):
            return 0
    try:
        match = re.search(r"^MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text(), re.M)
        return int(match[1]) // 1024 if match else 0
    except OSError:
        return 0


def choose_context(requested, models, slots):
    if requested != "auto":
        context = int(requested)
        if context < MIN_CONTEXT:
            raise ValueError(f"Hermes requires at least {MIN_CONTEXT} tokens of context")
        return context
    # Reuse the conservative existing native-Qwen estimate, not a claim that
    # every machine with this much RAM can actually run the model. Other tags
    # use a conservative minimum until we have architecture-specific estimates.
    if all(model == DEFAULT_MODEL for model in models):
        available = available_memory_mib()
        for context in (262144, 131072, 65536):
            if estimated_qwen38_vram(context, slots) <= available:
                return context
    return 65536


def normalized_tag(model):
    aliases = {"q38": DEFAULT_MODEL, "qwen38": DEFAULT_MODEL, "qwen3.8-27b": DEFAULT_MODEL}
    tag = aliases.get(model.lower(), model)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:-]*", tag):
        raise ValueError(f"Use an Ollama model tag (not a GGUF selector): {model!r}")
    if re.search(r"(?:[:\-])cloud(?:$|[:\-])", tag, re.I):
        raise ValueError(f"Cloud model {tag!r} is not a local Ollama model")
    return tag


def canonical_tag(model):
    return model if ":" in model.rsplit("/", 1)[-1] else model + ":latest"


def role_models(models):
    if len(models) == 1:
        return (models[0],) * 5
    if len(models) == 2:
        return (models[1], models[0], models[1], models[1], models[1])
    return (models[1], models[0], models[1], models[2], models[-1])


def free_port(preferred=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", preferred or 0))
        return sock.getsockname()[1]


def stop_daemon(process):
    # Only this owned process group (daemon + runner), never a shared Ollama app.
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def start_daemon(stack, ollama, context, slots, state, cache=None, port=None):
    port = free_port(port)
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, OLLAMA_HOST=url, OLLAMA_CONTEXT_LENGTH=str(context),
               OLLAMA_NUM_PARALLEL=str(slots), OLLAMA_MAX_LOADED_MODELS="1",
               OLLAMA_FLASH_ATTENTION="1", OLLAMA_KV_CACHE_TYPE="q8_0",
               OLLAMA_NO_CLOUD="1")
    if cache:
        env["OLLAMA_MODELS"] = str(Path(cache).expanduser().resolve())
    logs = state / "logs"
    logs.mkdir(exist_ok=True)
    logfile = logs / f"ollama-{port}.log"
    log = stack.enter_context(logfile.open("ab"))
    proc = subprocess.Popen([ollama, "serve"], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                            env=env, start_new_session=True)
    stack.callback(stop_daemon, proc)
    print(f"Native Ollama: {url} (context {context}, slots {slots}; log: {logfile})", flush=True)
    for _ in range(120):
        if proc.poll() is not None:
            break
        try:
            api(url, "/api/version")
            if proc.poll() is None:
                return url, env, proc
        except (OSError, ValueError, RuntimeError):
            time.sleep(.25)
    raise RuntimeError(f"Ollama failed to start. See {logfile}.")


def verify_models(ollama, url, env, models, context, slots=1):
    names = {row["name"] for row in api(url, "/api/tags")["models"]}
    for model in dict.fromkeys(models):
        tag = canonical_tag(model)
        if tag not in names and model not in names:
            subprocess.run([ollama, "pull", model], env=env, check=True)
        show = api(url, "/api/show", {"model": model}, timeout=60)
        if show.get("remote_model") or show.get("remote_host"):
            raise RuntimeError(f"{model} is a remote model, not a local inference route")
        limits = [v for k, v in show.get("model_info", {}).items()
                  if k.endswith(".context_length") and isinstance(v, int)]
        if limits and context > max(limits):
            raise ContextProbeError(f"{model} advertises only {max(limits)} tokens; requested {context}. Use --context N.")
        print(f"Verifying {model} at {context} tokens via its actual OpenAI-compatible route...", flush=True)
        # Deliberately omit num_ctx: check the default Hermes will actually use,
        # not just a one-off override applied to the test request.
        try:
            result = api(url, "/v1/chat/completions", {"model": model,
                         "messages": [{"role": "user", "content": "Hi"}],
                         "stream": False, "max_tokens": 1}, timeout=300)
        except (OSError, RuntimeError) as exc:
            raise ContextProbeError(f"{model} inference at {context} tokens failed: {exc}") from exc
        if not result.get("choices"):
            raise RuntimeError(f"{model} did not return an OpenAI-compatible completion")
        loaded = api(url, "/api/ps")["models"]
        row = next((m for m in loaded if m.get("name") in (tag, model)), None)
        actual = row.get("context_length") if row else None
        if not isinstance(actual, int) or actual < context:
            raise ContextProbeError(f"{model}: Ollama reports context_length={actual}, requested {context}. "
                               "Use a recent Ollama and select a context that fits.")
        if platform.system() == "Darwin" and platform.machine() == "arm64" and not row.get("size_vram", 0) > 0:
            raise ContextProbeError(f"{model}: Apple Silicon detected but Ollama did not report GPU residency.")
        print(f"{model}: verified context={actual}; GPU bytes={row.get('size_vram', 'unknown')}", flush=True)
        if slots > 1:
            verify_overlap(url, model, context=context)


def configure_profiles(hermes, prefix, models, url, budget, args):
    # Reuse the same manager and specialist names as the CUDA launcher. Update
    # only routing/budget keys; never replace a profile, its memories or sessions.
    profile_root = Path.home() / ".hermes/profiles"
    if os.environ.get("HERMES_HOME"):
        profile_root = Path(os.environ["HERMES_HOME"]).expanduser() / "profiles"
    for role, description, model in zip(ROLE_NAMES, ROLE_DESCRIPTIONS, role_models(models)):
        name = f"{prefix}-{role}"
        if not (profile_root / name).is_dir():
            subprocess.run([hermes, "profile", "create", name, "--description", description, "--no-alias"], check=True)
        values = {
            "model.provider": "custom", "model.default": model, "model.base_url": url + "/v1",
            "model.api_mode": "chat_completions", "model.context_length": budget["client_context"],
            "model.ollama_num_ctx": budget["context"],
            "compression.enabled": "true", "compression.threshold_tokens": budget["compact_trigger"],
            "terminal.cwd": ".", "OPENAI_API_KEY": "pushbutton-local",
        }
        for key, value in values.items():
            subprocess.run([hermes, "-p", name, "config", "set", key, str(value)],
                           stdout=subprocess.DEVNULL, check=True)
        for key, value in (("web.search_backend", args.web_search_backend),
                           ("web.extract_backend", args.web_extract_backend)):
            subprocess.run([hermes, "-p", name, "config", "set", key, value], stdout=subprocess.DEVNULL)
    return f"{prefix}-manager"


def selected_models(args, previous):
    models = args.models
    if args.select or not models and not (args.resume and previous):
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise ValueError("Supply a MODEL or run hermes-local --select in an interactive terminal")
        default = " ".join(models or previous or [DEFAULT_MODEL])
        selection = input(f"Ollama model tag(s), separated by spaces [{default}]: ").strip()
        models = selection.split() if selection else default.split()
    elif not models:
        models = previous
    if not 1 <= len(models) <= 4:
        raise ValueError("Supply one to four model tags")
    return [normalized_tag(model) for model in models]


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*")
    parser.add_argument("--select", action="store_true")
    ui = parser.add_mutually_exclusive_group()
    for mode in ("tui", "cli", "desktop"):
        ui.add_argument("--" + mode, dest="ui", action="store_const", const=mode)
    parser.add_argument("--resume", action="store_true", help="Resume latest manager session")
    parser.add_argument("--local-context", "--context", default=os.getenv("CLAUDE_LOCAL_CONTEXT", "auto"))
    parser.add_argument("--local-client-context", type=int, default=os.getenv("CLAUDE_LOCAL_CLIENT_CONTEXT"))
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--local-cache", help="Ollama model store for this daemon (otherwise use the standard store)")
    parser.add_argument("--local-port-base", type=int)
    parser.add_argument("--bot-prefix", default=os.getenv("HERMES_LOCAL_BOT_PREFIX", "pushbutton"))
    parser.add_argument("--web-search-backend", default=os.getenv("HERMES_LOCAL_WEB_SEARCH_BACKEND", "exa"))
    parser.add_argument("--web-extract-backend", default=os.getenv("HERMES_LOCAL_WEB_EXTRACT_BACKEND", "firecrawl"))
    parser.add_argument("--no-telemetry", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no-parallel", action="store_true", help="Accepted for compatibility; Ollama owns download concurrency")
    # The regular launch syntax is a bare --resume; also accept the upstream
    # spelling --resume latest without mistaking latest for a model tag.
    argv = [arg for i, arg in enumerate(argv) if not (arg == "latest" and i and argv[i-1] == "--resume")]
    args = parser.parse_intermixed_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.bot_prefix):
        parser.error("--bot-prefix must contain letters, numbers, underscores or hyphens")
    if not 1 <= args.slots <= 128:
        parser.error("--slots must be between 1 and 128")
    return args


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.resume and args.ui == "desktop":
        raise ValueError("Use --tui --resume or --cli --resume; Desktop resumes from its session picker")
    state = Path(os.getenv("CLAUDE_LOCAL_STATE", "~/.local/share/pushbutton/claude-local")).expanduser() / "hermes-native" / args.bot_prefix
    saved = state / "models.json"
    previous = json.loads(saved.read_text()) if saved.is_file() else []
    models = selected_models(args, previous)
    context = choose_context(args.local_context, models, args.slots)
    budget = resolve_budget(context, client_context=args.local_client_context, compact=.65)
    if budget["client_context"] < MIN_CONTEXT:
        raise ValueError(f"Hermes requires a client context of at least {MIN_CONTEXT}")
    if args.no_telemetry:
        os.environ.update(DISABLE_TELEMETRY="1", DISABLE_ERROR_REPORTING="1", DO_NOT_TRACK="1",
                          OTEL_SDK_DISABLED="true", HERMES_DISABLE_TELEMETRY="1")
    state.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((state / "session.lock").open("a"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another native Hermes session is using {args.bot_prefix}; resume it or choose another --bot-prefix") from exc
        hermes = ensure_hermes()
        ollama = ensure_native_ollama()
        candidates = [context]
        if args.local_context == "auto":
            candidates += [tier for tier in (131072, 65536) if tier < context and
                           (args.local_client_context is None or args.local_client_context <= tier)]
        for candidate in candidates:
            # Close a failed attempt's daemon before trying a smaller automatic
            # tier. An explicit context is never silently reduced.
            with ExitStack() as attempt:
                url, env, proc = start_daemon(attempt, ollama, candidate, args.slots, state,
                                               args.local_cache, args.local_port_base)
                try:
                    verify_models(ollama, url, env, models, candidate, args.slots)
                except ContextProbeError as exc:
                    if candidate == candidates[-1]:
                        raise
                    print(f"{exc} Retrying at a smaller automatic context.", file=sys.stderr, flush=True)
                    continue
                stack.enter_context(attempt.pop_all())
                budget = resolve_budget(candidate, client_context=args.local_client_context, compact=.65)
                break
        profile = configure_profiles(hermes, args.bot_prefix, models, url, budget, args)
        # Record only after provisioning succeeds; never replace transcript data.
        with tempfile.NamedTemporaryFile(mode="w", dir=state, delete=False) as handle:
            json.dump(models, handle)
            temporary = handle.name
        os.replace(temporary, saved)
        mode = args.ui or ("desktop" if platform.system() == "Darwin" and not args.resume and not os.getenv("SSH_CONNECTION") else "tui")
        launch = [hermes, "-p", profile]
        if mode == "desktop":
            launch.append("desktop")
        elif mode == "tui":
            launch.append("--tui")
        else:
            launch.append("--cli")
        if args.resume:
            launch += ["--resume", "latest"]
        status = subprocess.call(launch)
        if status == 0 and mode == "desktop":
            print("Desktop handed off; keeping native Ollama running. Press Ctrl-C to stop it.", flush=True)
            status = proc.wait()
        return status


if __name__ == "__main__":
    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, EOFError, subprocess.CalledProcessError) as exc:
        print(f"hermes-local: {exc}", file=sys.stderr)
        sys.exit(1)
