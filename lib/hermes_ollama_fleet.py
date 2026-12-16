"""Launch an isolated Hermes session against a local, single-host Ollama fleet."""
import argparse
import errno
import fcntl
import hashlib
import math
from contextlib import ExitStack
import json
import os
import re
from pathlib import Path
import shutil
import shlex
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from urllib.request import urlopen, Request
from urllib.error import HTTPError

from coder_local_lb import Handler, Pool, ThreadingHTTPServer
from ollama_user_install import ensure_ollama, writable_directory
from ollama_legacy_cuda import legacy_gpu_arches, ensure_legacy_ollama
from ollama_parallel_probe import verify_overlap


# Prefer the published 40 GB Q8_0 Engram build over the 57 GB BF16 build.
# The smaller ISTA 3.25-bpw IQ3_XXS + Q8_0 combination is a separate split
# GGUF, not a verified Ollama registry tag. Keep explicit tags untouched.
QWEN4_FLEET_DEFAULT = "fabricaai/qwen4-unsloth:ud-iq3_s-q8"
QWEN4_VISION_MODEL = "fabricaai/qwen4-quasar:q3_k_xl"


def resolve_fleet_model(model):
    # A fully qualified tag, including qwen4:latest, is always an explicit choice.
    return {"qwen4": QWEN4_FLEET_DEFAULT, "qwen4-vision": QWEN4_VISION_MODEL}.get(model.lower(), model)


def is_qwen4(model):
    return bool(re.search(r"(?:^|/)qwen4(?:[-:]|$)", model.lower()))


def current_runner_log(logpath, start):
    with logpath.open("rb") as stream:
        stream.seek(max(start, logpath.stat().st_size - 2 * 1024 * 1024))
        return stream.read().decode("utf-8", errors="replace")


def verify_gpu_residency(model, worker, log_text):
    """Allow host lookup tables only, not CPU transformer/expert layers."""
    if not worker or not isinstance(worker.get("size_vram"), (int, float)) or worker["size_vram"] <= 0:
        raise RuntimeError("No GPU-resident model reported by /api/ps.")
    if is_qwen4(model):
        # The llama.cpp runner's layer count excludes input lookup layers.
        # /api/ps byte ratios count the huge host-mapped engram table and
        # cannot distinguish it from genuinely CPU-offloaded expert layers.
        counts = re.findall(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", log_text, re.I)
        if not counts:
            raise RuntimeError("Cannot verify Qwen4 GPU layer residency: no fresh runner 'offloaded N/M layers to GPU' diagnostic.")
        n, total = map(int, counts[-1])
        if total <= 0 or n != total:
            raise RuntimeError(f"Qwen4 has only {n}/{total} layers on GPU; transformer offload is not permitted.")
        # A caller's inherited CPU-MoE or broad tensor override could move
        # experts off-GPU even if all transformer blocks are assigned there.
        # Explicitly reject CPU expert/attention offload settings below.
        return f"{n}/{total} layers on GPU (host lookup tables permitted)"
    if not isinstance(worker.get("size"), (int, float)) or not worker["size_vram"] >= worker["size"] > 0:
        raise RuntimeError("Model is not fully GPU-resident.")
    return "fully GPU-resident"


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


def check_ports(base, count):
    """Allow recently closed connections but reject live listeners."""
    for port in range(base, base + count):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
                probe.listen(1)
            except OSError as exc:
                if exc.errno == errno.EADDRINUSE:
                    raise RuntimeError(
                        f"Port {port} is occupied or not yet reusable. "
                        f"Inspect: ss -ltnp 'sport = :{port}'. "
                        "Stop only the owning fleet or choose --port-base."
                    ) from exc
                raise


def lock_ports(stack, base, count):
    """Serialize cooperating launches; flock releases automatically on exit."""
    root = writable_directory(Path.home() / ".local/state/pushbutton/fleet-port-locks")
    for port in range(base, base + count):
        lock = stack.enter_context((root / f"{port}.lock").open("a"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another local fleet is reserving port {port}. "
                               "Wait for it to exit or choose --port-base.") from exc


def owned_worker_group(pgid, token):
    """Find live members of a private worker session with its unique marker."""
    marker = b"PUSHBUTTON_FLEET_WORKER=" + token.encode()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
            # After comm: state, ppid, pgrp, session.
            if fields[0] == "Z" or int(fields[2]) != pgid or int(fields[3]) != pgid:
                continue
            if marker in (proc / "environ").read_bytes().split(b"\0"):
                return True
        except (OSError, ValueError, IndexError):
            continue
    return False


def stop_worker(process, token):
    """Stop only the isolated process group created for this Ollama worker."""
    pgid = process.pid
    def alive():
        return process.poll() is None or owned_worker_group(pgid, token)
    def send(sig):
        if alive():
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                pass
    send(signal.SIGTERM)
    deadline = time.monotonic() + 8
    while alive() and time.monotonic() < deadline:
        time.sleep(0.1)
    if alive():
        send(signal.SIGKILL)
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        print(f"Worker {pgid} has not exited; inspect it before restarting.", file=sys.stderr)


def estimated_qwen4_vram(context, mtp=0, slots=1):
    # Measured V100 estimate: 17864 MiB at 65536, with ~918 MiB
    # context buffers. Include headroom and conservative context growth.
    return 18432 + math.ceil(max(0, context * slots - 65536) / 1024) * 16 + (2048 if mtp else 0)


QWEN38_NATIVE_MODEL = "qwen3.8:27b"
QWEN38_NATIVE_CONTEXT = 262144


def estimated_qwen38_vram(context, slots=1):
    """Conservative Q8 KV estimate for the Ollama 27B tag at long context.

    Allow 32 GiB for weights, runtime buffers, and headroom, plus 40 MiB
    per 1024 tokens per slot for KV. This is an estimate, not a measured
    guarantee; the startup residency/context probes remain mandatory.
    Preserve the legacy 64K path on smaller cards.
    """
    return 32768 + math.ceil(context * slots / 1024) * 40


def context_vram_threshold(model, context, mtp, slots):
    if model == QWEN4_FLEET_DEFAULT:
        return estimated_qwen4_vram(context, mtp, slots)
    if model == QWEN38_NATIVE_MODEL and context > 65536:
        return estimated_qwen38_vram(context, slots)
    return None


def auto_context(free_mib, mtp=0, slots=1):
    # Never silently try 1M: the 32GB V100 needs real measurements at that size.
    for context in (524288, 262144, 131072, 65536):
        if free_mib >= estimated_qwen4_vram(context, mtp, slots):
            return context
    return 65536


def thread_budget(count):
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    return max(1, min(8, n // count))


class FleetAllocationError(RuntimeError):
    """An invalid/unavailable allocation requires operator action, not a restart loop."""


def gpu_memory_inventory():
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.total,memory.free",
         "--format=csv,noheader,nounits"], text=True)
    memory = {}
    for line in raw.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) == 3:
            try:
                memory[fields[0]] = (int(fields[1]), int(fields[2]))
            except ValueError:
                continue
    return memory


def choose_gpu_allocation(devices, count, args):
    """Choose a fitting coding/approval split; never shrink an explicit count."""
    memory = gpu_memory_inventory()
    if any(gpu not in memory for gpu in devices):
        raise FleetAllocationError("Cannot query free VRAM for all visible GPUs.")
    ranked = sorted(devices, key=lambda gpu: memory[gpu][1], reverse=True)
    minimum = args.min_free_vram_mib
    coding_context = 65536 if args.context == "auto" else args.context
    approval_context = getattr(args, "approval_context", None)
    requested_slots = getattr(args, "approval_slots", None)
    approval_slots = requested_slots or 1

    def fits(gpu, model, context, mtp, slots):
        need = minimum if minimum is not None else context_vram_threshold(model, context, mtp, slots)
        # Avoid choosing an almost-full reviewer merely because the legacy
        # 64K preflight has no hard threshold for this tag.
        if need is None and model == QWEN38_NATIVE_MODEL:
            need = 18432
        return memory[gpu][1] >= (need or 0)

    # Prefer maximum eligible count, then strongest coding GPUs. Consider
    # each approval candidate because its context/slot requirements differ.
    for n in range(count, 0, -1):
        if args.gpus is not None and n != count:
            break
        if n == 1:
            if (args.approval_model != args.model or approval_context is not None
                    or requested_slots not in (None, 2)):
                continue
            candidate = next((gpu for gpu in ranked
                              if fits(gpu, args.model, coding_context, args.mtp, 2)), None)
            if candidate:
                return [candidate]
            continue
        for reviewer in reversed(ranked):
            reviewer_context = approval_context or (65536 if args.model == QWEN38_NATIVE_MODEL else coding_context)
            if not fits(reviewer, args.approval_model, reviewer_context,
                        0, approval_slots):
                continue
            coders = [gpu for gpu in ranked if gpu != reviewer
                      and fits(gpu, args.model, coding_context, args.mtp, 1)]
            if len(coders) >= n - 1:
                return coders[:n - 1] + [reviewer]
    detail = ", ".join(f"{gpu}: {memory[gpu][1]} MiB free" for gpu in ranked)
    raise FleetAllocationError(f"No fitting allocation for {'requested ' + str(count) if args.gpus is not None else 'any'} "
                               f"GPU(s), including the smart-approval worker. {detail}. "
                               "Use fewer GPUs, free only processes you control, or specify CUDA_VISIBLE_DEVICES. "
                               "No existing processes were stopped.")


def gpu_memory_preflight(devices, model, approval_model, context, minimum=None, mtp=0,
                         approval_context=None, approval_slots=1):
    """Check available, not nominal, VRAM before starting any model workers.

    Known Qwen4 and long-context Qwen3.8 configurations have conservative
    memory estimates, not guarantees. Other tags/contexts require an
    explicit threshold for a hard preflight.
    """
    memory = gpu_memory_inventory()
    missing = [gpu for gpu in devices if gpu not in memory]
    if missing:
        raise FleetAllocationError("Cannot query free VRAM for selected GPU(s): " + ", ".join(missing))
    print(f"VRAM preflight: {len(devices)} GPU(s), free "
          f"{min(memory[gpu][1] for gpu in devices)}–"
          f"{max(memory[gpu][1] for gpu in devices)} MiB.", flush=True)
    shared = len(devices) == 1
    def threshold_for(i, candidate):
        reviewer = not shared and i == len(devices) - 1
        tag = approval_model if reviewer else model
        if minimum is not None:
            return minimum
        ctx = (approval_context or (65536 if model == QWEN38_NATIVE_MODEL else candidate)) if reviewer else candidate
        slots = approval_slots if reviewer else (2 if shared else 1)
        return context_vram_threshold(tag, ctx, 0 if reviewer else mtp, slots)

    if context == "auto":
        context = 65536
        candidates = ((524288, 262144, 131072, 65536) if model == QWEN4_FLEET_DEFAULT else
                      (QWEN38_NATIVE_CONTEXT, 131072, 65536) if model == QWEN38_NATIVE_MODEL else
                      (65536,))
        for candidate in candidates:
            if all(memory[gpu][1] >= (threshold_for(i, candidate) or 0)
                   for i, gpu in enumerate(devices)):
                context = candidate
                break
        if model == QWEN38_NATIVE_MODEL and context < QWEN38_NATIVE_CONTEXT:
            print(f"Native 262144-token context did not pass the automatic VRAM estimate; "
                  f"selecting {context}. Use --context 262144 to require full context (no automatic fallback).", flush=True)
        print(f"Automatic coding context: {context} tokens (estimated fit; inference will validate).", flush=True)
    blocked = []
    for i, gpu in enumerate(devices):
        threshold = threshold_for(i, context)
        total, free = memory[gpu]
        if threshold is not None and free < threshold:
            blocked.append(f"{gpu}: {free}/{total} MiB free (need ~{threshold})")
    if blocked:
        detail = "\n".join(blocked[:4])
        if len(blocked) > 4:
            detail += f"\n... and {len(blocked) - 4} more"
        raise FleetAllocationError(f"Insufficient free VRAM on {len(blocked)}/{len(devices)} requested GPUs:\n"
                           f"{detail}\n"
                           "Inspect nvidia-smi and free only GPUs you control, or explicitly select fewer GPUs. "
                           "No existing processes were stopped.")
    return context


def prepare_mtp_model(url, model, tags, depth, batch=None):
    """Use a derived manifest with the same base GGUF and model configuration."""
    if not depth and batch is None:
        return model
    if depth:
        info = api(url, "/api/show", {"model": model}, timeout=60)
        meta = info.get("model_info", {})
        arch = meta.get("general.architecture", "")
        heads = meta.get(f"{arch}.nextn_predict_layers", 0)
        if not isinstance(heads, (int, float)) or heads <= 0:
            raise RuntimeError(f"{model} does not advertise an embedded MTP head; use --mtp 0.")
    entry = next((m for m in tags if m.get("name") in (model, model + ":latest")), None)
    digest = (entry or {}).get("digest")
    if not digest:
        raise RuntimeError("Cannot identify base model digest for MTP alias.")
    suffix = f":{batch}" if batch is not None else ""
    key = hashlib.sha256(f"{model}:{digest}:{depth}{suffix}".encode()).hexdigest()[:20]
    label = f"mtp{depth}" + (f"-b{batch}" if batch is not None else "")
    alias = f"pushbutton/qwen4-fleet:{label}-{key}"
    if not any(m.get("name") == alias for m in tags):
        parameters = {"draft_num_predict": depth}
        if batch is not None:
            parameters["num_batch"] = batch
        result = api(url, "/api/create", {"model": alias, "from": model,
                     "parameters": parameters, "stream": False}, timeout=300)
        if result.get("status") != "success" or result.get("error"):
            raise RuntimeError(f"Could not create local tuning alias: {result}")
        print(f"Created local {label} alias {alias}; reusing model blobs.", flush=True)
    return alias


def start_worker(stack, gpu, port, model, context, logdir, ollama, threads=0, mtp=0, slots=1, batch=None, processes=None, allow_vulkan=False):
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OLLAMA_HOST=url,
               OLLAMA_VULKAN="0", GGML_VK_VISIBLE_DEVICES="-1", OLLAMA_SCHED_SPREAD="false",
               OLLAMA_CONTEXT_LENGTH=str(context), OLLAMA_NUM_PARALLEL=str(slots),
               OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_KEEP_ALIVE="-1")
    if allow_vulkan:
        # Only enabled after validating an unmasked single-NVIDIA-GPU host.
        # Do not force a CUDA UUID onto an independently enumerated Vulkan device.
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.update(OLLAMA_VULKAN="1", GGML_VK_VISIBLE_DEVICES="0")
    if threads:
        env["LLAMA_ARG_THREADS"] = str(threads)
        env["OMP_NUM_THREADS"] = str(threads)
    if model == QWEN38_NATIVE_MODEL and context > 65536:
        # Match the long-context memory estimate; never inherit a larger KV type.
        env.update(OLLAMA_FLASH_ATTENTION="1", OLLAMA_KV_CACHE_TYPE="q8_0")
    if is_qwen4(model):
        # Preserve the intended CPU/SSD input lookup only. Avoid inherited
        # expert-offload settings and select a compact KV cache by default.
        env.update(OLLAMA_FLASH_ATTENTION="1", OLLAMA_KV_CACHE_TYPE="q8_0",
                   LLAMA_ARG_OVERRIDE_TENSOR="per_layer_token_embd=CPU",
                   LLAMA_ARG_LAZY_MODE="on", LLAMA_ARG_LOAD_MODE="mmap",
                   LLAMA_ARG_N_CPU_MOE="0", LLAMA_ARG_CPU_MOE="0")
    logpath = logdir / f"ollama-{port}.log"
    print(f"Starting {gpu} at {url} (log {logpath})", flush=True)
    log = stack.enter_context(logpath.open("ab"))
    log_start = logpath.stat().st_size
    token = uuid.uuid4().hex
    env["PUSHBUTTON_FLEET_WORKER"] = token
    # Keep Ollama and its inference children in a private process group.
    # Ctrl-C is handled by the launcher, which owns orderly worker teardown.
    daemon = subprocess.Popen([ollama, "serve"], env=env, stdout=log, stderr=log,
                              start_new_session=True)
    daemon.pushbutton_worker_token = token
    stack.callback(stop_worker, daemon, token)
    if processes is not None:
        processes.append(daemon)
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
    tags = api(url, "/api/tags")["models"]
    names = {m["name"] for m in tags}
    if model not in names and model + ":latest" not in names:
        subprocess.run([ollama, "pull", model], env=env, check=True)
        tags = api(url, "/api/tags")["models"]
    require_vision = model == QWEN4_VISION_MODEL
    model = prepare_mtp_model(url, model, tags, mtp, batch)
    if require_vision:
        info = api(url, "/api/show", {"model": model}, timeout=60)
        if "vision" not in info.get("capabilities", []):
            raise RuntimeError(f"{model} did not advertise vision; refusing to launch a text-only substitute.")
    # A load-only request does not necessarily construct the inference graph.
    # Decode a token to catch scheduler assertions before opening the agent.
    try:
        probe = api(url, "/api/generate", {"model": model,
                                   "prompt": "List ten consecutive integers starting at one." if mtp else "Hi",
                                   "stream": False, "keep_alive": -1,
                                   "options": {"num_ctx": context, "num_predict": 24 if mtp else 1}}, timeout=300)
    except HTTPError as exc:
        body = exc.read(8192).decode("utf-8", errors="replace")
        try:
            detail = json.loads(body).get("error", body)
        except (ValueError, AttributeError):
            detail = body
        raise RuntimeError(f"Inference probe failed for {model} on {gpu}: "
                           f"HTTP {exc.code}: {str(detail)[:500]}. See {logpath}") from exc
    except OSError as exc:
        raise RuntimeError(f"Inference probe failed for {model} on {gpu}. See {logpath}: {exc}") from exc
    loaded = api(url, "/api/ps")["models"]
    worker = next((m for m in loaded if m["name"] in (model, model + ":latest")), None)
    try:
        residency = verify_gpu_residency(model, worker, current_runner_log(logpath, log_start))
    except RuntimeError as exc:
        raise RuntimeError(f"{model} on {gpu}: {exc} See {logpath}.") from exc
    print(f"{gpu}: {residency}; reported GPU bytes={worker.get('size_vram')}, "
          f"total bytes={worker.get('size')}", flush=True)
    actual = worker.get("context_length")
    if not isinstance(actual, int) or actual < context:
        raise RuntimeError(f"{url}/api/ps reports context_length={actual} for {model}; "
                           f"requested {context}. Check the Ollama version and available VRAM.")
    if mtp:
        fresh = current_runner_log(logpath, log_start)
        if not re.search(r"--spec-type[ =]+draft-mtp", fresh) or not re.search(r"--spec-draft-n-max[ =]+" + str(mtp) + r"\b", fresh):
            raise RuntimeError(f"MTP{mtp} was requested but runner command did not confirm it; see {logpath}. Use --mtp 0 to revert.")
        print(f"MTP{mtp} launch flags verified on {gpu}; actual acceptance requires benchmarking.", flush=True)
    if batch is not None:
        fresh = current_runner_log(logpath, log_start)
        if not re.search(r"(?:^|\s)-b\s+" + str(batch) + r"\b", fresh) or not re.search(r"(?:^|\s)-ub\s+" + str(batch) + r"\b", fresh):
            raise RuntimeError(f"Requested batch {batch} was not confirmed by runner flags. See {logpath}.")
        print(f"Prefill batch {batch} verified on {gpu}.", flush=True)
    if slots > 1:
        verify_overlap(url, model, context=context)
    return url, model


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
    # Upstream noninteractive mode can still probe elevated privileges. Block
    # PATH-based elevation during installation unless explicitly authorized.
    # This is an installer guard, not a sandbox for arbitrary upstream code.
    with tempfile.TemporaryDirectory(prefix="pushbutton-hermes-install-") as tmp:
        installer = Path(tmp) / "install.sh"
        subprocess.run(["curl", "-fsSL", "--retry", "2",
                        "https://hermes-agent.nousresearch.com/install.sh",
                        "-o", str(installer)], check=True, stdin=subprocess.DEVNULL)
        install_env = dict(os.environ)
        if install_env.get("PUSHBUTTON_ALLOW_SYSTEM_INSTALL") != "1":
            guard = Path(tmp) / "no-elevation"
            guard.mkdir(mode=0o700)
            for name in ("sudo", "doas", "pkexec", "su"):
                blocker = guard / name
                blocker.write_text("#!/bin/sh\nexit 126\n")
                blocker.chmod(0o700)
            install_env["PATH"] = str(guard) + os.pathsep + install_env.get("PATH", "")
        subprocess.run(["bash", str(installer), "--non-interactive",
                        "--skip-browser", "--skip-computer-use", "--no-gateway-service"],
                       check=True, stdin=subprocess.DEVNULL, env=install_env)
    executable = shutil.which("hermes")
    if not executable:
        raise RuntimeError("Official Hermes installer finished, but the CLI could not be found in PATH or user install directories.")
    print(f"Hermes Agent ready: {executable}", flush=True)
    return executable


# Additional operator-selected guardrails. These are intentionally conservative
# globs, not a shell parser or a substitute for OS sandboxing.
PROCESS_DENY = ["*pkill *", "*killall *", "*pkill", "*killall"]
PERSISTENT_DENY = PROCESS_DENY + [
    "*systemctl*stop*pushbutton-hermes-*", "*systemctl*restart*pushbutton-hermes-*",
    "*systemctl*disable*pushbutton-hermes-*", "*systemctl*kill*pushbutton-hermes-*",
    "*hermes*gateway stop*", "*hermes*gateway restart*", "*hermes*gateway uninstall*",
]
PERSISTENT_GUARD_PROBES = [
    "systemctl --user restart pushbutton-hermes-probe.service",
    "systemctl --user stop pushbutton-hermes-probe.service",
    "hermes gateway restart",
]


def verify_process_guard(hermes, env, persistent=False):
    """Ask the installed Hermes dry-run evaluator; never execute the commands."""
    probes = ["pkill pushbutton-probe-no-such-process", "killall pushbutton-probe-no-such-process"]
    if persistent:
        probes += PERSISTENT_GUARD_PROBES
    for command in probes:
        result = subprocess.run([hermes, "approvals", "test", "--json", "--", command],
                                env=env, capture_output=True, text=True, timeout=30)
        try:
            verdict = json.loads(result.stdout).get("verdict")
        except (ValueError, AttributeError):
            verdict = None
        if result.returncode != 3 or verdict not in ("user-deny", "hardline-deny"):
            raise RuntimeError("Installed Hermes did not confirm the requested process guard "
                               f"({command}: exit {result.returncode}, verdict {verdict}). "
                               "Update Hermes to a version with the verified approval evaluator.")
    print("Process guard verified by Hermes dry-run evaluator; no commands executed.", flush=True)


def fleet_session_home(args, stack):
    """Keep user sessions after worker shutdown; isolate disposable tests."""
    if getattr(args, "self_test", False):
        return Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="pushbutton-hermes-test-")))
    requested = getattr(args, "fleet_home", None)
    resume = getattr(args, "resume", None)
    if requested is None:
        if resume:
            raise RuntimeError("--resume requires --fleet-home pointing to a saved fleet directory.")
        root = Path(os.environ.get("PUSHBUTTON_FLEET_STATE_DIR",
                    str(Path.home() / ".local/state/pushbutton/hermes-fleets"))).expanduser()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        home = Path(tempfile.mkdtemp(prefix="session-", dir=root))
    else:
        home = Path(requested).expanduser().absolute()
        if home.is_symlink():
            raise RuntimeError("Fleet home must not be a symlink.")
        if resume and not (home / ".pushbutton-fleet").is_file():
            raise RuntimeError(f"No saved Pushbutton fleet at {home}; refusing to resume a different session.")
        home.mkdir(mode=0o700, parents=True, exist_ok=True)
    if home.stat().st_uid != os.getuid() or home.stat().st_mode & 0o077:
        raise RuntimeError(f"Fleet home must be owned by this user and private (0700): {home}")
    lock = stack.enter_context((home / ".fleet.lock").open("a"))
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"Another fleet is using session state {home}.") from exc
    marker = home / ".pushbutton-fleet"
    if not marker.is_file():
        if any(p.name != ".fleet.lock" for p in home.iterdir()):
            raise RuntimeError(f"Refusing to use an unrelated nonempty directory: {home}")
        marker.write_text("Pushbutton Hermes fleet state v1\n")
    print(f"Persistent Hermes state: {home}", flush=True)
    return home


# The bootstrap Python may not have YAML support. Hermes already ships ruamel.yaml.
# Decode in a subprocess so the selected Hermes venv and its dependencies remain
# isolated from the launcher. Reject values which cannot survive a JSON rewrite.
_YAML_TO_JSON = """
import json, sys
from ruamel.yaml import YAML

def check_keys(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError("non-string mapping key")
            check_keys(child)
    elif isinstance(value, list):
        for child in value:
            check_keys(child)

yaml = YAML(typ="safe")
yaml.allow_duplicate_keys = False
data = yaml.load(sys.stdin.read())
check_keys(data)
print(json.dumps(data, allow_nan=False))
"""


def decode_fleet_yaml(original, hermes_owner, hermes_source):
    from importlib.util import find_spec
    try:
        available = find_spec("ruamel.yaml") is not None
    except (ImportError, ValueError):
        available = False
    if available:
        python, env = sys.executable, dict(os.environ)
    else:
        from hermes_runtime_python import select_runtime
        python, env = select_runtime(hermes_source, hermes_owner, os.environ)
    try:
        result = subprocess.run([python, "-c", _YAML_TO_JSON], input=original,
                                capture_output=True, text=True, env=env, timeout=30)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Timed out parsing saved YAML configuration.") from exc
    if result.returncode:
        # Parser diagnostics may contain configuration secrets.
        raise RuntimeError("Cannot safely parse saved YAML as JSON-compatible data.")
    return json.loads(result.stdout)


def read_fleet_config(home, hermes_owner=None, hermes_source=None):
    """Read and validate saved settings without modifying fleet state."""
    path = home / "config.yaml"
    if not path.exists():
        return None, {}, "json"
    original = path.read_bytes().decode("utf-8")
    fmt = "json"
    try:
        old = json.loads(original)
    except ValueError:
        fmt = "yaml"
        owner = hermes_owner or Path(os.environ.get("HERMES_HOME", str(Path.home() / ".hermes"))).expanduser()
        source = hermes_source or Path(os.environ.get("HERMES_INSTALL_DIR", str(owner / "hermes-agent"))).expanduser()
        try:
            old = decode_fleet_yaml(original, owner, source)
        except (OSError, ValueError, RuntimeError) as exc:
            raise RuntimeError(f"Invalid or unsupported fleet YAML: {path}. "
                               f"Preserved unchanged. {exc}") from exc
    if not isinstance(old, dict):
        raise RuntimeError(f"Invalid fleet config (expected mapping): {path}")
    previous_deny = old.get("approvals", {}).get("deny", []) if isinstance(old.get("approvals"), dict) else []
    if not isinstance(previous_deny, list) or not all(isinstance(x, str) for x in previous_deny):
        raise RuntimeError(f"Invalid saved approval deny rules: {path}")
    # Also reject non-finite values accepted by Python's permissive JSON decoder.
    try:
        json.dumps(old, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise RuntimeError(f"Invalid fleet config: {path}. Preserved unchanged.") from exc
    return original, old, fmt


def write_fleet_config(home, config, hermes_owner=None, hermes_source=None):
    """Preserve unrelated settings and existing deny rules on a resumed fleet."""
    path = home / "config.yaml"
    original, old, fmt = read_fleet_config(home, hermes_owner, hermes_source)

    def merge(previous, current):
        result = dict(previous)
        for key, value in current.items():
            if isinstance(value, dict) and isinstance(previous.get(key), dict):
                result[key] = merge(previous[key], value)
            else:
                result[key] = value
        return result

    previous_deny = old.get("approvals", {}).get("deny", []) if isinstance(old.get("approvals"), dict) else []
    config = merge(old, config)
    if previous_deny:
        approvals = dict(config.get("approvals", {}))
        approvals["deny"] = list(dict.fromkeys(previous_deny + approvals.get("deny", [])))
        config["approvals"] = approvals
    if original is not None and old == config:
        return
    # Serialize before touching disk. JSON is valid YAML; retain the original
    # bytes (including comments) in a private backup with the correct suffix.
    serialized = json.dumps(config, indent=2, allow_nan=False) + "\n"
    if original is not None:
        backup = home / ("config.before-resume-" + uuid.uuid4().hex + "." + fmt)
        fd = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(original.encode("utf-8"))
    fd, tmp = tempfile.mkstemp(prefix=".config-", dir=home)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(serialized)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)



FLEET_ROLES = {
    "pushbutton-research": "Literature research and source verification. Record primary evidence.",
    "pushbutton-theory": "Hypotheses, mathematical reasoning and alternative explanations.",
    "pushbutton-coder": "Implementation, tests and reproducible research software.",
    "pushbutton-experiments": "Experimental design, execution, metrics and raw results.",
    "pushbutton-reviewer": "Independent criticism and acceptance review.",
    "pushbutton-data": "Data preparation, instrumentation, provenance and quantitative analysis.",
    "pushbutton-replication": "Independent replication and robustness experiments.",
}


def fleet_env(home, owner, source, coder_url=None):
    env = dict(os.environ, HERMES_HOME=str(home), HERMES_KANBAN_HOME=str(home),
               OPENAI_API_KEY="pushbutton-local",
               PUSHBUTTON_HERMES_OWNER_HOME=str(owner),
               PUSHBUTTON_HERMES_INSTALL_DIR=str(source))
    # Do not inherit a board/worker/profile pin from an unrelated session.
    for name in list(env):
        if name.startswith("HERMES_KANBAN_") and name != "HERMES_KANBAN_HOME":
            env.pop(name)
    env.pop("HERMES_PROFILE", None)
    if coder_url:
        env["OPENAI_BASE_URL"] = coder_url
    env["PATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), env.get("PATH", "")])
    return env


def refresh_managed_kanban_notifications(hermes, home, owner, source, env):
    """Migrate local director wakes using native subscription commands only.

    Existing notifications retain their event cursors and routing identity.
    An explicit auto-subscribe opt-in preserves the user's wake preferences.
    Never delete admissions, stop the gateway, or modify the board directly.
    """
    _, saved, _ = read_fleet_config(home, owner, source)
    kanban = saved.get("kanban", {})
    if not isinstance(kanban, dict):
        raise RuntimeError("Invalid saved Kanban config; expected a mapping.")
    enabled = kanban.get("auto_subscribe_on_create", False)
    if type(enabled) is not bool:
        raise RuntimeError("Invalid Kanban auto_subscribe_on_create; expected a boolean.")
    if enabled:
        return True
    if "auto_subscribe_on_create" not in kanban:
        write_fleet_config(home, {"kanban": {"auto_subscribe_on_create": False}}, owner, source)

    def command(*args):
        return subprocess.run([hermes, "kanban", *args], env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, check=True, timeout=30).stdout

    def subscriptions():
        rows = json.loads(command("notify-list", "--json"))
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError("Unexpected native subscription list.")
        return rows

    def target(row):
        return (row.get("platform") == "local"
                and isinstance(row.get("chat_id"), str)
                and row["chat_id"].startswith("local-")
                and row.get("notifier_profile") == "default"
                and row.get("chat_type") == "dm"
                and not row.get("thread_id")
                and row.get("delivery_mode") in ("notify+wake", "wake"))

    converted = 0
    try:
        for row in subscriptions():
            if not target(row):
                continue
            args = ["notify-subscribe", row["task_id"], "--platform", "local",
                    "--chat-id", row["chat_id"], "--notifier-profile", "default",
                    "--delivery-mode", "notify"]
            for key in ("user_id", "user_id_alt"):
                if row.get(key):
                    args.extend(("--" + key.replace("_", "-"), str(row[key])))
            command(*args)
            converted += 1
        remaining = sum(target(row) for row in subscriptions())
        print(f"Kanban director notifications: {converted} converted, {remaining} wakes remaining.",
              flush=True)
        return remaining == 0
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        # Older Hermes or a concurrent board change must not prevent attachment.
        print(f"Kanban notification migration incomplete ({converted} converted): {exc}",
              file=sys.stderr, flush=True)
        return False


def setup_kanban_team(hermes, home, config, env, owner, source, coding_slots):
    """Use the existing fleet root as the director and the native shared board."""
    def command(*args):
        subprocess.run([hermes, *args], env=env, stdin=subprocess.DEVNULL,
                       check=True, timeout=180)

    limit = max(1, min(8, coding_slots - 1))
    _, saved, _ = read_fleet_config(home, owner, source)
    previous = saved.get("kanban", {})
    if not isinstance(previous, dict):
        raise RuntimeError("Invalid saved Kanban config; expected a mapping.")
    # Reuse live worker limits (including max_spawn=0 pause) on restart.
    # Clamp only when physical capacity shrinks, not when increasing it.
    def cap_value(key, fallback, lower):
        value = previous.get(key, fallback)
        if type(value) is not int or value < lower:
            raise RuntimeError(f"Invalid Kanban {key}: {value!r}")
        return min(value, limit)
    cap = cap_value("max_in_progress", min(6, limit), 1)
    spawn = min(cap, cap_value("max_spawn", cap, 0))
    kanban = {"dispatch_in_gateway": True, "auto_decompose": True,
              "orchestrator_profile": "default", "default_assignee": "pushbutton-coder",
              "max_in_progress": cap, "max_in_progress_per_profile": 1,
              "max_spawn": spawn, "reconcile_orphans": True}
    if "default_workdir" not in previous:
        kanban["default_workdir"] = str(Path.cwd())
    # A background board supervisor consumes durable events, not a foreground turn per card.
    # Preserve explicit existing subscription preferences.
    kanban["auto_subscribe_on_create"] = previous.get("auto_subscribe_on_create", False)
    write_fleet_config(home, {"kanban": kanban}, owner, source)
    for role, description in FLEET_ROLES.items():
        path = home / "profiles" / role
        if not path.is_dir():
            command("profile", "create", role, "--description", description, "--no-alias")
        if not path.is_dir() or path.is_symlink():
            raise RuntimeError(f"Native Hermes did not create a local profile at {path}")
        # Refresh only fleet-owned settings; preserve user memory, skills and persona.
        worker_model = dict(config.get("model", {}))
        if "base_url" in config.get("delegation", {}):
            worker_model["base_url"] = config["delegation"]["base_url"]
        worker_config = dict(config, model=worker_model,
                             kanban={"dispatch_in_gateway": False, "auto_subscribe_on_create": False})
        write_fleet_config(path, worker_config, owner, source)
        soul = path / "SOUL.md"
        if not soul.exists() or not soul.stat().st_size:
            soul.write_text(description + "\nUse durable Kanban tasks and preserve evidence on disk.\n")
    command("tools", "enable", "kanban")
    command("kanban", "init")
    refresh_managed_kanban_notifications(hermes, home, owner, source, env)
    # Keep existing persona intact. Make the durable-task contract explicit.
    instruction = home / "SOUL.md"
    marker = "<!-- pushbutton-persistent-research -->"
    current = instruction.read_text() if instruction.exists() else ""
    if marker not in current:
        with instruction.open("a") as stream:
            stream.write("\n\n" + marker + "\n"
                         "For autonomous research, use durable Kanban cards with acceptance criteria, "
                         "dependencies and on-disk checkpoints before launching long work. "
                         "Do not stop, restart or replace your gateway, model router, GPU workers "
                         "or their supervisor. Report infrastructure changes for operator action. "
                         "Start long-running downloads and experiments as separately supervised "
                         "jobs with logs and durable job IDs; do not rely on the life of a chat turn. "
                         "Inspect existing job state before restarting or retrying work. "
                         "On task completion generate evidence-driven follow-up cards as appropriate. "
                         "Use fresh workers rather than indefinitely extending one conversation.\n")
    director_marker = "<!-- pushbutton-interactive-director-v1 -->"
    current = instruction.read_text() if instruction.exists() else ""
    if director_marker not in current:
        with instruction.open("a") as stream:
            stream.write("\n" + director_marker + "\n"
                         "Treat ordinary user prose as the source of research objectives and updates. "
                         "For sustained work, persist explicit objectives as root Kanban tasks with "
                         "acceptance criteria and delegate independent work. Do not set a foreground "
                         "goal loop just to keep working: the detached board supervisor reviews progress "
                         "and follow-ups. Respond promptly to human questions and corrections. "
                         "Record changed constraints on affected cards before returning. "
                         "Consult the latest local research digest under $HERMES_HOME/research-share "
                         "using its LATEST pointer; if configured, consult LATEST_META for peer evidence. "
                         "Do not automatically retry a side-effectful failed human instruction; "
                         "reconcile its recorded outcome first.\n")
    elastic_marker = "<!-- pushbutton-elastic-research -->"
    if elastic_marker not in current:
        with instruction.open("a") as stream:
            stream.write("\n" + elastic_marker + "\n"
                         "To resize research capacity without restarting infrastructure, use "
                         "hermes-local --ollama-fleet --fleet-home \"$HERMES_HOME\" --workers N. "
                         "Zero pauses dispatch and releases excess coding GPU memory after inference drains; "
                         "the manager and approval replicas remain loaded. Restoring workers may require "
                         "waiting for other GPU jobs to finish. Never kill other jobs to reclaim GPUs.\n")
    print(f"Native Kanban: default director + {len(FLEET_ROLES)} specialists; "
          f"up to {cap} concurrent dispatched tasks.", flush=True)


def systemd_quote(value):
    """Quote one unit-file argument, escaping systemd specifiers (not shell syntax)."""
    value = str(value)
    if any(c in value for c in ("\n", "\r", "\0")):
        raise RuntimeError("Newline/NUL in persistent service configuration.")
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%") + '"'


def persistent_home(args):
    if args.fleet_home is not None:
        return args.fleet_home.expanduser().absolute()
    root = Path(os.environ.get("PUSHBUTTON_FLEET_STATE_DIR",
                               str(Path.home() / ".local/state/pushbutton/hermes-fleets"))).expanduser()
    return (root / "persistent").absolute()


def service_arguments(argv, home):
    """Remove frontend-only switches; preserve actual fleet configuration."""
    result = []
    skip = False
    for arg in argv:
        if skip:
            skip = False
            continue
        if arg in ("--fleet-home", "--resume"):
            skip = True
            continue
        if arg.startswith(("--fleet-home=", "--resume=")) or arg in ("--persistent", "--tui", "--attach"):
            continue
        result.append(arg)
    return result + ["--fleet-home", str(home), "--fleet-service"]


def persistent_unit(home, argv, cwd, environ):
    # Only operational settings are persisted, never arbitrary inherited credentials.
    keys = ("PATH", "CUDA_VISIBLE_DEVICES", "OLLAMA_MODELS", "OLLAMA_FLEET_INSTALL_DIR",
            "OLLAMA_LOCAL_CUDA_ROOT", "OLLAMA_BUILD_JOBS", "CLAUDE_LOCAL_STATE",
            "CLAUDE_LOCAL_CACHE", "HERMES_HOME", "HERMES_INSTALL_DIR", "PUSHBUTTON_FLEET_STATE_DIR",
            "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "LD_LIBRARY_PATH")
    # WorkingDirectory is a single path directive, not an ExecStart argument.
    # systemd treats quotes literally here and rejects a quoted absolute path.
    working_dir = str(cwd)
    if (not Path(working_dir).is_absolute() or working_dir != working_dir.rstrip()
            or working_dir.endswith("\\") or any(c in working_dir for c in ("\n", "\r", "\0"))):
        raise RuntimeError("Unsupported systemd working directory path.")
    working_dir = working_dir.replace("%", "%%")
    log_path = str(home / "fleet-service.log")
    if not Path(log_path).is_absolute() or any(ch in log_path for ch in ("\n", "\r", "\0")):
        raise RuntimeError("Unsupported persistent service log path.")
    log_path = log_path.replace("%", "%%")
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), *service_arguments(argv, home)]
    lines = ["[Unit]", "Description=Pushbutton persistent Hermes GPU fleet",
             "StartLimitIntervalSec=300", "StartLimitBurst=5", "[Service]", "Type=simple",
             "WorkingDirectory=" + working_dir,
             # ':' disables systemd's $VAR expansion; no shell is involved.
             "ExecStart=:" + " ".join(systemd_quote(a) for a in cmd),
             "Restart=on-failure", "RestartPreventExitStatus=78", "RestartSec=15s", "TimeoutStopSec=120s",
             "KillMode=control-group", "UMask=0077",
             "StandardOutput=append:" + log_path, "StandardError=inherit"]
    lines.extend("Environment=" + systemd_quote(k + "=" + environ[k])
                 for k in keys if k in environ)
    return "\n".join(lines + ["[Install]", "WantedBy=default.target", ""])


def own_systemd_runtime():
    """Only use the canonical, private runtime directory of this Unix user."""
    runtime = Path("/run/user") / str(os.getuid())
    try:
        info = runtime.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            return None
        sockets = []
        for name in ("bus", "systemd/private"):
            candidate = runtime / name
            try:
                meta = candidate.lstat()
                if stat.S_ISSOCK(meta.st_mode) and meta.st_uid == os.getuid():
                    sockets.append(name)
            except OSError:
                pass
        return (runtime, "bus" in sockets) if sockets else None
    except OSError:
        return None


def ensure_user_systemd():
    """Recover user-manager connectivity in SSH/tmux without starting privileged services."""
    if not shutil.which("systemctl"):
        raise RuntimeError("--persistent requires Linux systemd --user.")

    def probe(env):
        try:
            return subprocess.run(["systemctl", "--user", "show-environment"],
                                  env=env, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, str(exc)

    def outcome(result):
        if isinstance(result, tuple):
            return False, result[1]
        return result.returncode == 0, (result.stderr.strip() or result.stdout.strip())

    original = dict(os.environ)
    ok, detail = outcome(probe(original))
    if ok:
        return
    runtime = own_systemd_runtime()
    if runtime is not None:
        directory, has_bus = runtime
        fixed = dict(original, XDG_RUNTIME_DIR=str(directory))
        fixed.pop("DBUS_SESSION_BUS_ADDRESS", None)
        if has_bus:
            fixed["DBUS_SESSION_BUS_ADDRESS"] = "unix:path=" + str(directory / "bus")
        ok, retry_detail = outcome(probe(fixed))
        if ok:
            # Carry the verified environment through subsequent systemctl calls,
            # diagnostics and the interactive frontend, not into persisted units.
            for key in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"):
                if key in fixed:
                    os.environ[key] = fixed[key]
                else:
                    os.environ.pop(key, None)
            print(f"Recovered systemd user manager via {directory}.", flush=True)
            return
        detail = retry_detail or detail
    raise RuntimeError("Cannot reach systemd user manager: " + (detail or "no diagnostic returned")
                       + f"\nExpected runtime directory: /run/user/{os.getuid()}"
                       + "\nNo administrative access is needed or attempted. If user services are unavailable, run without --persistent inside your authorized allocation."
                       + "\nThen reconnect via SSH or retry the launcher. "
                       "If this host does not provide systemd user services, ask its administrator. "
                       "No fleet was started or stopped.")


def set_live_workers(args):
    """Adjust native hot-reloaded Kanban limits without restarting processes."""
    home = persistent_home(args)
    if home.is_symlink() or not (home / ".pushbutton-fleet").is_file():
        raise RuntimeError(f"Not a saved fleet: {home}")
    if home.stat().st_uid != os.getuid() or home.stat().st_mode & 0o077:
        raise RuntimeError(f"Fleet home must be private and owned by this user: {home}")
    ensure_user_systemd()
    unit = "pushbutton-hermes-" + hashlib.sha256(str(home).encode()).hexdigest()[:16] + ".service"
    status = subprocess.run(["systemctl", "--user", "show", unit,
                             "--property=MainPID,ActiveState"], capture_output=True,
                            text=True, timeout=15, check=True)
    state = dict(line.split("=", 1) for line in status.stdout.splitlines() if "=" in line)
    try:
        data = json.loads((home / ".fleet-ready").read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError("Persistent fleet not ready; start it before adjusting workers.") from exc
    if state.get("ActiveState") != "active" or str(data.get("pid")) != state.get("MainPID"):
        raise RuntimeError("Persistent fleet not ready; start it before adjusting workers.")
    limit = data.get("worker_limit")
    if type(limit) is not int or not 1 <= limit <= 8 or not data.get("elastic_workers"):
        raise RuntimeError("Restart the fleet once with the updated launcher to enable GPU-releasing worker control.")
    n = args.workers
    if not 0 <= n <= limit:
        raise RuntimeError(f"This fleet supports 0–{limit} concurrent dispatched workers.")
    settings = {"max_spawn": n}
    if n:
        settings["max_in_progress"] = n
    # The native gateway re-reads these settings on every dispatch tick.
    write_fleet_config(home, {"kanban": settings}, Path(data["owner"]), Path(data["source"]))
    print("Dispatch paused; excess inference replicas drain and release VRAM." if not n else
          f"Worker target set to {n}; excess replicas drain and release VRAM, or retired replicas reload. "
          "The supervisor applies this asynchronously. A GPU must be available before it can reload.",
          flush=True)
    return 0


def frontend_stdin(stack):
    """Recover the controlling terminal when curl | bash consumes stdin."""
    if sys.stdin.isatty():
        return None
    try:
        return stack.enter_context(open("/dev/tty", "rb", buffering=0))
    except OSError:
        return None  # genuinely headless callers retain their inherited stdin


def attach_persistent_frontend(launch, env):
    """Attach only the frontend; never stop the separately supervised fleet."""
    with ExitStack() as stack:
        tty = frontend_stdin(stack)
        if tty is None and not sys.stdin.isatty() and "--tui" in launch:
            raise RuntimeError("No controlling terminal for Hermes TUI. "
                               "Fleet remains running; rerun hermes-local directly from a terminal (SSH: ssh -t).")
        return subprocess.call(launch, env=env, stdin=tty)


def persistent_service_failure(unit, reason, home=None):
    """Show local service diagnostics without requiring another command."""
    blocks = [reason, f"Service: {unit}"]
    commands = [["systemctl", "--user", "status", unit, "--no-pager", "--full", "--lines=0"]]
    log_path = home / "fleet-service.log" if home is not None else None
    if log_path is not None and log_path.is_file() and not log_path.is_symlink():
        try:
            with log_path.open("rb") as stream:
                stream.seek(max(0, log_path.stat().st_size - 65536))
                tail = stream.read().decode("utf-8", errors="replace").strip()
            if tail:
                blocks.append("User-owned service log (tail):\n" + tail)
        except OSError as exc:
            blocks.append(f"Could not read local service log: {exc}")
    else:
        # Compatibility with an older service created before file logging.
        commands.append(["journalctl", "--user", "-u", unit, "-n", "50", "--no-pager"])
    for cmd in commands:
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            detail = (result.stdout + "\n" + result.stderr).strip()
            if detail:
                blocks.append(detail)
        except (OSError, subprocess.TimeoutExpired) as exc:
            blocks.append(f"Could not collect {cmd[0]} diagnostics: {exc}")
    blocks.append(f"Full user-owned log: {log_path}" if log_path is not None else
                  f"Legacy journal log (if accessible): journalctl --user -u {unit} --no-pager")
    return RuntimeError("\n".join(blocks))


def systemd_service_state(ctl, unit, home=None):
    result = ctl("show", unit, "--property=MainPID,ActiveState,SubState,Result", check=False)
    if result.returncode:
        raise persistent_service_failure(unit, "Could not inspect persistent fleet state: "
                                         + (result.stderr.strip() or result.stdout.strip()), home)
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


def refresh_managed_operator_defaults(home, owner, source):
    """Use native interruption by default, without altering an explicit operator choice.

    Only the interactive fleet root is affected. Existing gateways may cache
    settings; this is not a live queue migration or an interruption request.
    """
    _, config, _ = read_fleet_config(home, owner, source)
    display = config.get("display", {})
    if not isinstance(display, dict):
        raise RuntimeError(f"Invalid display configuration in {home / 'config.yaml'}; preserved unchanged.")
    defaults = {"busy_input_mode": "interrupt", "busy_ack_enabled": True}
    missing = {key: value for key, value in defaults.items() if key not in display}
    if missing:
        write_fleet_config(home, {"display": missing}, owner, source)
        print("Installed native operator-input defaults in saved fleet configuration; "
              "running gateway and queued instructions were not modified.", flush=True)


def refresh_managed_goal_budget(home, owner, source):
    """Apply the standing-goal default even when attaching to an older service.

    Do not touch the native session store or replace an existing goal.
    """
    profiles = home / "profiles"
    managed = [home]
    if profiles.is_dir() and not profiles.is_symlink():
        for role in FLEET_ROLES:
            profile = profiles / role
            if profile.is_dir() and not profile.is_symlink():
                managed.append(profile)
    changed = 0
    for directory in managed:
        path = directory / "config.yaml"
        if not path.is_file() or path.is_symlink():
            continue
        _, config, _ = read_fleet_config(directory, owner, source)
        goals = config.get("goals", {})
        if not isinstance(goals, dict):
            raise RuntimeError(f"Invalid goals configuration in {path}; preserved unchanged.")
        if goals.get("max_turns") != 1_000_000:
            write_fleet_config(directory, {"goals": {"max_turns": 1_000_000}}, owner, source)
            changed += 1
    if changed:
        print(f"Updated standing-goal budget to 1000000 in {changed} saved fleet configuration(s). "
              "Existing goal counters and running gateway state were not modified.", flush=True)


def saved_service_models(content, home):
    """Identify model tags in our generated service, including the legacy default."""
    commands = [line[len("ExecStart=:"):] for line in content.splitlines()
                if line.startswith("ExecStart=:")]
    if len(commands) != 1:
        raise RuntimeError("Cannot identify the managed fleet command; service left unchanged.")
    try:
        command = [part.replace("%%", "%") for part in shlex.split(commands[0])]
        if (len(command) < 4 or command[1] != "-u"
                or Path(command[2]).name != "hermes_ollama_fleet.py"):
            raise ValueError("not a managed fleet command")
        saved = fleet_argument_parser().parse_args(command[3:])
        if not saved.fleet_service or saved.fleet_home != home:
            raise ValueError("wrong fleet home or mode")
    except (ValueError, SystemExit) as exc:
        raise RuntimeError("Cannot interpret the managed fleet command; service left unchanged.") from exc
    model = resolve_fleet_model(saved.model or "qwen4")
    return model, resolve_fleet_model(saved.approval_model or model)


def launch_persistent(args, argv):
    """Start a boot-enabled user service, then attach a disposable frontend."""
    if os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOBID"):
        raise RuntimeError("A systemd user service can outlive or escape a Slurm GPU allocation. "
                           "Run without --persistent inside the allocated job; reuse --fleet-home to preserve sessions. "
                           "Do not launch fleet processes outside your scheduler allocation.")
    ensure_user_systemd()
    def ctl(*parts, check=True, timeout=60):
        result = subprocess.run(["systemctl", "--user", *parts], check=False,
                                capture_output=True, text=True, timeout=timeout)
        if check and result.returncode:
            detail = result.stderr.strip() or result.stdout.strip() or "No diagnostic returned."
            raise RuntimeError(f"systemctl --user {' '.join(parts)} failed "
                               f"(exit {result.returncode}): {detail}")
        return result

    home = persistent_home(args)
    if args.resume and not (home / ".pushbutton-fleet").is_file():
        raise RuntimeError(f"No saved fleet at {home}; cannot resume.")
    if home.is_symlink():
        raise RuntimeError("Fleet home must not be a symlink.")
    # Validate/create the same state directory, without holding the lock across service startup.
    if not (home / ".pushbutton-fleet").is_file():
        from types import SimpleNamespace
        with ExitStack() as stack:
            fleet_session_home(SimpleNamespace(fleet_home=home), stack)
    if home.stat().st_uid != os.getuid() or home.stat().st_mode & 0o077:
        raise RuntimeError(f"Fleet home must be owned by this user and private (0700): {home}")

    unit = "pushbutton-hermes-" + hashlib.sha256(str(home).encode()).hexdigest()[:16] + ".service"
    unit_dir = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "systemd/user"
    unit_dir.mkdir(parents=True, exist_ok=True)
    path = unit_dir / unit
    attach_only = getattr(args, "attach", False)
    if path.is_symlink():
        raise RuntimeError(f"Refusing symlinked service unit: {path}")
    state = systemd_service_state(ctl, unit, home)
    running = state.get("ActiveState") in ("active", "activating", "reloading")
    if state.get("ActiveState") == "deactivating":
        raise RuntimeError(f"Fleet is stopping: {unit}. Wait for it to stop before launching.")
    requested = None
    if running:
        if not path.is_file() or path.stat().st_uid != os.getuid():
            raise RuntimeError(f"Running fleet has no user-owned managed unit file: {path}")
        existing = path.read_text()
        if not attach_only:
            requested = persistent_unit(home, argv, Path.cwd(), os.environ)
            if getattr(args, "explicit_model", False):
                previous_models = saved_service_models(existing, home)
                next_models = (args.model, args.approval_model)
                if previous_models != next_models:
                    old_dirs = [line[len("WorkingDirectory="):].replace("%%", "%")
                                for line in existing.splitlines()
                                if line.startswith("WorkingDirectory=")]
                    if len(old_dirs) != 1 or not Path(old_dirs[0]).is_absolute() or not Path(old_dirs[0]).is_dir():
                        raise RuntimeError("Existing fleet working directory is unavailable; service left unchanged.")
                    requested = persistent_unit(home, argv, Path(old_dirs[0]), os.environ)
                    print(f"Switching persistent fleet models: {previous_models} -> {next_models}. "
                          "Restarting only this user service; saved fleet state is retained. "
                          "In-service jobs may be interrupted.", flush=True)
                    ctl("stop", unit, timeout=180)
                    stopped = systemd_service_state(ctl, unit, home)
                    if stopped.get("ActiveState") != "inactive" or stopped.get("MainPID") != "0":
                        raise RuntimeError("Existing fleet did not stop cleanly; refusing to replace its unit.")
                    running = False
            if running and existing != requested:
                print("Existing persistent fleet has different startup settings; "
                      "attaching without applying changes. Stop the service before "
                      "reconfiguring non-model settings or upgrading its supervisor.", file=sys.stderr, flush=True)
        if running:
            attach_only = True
            print(f"Attaching to existing persistent fleet: {unit}", flush=True)
    elif attach_only:
        raise RuntimeError(f"No running persistent fleet at {home}; launch it normally first.")
    log_path = home / "fleet-service.log"
    if not attach_only:
        fd = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
                raise RuntimeError(f"Unsafe service log: {log_path}")
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
    content = None if attach_only else (requested or persistent_unit(home, argv, Path.cwd(), os.environ))
    if not attach_only and (not path.exists() or path.read_text() != content):
        fd, tmp = tempfile.mkstemp(prefix=".pushbutton-unit-", dir=unit_dir)
        try:
            with os.fdopen(fd, "w") as stream:
                stream.write(content)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    if not attach_only:
        ctl("daemon-reload")
        # A deliberate relaunch after a failed start should not inherit the old
        # restart-rate counter. Never reset or restart a healthy running service.
        state = systemd_service_state(ctl, unit, home)
        if state.get("ActiveState") == "failed":
            ctl("reset-failed", unit)
        try:
            ctl("enable", "--now", unit)
        except RuntimeError as exc:
            raise persistent_service_failure(unit, str(exc), home) from exc
    print(f"Persistent fleet: {home}\nService: {unit}\n"
          f"Logs: {log_path}\n"
          f"Stop: systemctl --user disable --now {unit}\n"
          "Logout/reboot survival depends on the host user-service policy; no administrative changes are attempted.", flush=True)

    # A PID-tagged ready record is produced only after native gateway discovery.
    ready = home / ".fleet-ready"
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        fields = systemd_service_state(ctl, unit, home)
        if fields.get("ActiveState") in ("failed", "inactive"):
            raise persistent_service_failure(unit, "Fleet service stopped "
                                             f"(state={fields.get('ActiveState')}, "
                                             f"substate={fields.get('SubState')}, "
                                             f"result={fields.get('Result')}).", home)
        try:
            data = json.loads(ready.read_text())
            if fields.get("ActiveState") == "active" and str(data["pid"]) == fields.get("MainPID"):
                break
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(2)
    else:
        raise persistent_service_failure(unit, "Fleet not ready (service left running).", home)
    owner = Path(data["owner"])
    source = Path(data["source"])
    refresh_managed_goal_budget(home, owner, source)
    refresh_managed_operator_defaults(home, owner, source)
    env = fleet_env(home, owner, source, data["coder_url"])
    refresh_managed_kanban_notifications(data["hermes"], home, owner, source, env)
    launch = [data["hermes"]] + (["--tui"] if args.tui else [])
    if args.resume:
        launch += ["--resume", args.resume]
    print("Gateway ready. Exiting this frontend will not stop the fleet.", flush=True)
    return attach_persistent_frontend(launch, env)


class ManagedFleetWorker:
    """A restartable, independently owned Ollama replica."""
    def __init__(self, worker_args, tuning):
        self.worker_args = worker_args
        self.tuning = tuning
        self.scope = ExitStack()
        self.process = None
        self.url = None
        self.alias = None
        self.retry_at = 0
        self.retiring = False

    def close(self):
        process = self.process
        self.scope.close()
        if process is not None:
            token = getattr(process, "pushbutton_worker_token", None)
            if isinstance(token, str) and (process.poll() is None or owned_worker_group(process.pid, token)):
                # Retry only the process group whose unique marker we own.
                stop_worker(process, token)
                if process.poll() is None or owned_worker_group(process.pid, token):
                    raise RuntimeError(f"Owned replica {self.url} has not stopped; VRAM release is unconfirmed.")
        self.process = None

    def start(self):
        processes = []
        scope = ExitStack()
        try:
            url, alias = start_worker(scope, *self.worker_args, **self.tuning, processes=processes)
            if len(processes) != 1:
                raise RuntimeError("Worker did not register exactly one owned daemon.")
            if self.alias is not None and (url, alias) != (self.url, self.alias):
                raise RuntimeError("Recovered worker model/endpoint changed; refusing inconsistent inference.")
        except BaseException:
            scope.close()
            raise
        self.scope = scope
        self.process = processes[0]
        self.url, self.alias = url, alias
        return url, alias

    def retire_if_idle(self, pool):
        """No new admissions after this point; never kill an admitted request."""
        pool.set_available(self.url, False)
        if not self.retiring:
            self.retiring = True
            print(f"Draining replica {self.url} before releasing its GPU.", flush=True)
        if self.process is not None and pool.inflight(self.url) == 0 and time.monotonic() >= self.retry_at:
            try:
                self.close()
            except (OSError, RuntimeError) as exc:
                self.retry_at = time.monotonic() + 30
                print(f"Replica retirement incomplete: {exc}; retry in 30 seconds.", file=sys.stderr, flush=True)
            else:
                self.retry_at = 0
                print(f"Retired replica {self.url}; its owned Ollama processes have stopped.", flush=True)

    def restore_preflight(self):
        """Recheck the retired GPU: another job may now legitimately own its memory."""
        if not self.worker_args:
            return  # injectable test worker
        gpu, port, model, context, _, _, _, mtp, slots = self.worker_args
        check_ports(port, 1)
        if model == QWEN4_FLEET_DEFAULT:
            memory = gpu_memory_inventory()
            if gpu not in memory:
                raise RuntimeError(f"GPU {gpu} is no longer visible.")
            need = estimated_qwen4_vram(context, mtp, slots)
            if memory[gpu][1] < need:
                raise RuntimeError(f"GPU {gpu} has {memory[gpu][1]} MiB free; "
                                   f"restoring the saved context requires approximately {need} MiB. "
                                   "No other process will be stopped.")

    def recover_if_needed(self, pool):
        if self.process is not None and self.process.poll() is None:
            if self.retiring:
                pool.set_available(self.url, True)
                self.retiring = False
            return
        pool.set_available(self.url, False)
        if time.monotonic() < self.retry_at:
            return
        print(f"Restarting only failed Ollama replica {self.url}; healthy peers remain available.", flush=True)
        try:
            self.close()
            self.restore_preflight()
            self.start()
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            self.retry_at = time.monotonic() + 30
            print(f"Replica recovery failed at {self.url}: {exc}; retry in 30 seconds.", file=sys.stderr, flush=True)
        else:
            self.retiring = False
            pool.set_available(self.url, True)
            print(f"Replica restored: {self.url}", flush=True)


def desired_worker_count(home, owner, source, limit):
    """Read the same native live concurrency settings used by the dispatcher."""
    _, config, _ = read_fleet_config(home, owner, source)
    kanban = config.get("kanban", {})
    if not isinstance(kanban, dict):
        raise RuntimeError("Invalid Kanban config; retaining previous GPU target.")
    running = kanban.get("max_in_progress", min(6, limit))
    spawn = kanban.get("max_spawn", running)
    if type(running) is not int or running < 1 or type(spawn) is not int or spawn < 0:
        raise RuntimeError("Invalid Kanban concurrency; retaining previous GPU target.")
    return min(limit, running, spawn)


def reconcile_elastic_workers(workers, pool, coding_slots, desired):
    """Keep one coding/manager replica plus N research replicas, and approvals."""
    keep = retained_gpu_count(coding_slots, desired)
    # First remove every surplus replica from routing, even if an earlier
    # replica is still draining. No new inference will extend the drain.
    for worker in workers[keep:coding_slots]:
        pool.set_available(worker.url, False)
    for worker in workers[keep:coding_slots]:
        worker.retire_if_idle(pool)
    # Separate approval replica is always retained. In shared mode the
    # first coding replica also hosts approvals.
    for worker in list(workers[:keep]) + list(workers[coding_slots:]):
        worker.recover_if_needed(pool)


def provision_background_supervisor(home, config, env, owner, source, pool):
    """Use Hermes' native cron store before gateway ownership begins."""
    if not pool.reserve_director:
        print("Detached supervisor not provisioned automatically: no independent coding lane.", flush=True)
        return
    _, saved, _ = read_fleet_config(home, owner, source)
    workspace = Path(saved.get("kanban", {}).get("default_workdir", str(Path.cwd()))).expanduser().resolve()
    if not workspace.is_dir() or workspace in (Path.home(), Path("/")):
        print("Detached supervisor not provisioned: select a specific project workspace.", flush=True)
        return
    if saved.get("kanban", {}).get("auto_subscribe_on_create") is True:
        print("Explicit Kanban wake subscription preference preserved; review potential duplicate work.", flush=True)
    from hermes_runtime_python import select_runtime
    python, launch_env = select_runtime(source, owner, env)
    script = Path(__file__).with_name("hermes_background_supervisor.py")
    result = subprocess.run([python, str(script), "--workspace", str(workspace),
                             "--model", config["model"]["default"],
                             "--base-url", config["delegation"]["base_url"]],
                            env=launch_env, stdin=subprocess.DEVNULL, capture_output=True,
                            text=True, timeout=60, check=True)
    print("Native detached supervisor: " + result.stdout.strip(), flush=True)


def start_research_snapshots(stack, home, owner, source):
    """Keep evidence export independent of model health and the gateway queue."""
    from hermes_research_share import snapshot, publish
    from hermes_operator_audit import save_audit
    import sqlite3
    _, saved, _ = read_fleet_config(home, owner, source)
    workspace = Path(saved.get("kanban", {}).get("default_workdir", str(Path.cwd()))).expanduser().resolve()
    evidence_enabled = workspace.is_dir() and workspace not in (Path.home(), Path("/"))
    if not evidence_enabled:
        print("Research snapshots skipped: choose a specific project workspace.", flush=True)
    storage = home / "research-share"
    stop_event = threading.Event()
    def run():
        next_snapshot = 0
        while not stop_event.is_set():
            try:
                pending = save_audit(home)
                if pending:
                    print(f"Operator audit: {pending} unresolved or unsuccessful admissions; see private operator-audit/CURRENT.json.", flush=True)
            except (OSError, ValueError, RuntimeError, sqlite3.Error, TypeError) as exc:
                print(f"Operator audit unavailable; will retry: {exc}", file=sys.stderr, flush=True)
            if not evidence_enabled or time.monotonic() < next_snapshot:
                stop_event.wait(30)
                continue
            next_snapshot = time.monotonic() + 900
            try:
                directory = snapshot(workspace, storage)
                print("Saved local research digest: " + str(directory), flush=True)
                # Peer sharing is opt-in because research artifacts can be private.
                path = home / "research-share-config.json"
                if path.is_file() and not path.is_symlink():
                    options = json.loads(path.read_text())
                    if options.get("shared"):
                        import socket as _socket
                        identity = options.get("identity", _socket.gethostname() + "-" + hashlib.sha256(str(home).encode()).hexdigest()[:8])
                        meta = publish(storage, Path(options["shared"]).expanduser().resolve(), identity)
                        print("Saved peer meta-summary: " + str(meta), flush=True)
            except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
                print(f"Research snapshot failed; will retry: {exc}", file=sys.stderr, flush=True)
            stop_event.wait(30)
    thread = threading.Thread(target=run, name="pushbutton-research-snapshots", daemon=True)
    thread.start()
    stack.callback(stop_event.set)


def serve_persistent(args, stack, hermes, home, config, env, owner, source, coder_url, workers, pool, coding_slots):
    """Keep model workers and exactly one native gateway under service ownership."""
    setup_kanban_team(hermes, home, config, env, owner, source, coding_slots)
    try:
        provision_background_supervisor(home, config, env, owner, source, pool)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        # Existing task execution and the user's control surface should remain
        # available even when native cron provisioning needs intervention.
        print(f"Detached supervisor provisioning failed (not active by default): {exc}",
              file=sys.stderr, flush=True)
    start_research_snapshots(stack, home, owner, source)
    ready = home / ".fleet-ready"
    def clear_ready():
        ready.unlink(missing_ok=True)
    stack.callback(clear_ready)
    clear_ready()
    gateway_scope = ExitStack()
    stack.callback(gateway_scope.close)

    limit = max(1, min(8, coding_slots - 1))
    desired = desired_worker_count(home, owner, source, limit)
    last_config_error = None

    def recover_workers():
        nonlocal desired, last_config_error
        try:
            desired = desired_worker_count(home, owner, source, limit)
            last_config_error = None
        except (OSError, RuntimeError, ValueError) as exc:
            if str(exc) != last_config_error:
                print(f"Keeping last GPU target ({desired}): {exc}", file=sys.stderr, flush=True)
                last_config_error = str(exc)
        reconcile_elastic_workers(workers, pool, coding_slots, desired)

    def start_gateway():
        gateway_scope.close()
        gateway = subprocess.Popen([hermes, "gateway", "run", "--external-supervisor"],
                                   env=env, stdin=subprocess.DEVNULL)
        gateway_scope.callback(stop, gateway)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if gateway.poll() is not None:
                raise RuntimeError(f"Hermes gateway exited ({gateway.returncode}) before readiness.")
            try:
                probe = subprocess.run([hermes, "gateway", "attach", "--json", "--timeout", "2"],
                                       env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, timeout=10)
                if probe.returncode == 0:
                    break
            except subprocess.TimeoutExpired:
                pass
            time.sleep(1)
        else:
            raise RuntimeError("Native Hermes gateway did not become attachable.")
        fd, tmp = tempfile.mkstemp(prefix=".fleet-ready-", dir=home)
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump({"pid": os.getpid(), "hermes": hermes, "owner": str(owner),
                           "source": str(source), "coder_url": coder_url,
                           "worker_limit": limit, "elastic_workers": True}, stream)
            os.replace(tmp, ready)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        print("Persistent native gateway ready; GPU workers remain independently supervised.", flush=True)
        return gateway

    gateway = start_gateway()
    while True:
        if gateway is None or gateway.poll() is not None:
            clear_ready()
            print("Hermes gateway unavailable; recovering it without restarting inference workers.", flush=True)
            gateway_scope.close()
            try:
                gateway = start_gateway()
            except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                gateway_scope.close()
                gateway = None
                print(f"Gateway recovery failed: {exc}; retry in 15 seconds.", file=sys.stderr, flush=True)
                time.sleep(15)
        recover_workers()
        time.sleep(3)


def allocation_signature(args, visible):
    keys = ("gpus", "model", "approval_model", "context", "mtp", "batch",
            "approval_context", "approval_slots", "port_base", "min_free_vram_mib")
    return {**{k: getattr(args, k, None) for k in keys}, "visible": visible}


def saved_allocation(home, signature, devices):
    path = home / ".fleet-allocation.json"
    if not path.exists():
        return None
    if path.is_symlink():
        raise RuntimeError(f"Refusing symlinked fleet allocation: {path}")
    try:
        data = json.loads(path.read_text())
        if data["request"] != signature:
            return None
        selected, context = data["devices"], data["context"]
        if (not isinstance(selected, list) or not 1 <= len(selected) <= 16
                or len(set(selected)) != len(selected) or not all(gpu in devices for gpu in selected)
                or (signature["gpus"] is not None and len(selected) != signature["gpus"])
                or type(context) is not int or context < 64000):
            raise ValueError("saved GPUs/context do not match the visible allocation")
        return selected, context
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise FleetAllocationError(f"Cannot restore saved GPU allocation {path}: {exc}. "
                                   "Choose a new GPU count or mask explicitly.") from exc


def save_allocation(home, signature, devices, context):
    fd, tmp = tempfile.mkstemp(prefix=".allocation-", dir=home)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump({"request": signature, "devices": devices, "context": context}, stream)
        os.replace(tmp, home / ".fleet-allocation.json")
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def retained_gpu_count(coding_slots, desired):
    return min(coding_slots, max(1, desired + 1))


def run(args, stack):
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("A working NVIDIA driver and nvidia-smi are required before starting the fleet.")
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).split()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allow_vulkan = getattr(args, "allow_vulkan", False)
    if allow_vulkan:
        if (len(devices) != 1 or visible is not None or args.gpus not in (None, 1)
                or os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOBID")
                or os.environ.get("NVIDIA_VISIBLE_DEVICES") not in (None, "all")):
            raise FleetAllocationError("--allow-vulkan is restricted to an unmasked single-NVIDIA-GPU host outside scheduler jobs; Vulkan device indices do not follow CUDA masks.")
        if args.mtp or is_qwen4(args.model):
            raise FleetAllocationError("--allow-vulkan currently supports non-Qwen4 models without MTP only.")
        print("Allowing Vulkan discovery on the single GPU; full residency and overlap probes remain mandatory.", flush=True)
    if visible is not None:
        selected = []
        for item in visible.split(","):
            item = item.strip()
            if item in devices:
                selected.append(item)
            elif item.isdecimal() and int(item) < len(devices):
                selected.append(devices[int(item)])
            else:
                raise FleetAllocationError("CUDA_VISIBLE_DEVICES must contain GPU indices or full NVIDIA GPU UUIDs.")
        devices = selected
    persistent = getattr(args, "fleet_service", False)
    hermes_owner = Path(os.environ.get("HERMES_HOME", str(Path.home() / ".hermes"))).expanduser()
    hermes_source = Path(os.environ.get("HERMES_INSTALL_DIR", str(hermes_owner / "hermes-agent"))).expanduser()
    home = fleet_session_home(args, stack) if persistent else None
    signature = allocation_signature(args, visible)
    saved_plan = saved_allocation(home, signature, devices) if persistent else None
    count = min(len(devices), 16) if args.gpus is None else args.gpus
    if not 1 <= count <= min(16, len(devices)) or len(set(devices[:count])) != count:
        raise FleetAllocationError(f"Requested {count} GPUs, but {len(set(devices))} distinct GPUs are visible "
                           f"({len(devices)} entries); select 1–{min(16, len(set(devices)))} distinct available GPUs. "
                           "Check nvidia-smi and CUDA_VISIBLE_DEVICES.")
    # Explicit masks retain their device order and approval assignment.
    # For unmasked known-size fleets, choose GPUs by available memory, not index.
    if saved_plan is not None:
        devices, saved_context = saved_plan
        count = len(devices)
        if args.model == QWEN38_NATIVE_MODEL and args.context == "auto":
            print("Restoring saved GPU identities; re-evaluating automatic Qwen3.8 context.", flush=True)
        else:
            args.context = saved_context
            print("Restoring saved GPU identities and physical context.", flush=True)
    elif visible is None and (args.model in (QWEN4_FLEET_DEFAULT, QWEN38_NATIVE_MODEL)
                            or args.approval_model in (QWEN4_FLEET_DEFAULT, QWEN38_NATIVE_MODEL)
                            or args.min_free_vram_mib is not None):
        devices = choose_gpu_allocation(devices, count, args)
        count = len(devices)
    else:
        devices = devices[:count]
    print(f"Selected {count} GPU(s): {', '.join(devices)}", flush=True)
    if getattr(args, "self_test", False):
        args.self_test_count = count
    shared = count == 1
    approval_context = getattr(args, "approval_context", None)
    if not shared and approval_context is None and args.model == QWEN38_NATIVE_MODEL:
        approval_context = 65536
        print("Dedicated approval worker defaults to 65536 tokens; coding context is independent.", flush=True)
    requested_approval_slots = getattr(args, "approval_slots", None)
    approval_slots = requested_approval_slots or 1
    batch = getattr(args, "batch", None)
    if shared and args.approval_model != args.model:
        raise FleetAllocationError("Single-GPU shared approvals require the same model as coding.")
    if shared and (approval_context is not None or requested_approval_slots not in (None, 2)):
        raise FleetAllocationError("Single-GPU approvals share coding context and use exactly two slots.")
    if shared:
        print("Single GPU: two inference slots; coding router admits one request at a time, leaving capacity for smart approvals.", flush=True)
    if not 1 <= args.port_base <= 65535 - count:
        raise RuntimeError("Invalid port range or context length.")
    coding_slots = count if shared else count - 1
    keep = coding_slots
    if persistent:
        limit = max(1, min(8, coding_slots - 1))
        keep = retained_gpu_count(coding_slots, desired_worker_count(home, hermes_owner, hermes_source, limit))
    # First launch verifies the whole requested allocation. Subsequent
    # service starts only need the still-retained GPUs; retired GPUs may
    # legitimately be occupied by other experiments.
    preflight_devices = devices[:count]
    if saved_plan is not None and not shared:
        preflight_devices = devices[:keep] + devices[coding_slots:]
    args.context = gpu_memory_preflight(preflight_devices, args.model, args.approval_model,
                         args.context, args.min_free_vram_mib, args.mtp, approval_context, approval_slots)
    threads = args.threads or thread_budget(count)
    print(f"CPU threads per runner: {threads}; MTP draft depth: {args.mtp} (coding workers only).", flush=True)
    # Keep per-user reservations until after all workers and router exit.
    lock_ports(stack, args.port_base, count + 1)
    check_ports(args.port_base, count + 1)

    # Check actual filesystem access before any model downloads. The fleet
    # never needs to elevate privileges or replace a system Ollama daemon.
    logdir = writable_directory(args.log_dir)
    models = writable_directory(os.environ.get("OLLAMA_MODELS", str(Path.home() / ".ollama/models")))
    os.environ["OLLAMA_MODELS"] = str(models)
    print(f"Permissions OK: UID {os.geteuid()}, {count} visible NVIDIA GPUs; "
          f"writable models={models}, logs={logdir}.", flush=True)
    # Capture install ownership before replacing HERMES_HOME with session state.
    hermes = ensure_hermes()
    if home is None:
        home = fleet_session_home(args, stack)
    # Fail before provisioning or loading any Ollama worker; keep the home locked.
    read_fleet_config(home, hermes_owner, hermes_source)
    arches = legacy_gpu_arches(devices[:count])
    if arches:
        print("Pre-550 NVIDIA driver detected; selecting a private CUDA-compatible source build.", flush=True)
        ollama = ensure_legacy_ollama(arches, no_update=args.ollama_no_update)
    else:
        ollama = ensure_ollama(no_update=args.ollama_no_update)
    urls = []
    served_models = []
    workers = []
    for i, gpu in enumerate(devices[:count]):
        reviewer = not shared and i == count - 1
        model = args.approval_model if reviewer else args.model
        context = (approval_context or args.context) if reviewer else args.context
        tuning = {"batch": batch} if batch is not None and not reviewer else {}
        if allow_vulkan:
            tuning["allow_vulkan"] = True
        worker_args = (gpu, args.port_base + i, model, context, logdir, ollama,
                       threads, 0 if reviewer else args.mtp,
                       approval_slots if reviewer else (2 if shared else 1))
        if getattr(args, "fleet_service", False):
            managed = ManagedFleetWorker(worker_args, tuning)
            stack.callback(managed.close)
            if not reviewer and i >= keep:
                # Coding replicas share the model store and tuning alias.
                # The retained first replica has already validated that alias.
                url = f"http://127.0.0.1:{args.port_base + i}"
                served = served_models[0]
                managed.url, managed.alias = url, served
                managed.retiring = True
                print(f"Leaving retired GPU {gpu} unloaded.", flush=True)
            else:
                url, served = managed.start()
            workers.append(managed)
        else:
            url, served = start_worker(stack, *worker_args, **tuning)
        urls.append(url)
        served_models.append(served)
    approval_url = urls[0] if shared else urls.pop()
    approval_model = served_models[0] if shared else served_models.pop()
    router = ThreadingHTTPServer(("127.0.0.1", args.port_base + count), Handler)
    stack.callback(router.server_close)
    router.pool = Pool([{"model": args.model, "alias": served, "url": url, "context_length": args.context}
                        for url, served in zip(urls, served_models)], least_busy=True, prefix_affinity=True,
                       max_inflight=1 if shared else None, max_per_backend=1,
                       reserve_director=persistent and len(urls) > 1, wait_timeout=120)
    if persistent:
        for worker in workers[keep:coding_slots]:
            router.pool.set_available(worker.url, False)
        save_allocation(home, signature, devices[:count], args.context)
    router.verbose = False
    threading.Thread(target=router.serve_forever, daemon=True).start()
    stack.callback(router.shutdown)
    coder_url = f"http://127.0.0.1:{router.server_port}/v1"
    worker_url = f"http://127.0.0.1:{router.server_port}/worker/v1" if router.pool.reserve_director else coder_url
    if persistent and not router.pool.reserve_director:
        print("Only one coding replica: independent interactive inference capacity is unavailable.", flush=True)
    config = {
        "model": {"provider": "custom", "default": args.model, "base_url": coder_url,
                  "api_mode": "chat_completions", "context_length": args.context,
                  "ollama_num_ctx": args.context},
        "delegation": {"model": args.model, "base_url": worker_url,
                       "max_concurrent_children": max(1, len(urls) - 1), "max_spawn_depth": 1},
        "approvals": {"mode": "smart"},
        "auxiliary": {"approval": {"provider": "ollama", "model": approval_model,
                                   "base_url": approval_url + "/v1"}},
        "goals": {"max_turns": 1_000_000},
        "compression": {"enabled": True, "threshold_tokens": max(8192, args.context * 55 // 100)},
        "checkpoints": {"enabled": False},
    }
    persistent = getattr(args, "fleet_service", False)
    protect_processes = getattr(args, "protect_processes", False) or persistent
    deny = list(PERSISTENT_DENY if persistent else PROCESS_DENY if protect_processes else []) + list(getattr(args, "approval_deny", []))
    if deny:
        config["approvals"]["deny"] = list(dict.fromkeys(deny))
    write_fleet_config(home, config, hermes_owner, hermes_source)
    refresh_managed_operator_defaults(home, hermes_owner, hermes_source)
    env = dict(os.environ, HERMES_HOME=str(home), OPENAI_API_KEY="pushbutton-local",
               OPENAI_BASE_URL=coder_url,
               PUSHBUTTON_HERMES_OWNER_HOME=str(hermes_owner),
               PUSHBUTTON_HERMES_INSTALL_DIR=str(hermes_source))
    # Keep the helper discoverable without changing the project Python or installing packages.
    env["PATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), env.get("PATH", "")])
    if protect_processes and not getattr(args, "self_test", False):
        verify_process_guard(hermes, env, persistent=persistent)
    if getattr(args, "fleet_service", False):
        env = fleet_env(home, hermes_owner, hermes_source, coder_url)
        return serve_persistent(args, stack, hermes, home, config, env, hermes_owner,
                                hermes_source, coder_url, workers, router.pool, len(urls))
    if getattr(args, "self_test", False):
        from fleet_self_test import run_suite
        return run_suite(args, router.server_port, urls, served_models, approval_url,
                         approval_model, hermes, env, logdir, count)
    print(f"{len(urls)} coding GPU(s) at {coder_url}; approvals at {approval_url}. "
          f"Saved Hermes state: {home}", flush=True)
    # The curl | bash installer owns stdin until EOF. Reattach the interactive
    # agent to its controlling terminal rather than passing a consumed pipe.
    tty = frontend_stdin(stack)
    launch = [hermes] + (["--tui"] if args.tui else [])
    if getattr(args, "resume", None):
        launch += ["--resume", args.resume]
    cli = subprocess.Popen(launch, env=env, stdin=tty)
    stack.callback(stop, cli)
    try:
        return cli.wait()
    finally:
        print(f"Session history and scratch files retained: {home}", flush=True)


def fleet_argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", help="model tag (default: qwen4, resolves to Unsloth UD-IQ3_S + Q8_0 Engram)")
    parser.add_argument("--gpus", type=int, help="total GPU count (1 shares two slots; 2–16 reserve a reviewer GPU)")
    parser.add_argument("--allow-vulkan", action="store_true", help="permit Vulkan discovery for a non-Qwen4 model on an unmasked single-NVIDIA-GPU host outside scheduler jobs; require GPU residency and overlap")
    parser.add_argument("--approval-model", help="Ollama reviewer tag (default: same as coder)")
    parser.add_argument("--protect-processes", action="store_true", help="deny pkill/killall patterns; verify the installed Hermes guard without executing commands")
    parser.add_argument("--approval-deny", action="append", default=[], metavar="GLOB", help="additional Hermes approvals.deny glob; repeatable")
    parser.add_argument("--approval-context", type=int, help="dedicated reviewer context per slot (default: 64K for Qwen3.8 coding, otherwise coding context)")
    parser.add_argument("--approval-slots", type=int, choices=(1, 2), help="dedicated reviewer concurrency (default: 1)")
    parser.add_argument("--batch", type=int, choices=(256, 512, 1024, 2048), help="experimental Qwen4 prefill batch/ubatch; creates a local tuning alias")
    parser.add_argument("--context", default="auto", help="tokens or auto (Qwen4 up to 512K; Qwen3.8:27b up to native 262144; other models 64K)")
    parser.add_argument("--mtp", type=int, default=0, choices=range(0, 7), metavar="0-6",
                        help="embedded MTP draft depth for coding GPUs; 0 preserves baseline")
    parser.add_argument("--threads", type=int, help="CPU threads per runner (default: available CPUs divided by workers, capped at 8)")
    parser.add_argument("--port-base", type=int, default=19280)
    parser.add_argument("--min-free-vram-mib", type=int,
                        help="per-GPU minimum free VRAM; default Qwen4 at 64K: 18432 MiB; 0 disables threshold")
    parser.add_argument("--log-dir", type=Path, default=Path(os.environ.get(
        "CLAUDE_LOCAL_STATE", "~/.local/share/pushbutton/claude-local")) / "hermes-fleet-logs")
    parser.add_argument("--tui", action="store_true")
    parser.add_argument("--persistent", action="store_true", help="start or attach to a boot-enabled fleet with native Kanban and independent frontend")
    parser.add_argument("--attach", action="store_true", help="reconnect to an existing --persistent fleet without modifying or restarting its service")
    parser.add_argument("--workers", type=int, metavar="N", help="change live worker count and release unused GPUs after draining; 0 pauses research dispatch")
    parser.add_argument("--fleet-service", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--fleet-home", type=Path, help="private persistent fleet directory; defaults to a new saved session")
    parser.add_argument("--resume", metavar="ID", help="resume a saved Hermes conversation (or latest); requires --fleet-home")
    parser.add_argument("--self-test", action="store_true", help="run automated tests instead of an interactive session; then tear down")
    parser.add_argument("--test-context", type=int, help="actual near-capacity prompt to test; default: configured coding context")
    parser.add_argument("--ollama-no-update", action="store_true",
                        help="reuse a working installed Ollama without checking releases (install if absent)")
    return parser


def main():
    parser = fleet_argument_parser()
    args = parser.parse_args()
    args.explicit_model = args.model is not None
    args.model = args.model or "qwen4"
    if args.attach and (not args.persistent or args.fleet_service or args.self_test or args.workers is not None):
        parser.error("--attach requires --persistent and an existing fleet")
    if args.workers is not None:
        if args.self_test or args.fleet_service or args.resume or args.tui:
            parser.error("--workers controls an existing fleet without launching a frontend")
        try:
            return set_live_workers(args)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(f"hermes-local: {exc}", file=sys.stderr)
            return 1
    if args.resume and not args.fleet_home and not args.persistent:
        parser.error("--resume requires --fleet-home (or --persistent)")
    if args.self_test and (args.persistent or args.fleet_service):
        parser.error("--self-test cannot run a persistent service")
    if args.fleet_service and (args.persistent or args.tui or args.resume or not args.fleet_home):
        parser.error("invalid internal fleet service invocation")
    if args.self_test and (args.resume or args.fleet_home):
        parser.error("--self-test uses disposable state; cannot specify --resume or --fleet-home")
    if args.context != "auto":
        try:
            args.context = int(args.context)
        except ValueError:
            parser.error("--context must be auto or an integer")
        if args.context < 64000:
            parser.error("Hermes requires --context of at least 64000 tokens")
    if args.test_context is not None and (not args.self_test or args.test_context < 8192):
        parser.error("--test-context requires --self-test and at least 8192 tokens")
    if args.approval_context is not None and args.approval_context < 64000:
        parser.error("--approval-context must be at least 64000")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be positive")
    if args.min_free_vram_mib is not None and args.min_free_vram_mib < 0:
        parser.error("--min-free-vram-mib must be nonnegative")
    requested = args.model
    args.model = resolve_fleet_model(args.model)
    args.approval_model = resolve_fleet_model(args.approval_model or args.model)
    if (args.mtp or args.batch is not None) and not is_qwen4(args.model):
        parser.error("--mtp and --batch currently support Qwen4 fleet models only")
    if requested != args.model:
        description = ("Unsloth UD-IQ3_S, Q8_0 Engram, approximately 40 GB shared download"
                       if args.model == QWEN4_FLEET_DEFAULT else
                       "QUASAR Q3_K_XL, vision projector, approximately 31 GB separate model download")
        print(f"Qwen4 fleet selection: {args.model} ({description}).", flush=True)
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    try:
        if args.persistent:
            return launch_persistent(args, sys.argv[1:])
        with ExitStack() as stack:
            try:
                result = run(args, stack)
            finally:
                # Do not let repeated Ctrl-C / hangup interrupt teardown.
                # The foreground Hermes child is still stopped separately.
                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                    signal.signal(sig, signal.SIG_IGN)
        if args.self_test:
            count = getattr(args, "self_test_count", None)
            if count is not None:
                check_ports(args.port_base, count + 1)
                print("PASS  Teardown: worker and router ports reusable.", flush=True)
        return result
    except KeyboardInterrupt:
        return 130
    except FleetAllocationError as exc:
        print(f"hermes-local: {exc}", file=sys.stderr)
        return 78 if args.fleet_service else 1
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"hermes-local: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
