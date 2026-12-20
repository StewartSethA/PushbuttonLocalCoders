# Install & run

**Claude Code (interactive model selector)**

```bash
bash <(curl -fsSL https://raw.githubusercontent.com/StewartSethA/PushbuttonLocalCoders/main/install-claude-local.sh) --select
```

**Replica-aware coding frontends (Qwen Code, OpenCode, DeepSeek Harness, mini-SWE-agent)**

```bash
bash <(curl -fsSL https://raw.githubusercontent.com/StewartSethA/PushbuttonLocalCoders/main/install-coder-local.sh) --select
```

**Hermes (ordinary local session, automatic hardware selection)**

```bash
bash <(curl -fsSL https://raw.githubusercontent.com/StewartSethA/PushbuttonLocalCoders/main/install-hermes-local.sh) qwen3.8:27b --tui
```

Resume with the same model from the project directory:

```bash
hermes-local qwen3.8:27b --tui --resume
```

On macOS this uses native Ollama (Apple Silicon acceleration), and on Linux with a
working visible NVIDIA GPU it uses the existing CUDA llama.cpp planner. Other
hosts use native Ollama, which selects the hardware supported by its installed
runtime, including CPU. `--ollama` explicitly selects native Ollama. Native
sessions verify the configured context before opening Hermes and reuse the
same durable manager profile; `--context auto` is the native default. `--select`
allows interactive choice. No systemd service or approval GPU is needed.

**Optional Hermes persistent Qwen4 research fleet (Linux/NVIDIA, automatic GPU count)**

```bash
bash <(curl -fsSL https://raw.githubusercontent.com/StewartSethA/PushbuttonLocalCoders/main/install-hermes-local.sh) --ollama-fleet qwen4 --context auto --mtp 3 --approval-slots 2 --approval-context 65536 --fleet-home "$HOME/.local/state/pushbutton/hermes-main" --persistent --tui
```

Each command downloads the current installer, refreshes the managed checkout, installs user-local launchers, and runs the frontend. Run in an interactive Bash terminal from your project directory. Process substitution keeps the terminal available to the interactive frontend. No `--system` flag is needed; launchers are installed in `~/.local/bin`. Load required host dependencies and GPU drivers through your site's environment before running on shared machines. Default Pushbutton installation never invokes privileged package managers or elevation. Missing required host tools are reported; optional download helpers fall back without elevation. Explicit system-wide installation is a separate opt-in, not needed for any quickstart.

The optional fleet command selects up to 16 eligible visible GPUs, subject to the free-VRAM preflight, using one dedicated approval GPU and the rest for coding. It explicitly enables MTP depth 3, two approval slots, 65536-token approval context, automatic coding context, the TUI, and the stable persistent fleet home. It starts a fleet if absent, attaches without restarting when the model is unchanged or omitted, and automatically restarts the same persistent fleet if an explicitly selected model (or its approval model) differs. The fleet home, working directory and saved sessions are retained; jobs inside the service may be interrupted. Other differing settings require a deliberate restart. Use `--attach` for a non-disruptive reconnect regardless of the model argument. The dedicated approval configuration requires at least two fitting GPUs. For a single GPU omit `--approval-context 65536` to share the coding context. Persistent mode requires a working systemd user manager and permission to retain the allocated GPUs; on Slurm clusters, run within your allocated GPU job and omit `--persistent` (the launcher refuses to start a systemd user service inside a Slurm job). Keep the same `--fleet-home` for saved sessions, but compute cannot persist past the job's allocation. On BYU's 16 GB T4s use a smaller supported model and context, rather than the Qwen4 fleet preset.

To add the installed commands to the current shell:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

# Pushbutton Local Coders

> **Pick local models. Pushbutton handles the hardware and frontend.**
>
> The NVIDIA/Linux path can provision CUDA/nvcc, build llama.cpp, choose a fitting
> GGUF quant, place independent workers across GPUs, and launch several coding
> frontends against the resulting local model servers.

## Choose where the Ollama model runs

The general `install.sh` Ollama workflow uses a model on this machine by default:

```bash
bash install.sh --quick
```

To use a model hosted by another machine, install Ollama and pull the model on the
serving machine, then make its API reachable only on a trusted private network.
Ollama has no built-in API authentication; do not expose port `11434` to the
public internet. For example, start the server with `OLLAMA_HOST=0.0.0.0:11434`
(configure the Ollama service environment if it is already managed by systemd),
then on the client:

```bash
export OLLAMA_HOST=http://192.168.1.20:11434
bash install.sh --quick --model qwen3.8:27b
```

The client checks that the remote service is reachable and the requested model
is already present there; it does not install Ollama or download model weights
on the client. Replace the address and model tag with those for your setup.

## Experimental RTX 3090 performance paths

`pushbutton-backend` supports model-specific NInfer Qwen3.6-35B-A3B artifacts,
MTP and K8/V4 or rotated KV profiles, plus HyperQwen/vLLM Qwen3.8-27B profiles
with long-context attention and INT8 MLP activations. Benchmark profiles
explicitly with `pushbutton-bench --profile`; ordinary frontend defaults remain
unchanged. GPU unlock is a separate **manual kernel/boot experiment**, never
automatic provisioning. See [RTX 3090 setup, safety and comparison guidance](docs/RTX_3090.md).

---

## Hermes with one Ollama model per GPU

From a checkout, run the following on a Linux NVIDIA host with Hermes Agent,
Python 3, Git, curl, and a working NVIDIA driver. Hermes Agent and Ollama are
provisioned automatically if missing; Ollama is checked against the latest stable release.
Hermes setup is non-interactive and skips browser/computer-use downloads and the login gateway service on a fresh install:

```bash
./hermes-local --ollama-fleet qwen4 --context auto --mtp 3 --approval-slots 2 --approval-context 65536 --fleet-home "$HOME/.local/state/pushbutton/hermes-main" --persistent --tui
```

The installed `hermes-local` command accepts the same arguments. Omit
`--gpus` to use up to 16 visible cards (minimum one). With `--gpus 1`, the same model serves coding and smart approvals with two inference slots and the coding router admits only one request at a time. A real concurrent token-stream probe must pass; the classifier still uses its normal smart-approval policy. Direct access to the worker can bypass this admission limit. To pick the devices,
set `CUDA_VISIBLE_DEVICES` to comma-separated GPU indices or full UUIDs.
The last selected card serves smart approvals directly. The remaining cards
serve coding requests through the bundled least-busy router. A 16-card run
allows 14 parallel children plus the parent and one dedicated reviewer.
With two cards the parent and child share the coding worker. Bursts of
approvals still queue on the reviewer. Use `--approval-model TAG` for a faster
reviewer or one that returns a verdict without spending its budget on reasoning.

The fleet checks actual write access to its model and log directories before
provisioning and selects a working Ollama binary. Updates are installed under
`~/.local/share/pushbutton/ollama` (override with `OLLAMA_FLEET_INSTALL_DIR`)
without sudo, systemd changes, or replacing shared binaries. A failed online
version check reuses a working installed version; `--ollama-no-update` skips
checking when a working binary exists. The general Linux quick installer uses the same rootless Ollama provisioner
and starts a user-owned daemon if no configured endpoint is running. For NVIDIA drivers below 550, fleet mode selects a private source build using
an existing CUDA 12.0–12.3 toolkit, downloads a verified user-local Go toolchain
if needed, and caches the resulting build separately by CUDA version and GPU
architecture. It never changes the kernel driver or disables compatibility
checks. Set `OLLAMA_LOCAL_CUDA_ROOT` to select a toolkit and
`OLLAMA_BUILD_JOBS` to set build parallelism (default 8).
The NVIDIA driver must already be
accessible to the current user. A missing decompressor may require Python pip
to install a private zstandard dependency.

On hosts with at least 16 NVIDIA GPUs, the general Linux quick installer
starts an isolated Ollama daemon rather than attaching to a potentially
unrestricted existing local daemon. It uses one GPU by default (an explicit
CUDA mask of up to 15 GPUs is honored) and runs an inference probe before
opening Claude. This avoids the GGML scheduler's historical 16-backend limit
including CPU. The isolated quick daemon is stopped on installer exit.
Use the Hermes fleet below for 16 independently served GPUs.

Quick Claude (`install.sh --quick --model qwen4`) now owns a private local Ollama daemon with two slots and 65536 context per slot by default, on macOS and Linux, without changing or killing existing daemons. It verifies two overlapping Anthropic-compatible token streams and sets `CLAUDE_CODE_AUTO_MODE_SERVER=0` for the real client-side classifier. `--slots N`, `--context N`, `--permission-mode auto`, `--continue` and `--resume ID` are supported. Close the old Claude session first, and if its original Ollama daemon still has the model loaded, unload only that idle model with `ollama stop TAG` to avoid duplicated weights. Remote endpoints remain operator-controlled. Two slots are not a strict classifier reservation for native Claude; tool-use concurrency defaults to one. The probe proves transport concurrency, not classifier verdict quality.

The bare `qwen4` alias (also the fleet default when no model is supplied)
selects `fabricaai/qwen4-unsloth:ud-iq3_s-q8`, a third-party Ollama packaging
of Unsloth's UD-IQ3_S core and Q8_0 Engram (~40 GB total, ~18 GB GPU weights).
All workers share the same model store; this is one download, not 16.
An opt-in `qwen4-vision` alias selects `fabricaai/qwen4-quasar:q3_k_xl` (publisher-reported ~31 GB, includes a vision projector and tools). This is a different quantization and requires a separate model download; it is not the proven text-only default. The launcher checks vision capability metadata; the live capability probe below checks actual image interpretation and tool-result round trips. 
The former ~57 GB BF16 Engram build is available only by explicitly requesting
`fabricaai/qwen4-gsq:iq3_s-bf16`. ISTA's 3.25-bpw IQ3_XXS + Q8_0 split GGUF
(~37 GB) is not yet imported by this fleet. Use `qwen4:latest` to explicitly
request the stock Ollama tag.
Qwen4 uses Q8_0 KV cache and host-mapped Engram; verification requires fresh
runner logs proving all layers are on GPU rather than comparing total bytes
to VRAM bytes. The default is a quality/fit choice, not a measured fastest
quant on every GPU.

Before starting workers, the fleet reports free VRAM across all selected GPUs.
The default Qwen4 64K configuration requires at least 18432 MiB free per GPU
(a conservative preflight estimate; actual inference still validates fit).
Use `--min-free-vram-mib` to set a different threshold, or 0 to disable the
threshold while retaining diagnostics. Other tags and contexts do not have
a hardcoded minimum. The launcher does not kill existing GPU processes or
silently reduce an explicitly requested GPU count.

Fleet restarts reuse recently closed TCP ports (without permitting live listener
replacement) and hold per-user port locks until teardown completes. Each Ollama
worker runs in its own process group; normal exit, Ctrl-C, SIGTERM, or SIGHUP
stops that group, including remaining inference children. Unrelated servers and
model files are not touched. If a real port conflict remains, the launcher names
the exact port. Hard kills of the launcher itself cannot run its cleanup handler.

The multi-GPU launcher starts one Ollama daemon per card (one coding slot per coding GPU and configurable approval concurrency), pulls missing tags
into the normal Ollama model store, and checks full GPU residency before
launching Hermes. Context defaults to `auto`: for the default Qwen4 quant, select a common 64K–512K tier using free VRAM and a conservative context-memory estimate; for `qwen3.8:27b`, prefer its native 262144-token context, then 131072 or 65536 if the free-VRAM estimate does not pass. Long-context Qwen3.8 uses Flash Attention and Q8 KV cache; a dedicated approval GPU defaults to 65536 tokens independently. Single-GPU fleets account for both coding and approval slots. Use `--context 262144` to require full context without automatic fallback; the actual runtime context and GPU residency are checked before launch. Other models default to 64K. Hermes requires at least 64000. Use `--context N` to override (including 1048576, subject to real fit and the preflight threshold; `--min-free-vram-mib 0` disables that estimate). The router prefers an idle replica with the longest exact hashed message prefix, falling back to least-busy rotation. CPU threads default to available CPUs divided by GPU count, capped at eight. Use `--threads N` to override. Optional `--mtp 3` for Qwen4 creates a local manifest referencing the existing GGUF blobs with `draft_num_predict=3` and verifies actual runner flags. MTP remains opt-in at the launcher level and is explicitly enabled in the recommended fleet command; the classifier retains its original model. If the head is missing or startup fails, use `--mtp 0`. Run `python3 lib/hermes_fleet_bench.py --gpus 12` while the fleet is idle for direct-worker throughput and shared-mapping measurements (no extra downloads). Ports are loopback only, starting at 19280, with the router immediately
after the workers. Choose another range with `--port-base`.

For independent dedicated approvals, use `--approval-slots 2 --approval-context 65536` to test two classifier requests in parallel (separate from coding context). Single-GPU mode shares the coding context and exactly two slots. Optional `--batch 1024` or `--batch 2048` sets the Qwen4 prefill batch/ubatch in a derived local manifest and checks runner flags; larger batches can use more GPU memory. Benchmark with `python3 lib/hermes_fleet_bench.py --gpus 16 --prefill-records 1000` while idle, comparing equal workloads. Run `python3 lib/ollama_capability_probe.py --router-port 19296 --tools` or append `--vision` for a vision model. `--worker-port 19280 --long-context 1048576` checks a near-million-token synthetic prompt against a worker already launched at that context; it reports actual prompt tokens and retrieves two boundary keys. This is an opt-in stress test, not a claim of hardware capacity. Neither the tool round trip nor overlap probes certify classifier verdict quality. Optional `--protect-processes` adds conservative `pkill`/`killall` deny globs and requires the installed Hermes `approvals test` dry-run evaluator to confirm both blocks before starting the session. Use repeated `--approval-deny GLOB` for additional operator policy. These string-based rules may overblock harmless text and do not constitute a sandbox; normal smart approvals remain active.

The fleet uses a private saved `HERMES_HOME` with filesystem checkpoints disabled.
Session history may contain file contents; it is retained on normal exit. Without
`--persistent`, exiting the launcher stops its model workers and router. Ollama
model weights and per-port daemon logs persist. Use `--log-dir DIR` to choose the log location.
Project edits persist in the working directory. Pass `--tui` for the Hermes TUI.


### Persistent autonomous Hermes research teams

On older hosts the CUDA host compiler defaults to private GCC 12 when the
system compiler is unsuitable. `PUSHBUTTON_HOST_GCC=11|12|13|14` explicitly
selects a supported major. Hermes CUDA builds default to at most four
parallel jobs, further limited by available host memory, and retry once
serially on failure. `PUSHBUTTON_BUILD_JOBS=1` requests a serial build.

Pushbutton-managed Hermes profiles and fleets configure `goals.max_turns: 1000000`
for standing `/goal` objectives. This is a continuation-turn budget, not a
context-window size or a guarantee of uninterrupted execution. Use `/goal status`,
`/goal pause` and `/goal clear` to inspect or stop a goal. Ordinary agent tool-call
iteration limits and native Kanban task lifetimes are separate. Reattaching
to an existing fleet also refreshes this saved configuration for the manager
and existing managed specialist profiles. It does not edit native goal state
or restart the gateway; an already-loaded goal/controller may still need to
be resumed or reopened to consume the new configuration.

Run from the project directory (Linux, systemd user manager):

```bash
hermes-local --ollama-fleet qwen4 --context auto --mtp 3 --approval-slots 2 --approval-context 65536 --fleet-home "$HOME/.local/state/pushbutton/hermes-main" --persistent --tui
```

This enables a per-fleet systemd user service, reuses a stable private fleet
home (~/.local/state/pushbutton/hermes-main in the recommended command; the implicit default is ~/.local/state/pushbutton/hermes-fleets/persistent), starts the
GPU router and native Hermes gateway, and initializes Kanban. The existing
fleet root is the director; seven specialist profiles handle literature,
theory, implementation, experiments, review, data and replication. They use the
same local inference router and dedicated smart-approval GPU. Dispatch is
bounded by available coding slots (one reserved for interactive work where
possible, initially up to six dispatched tasks). The UI can exit independently.
Adjust concurrency without restarting the GPU fleet:

    hermes-local --ollama-fleet --fleet-home PATH --workers 4
    hermes-local --ollama-fleet --fleet-home PATH --workers 0
    hermes-local --ollama-fleet --fleet-home PATH --workers 6

Zero pauses new dispatch. The native gateway hot-reloads these caps; running
tasks retain their records and may finish using the remaining inference
capacity. The supervisor also cold-retires excess coding replicas: remove
them from routing, let admitted inference requests drain, then stop their
owned Ollama process groups so GPU allocations are released. With eight
GPUs, six research workers retain eight GPUs (six research, one manager,
one approvals), four retain six, and zero retains two. This is a shared
inference pool, not permanent task-to-GPU affinity. A single-GPU fleet
keeps its combined coding/approval replica. Raising the cap restores
retired replicas with the same context/model and inference readiness probe.
If another process uses a retired GPU, restoration waits and retries;
it never kills other jobs. Watch the service log and nvidia-smi for actual
completion; --workers reports the requested target, not completed loading
or unloading. The first startup validates the requested full allocation,
then stores GPU identities and context. Restarting an unchanged fleet
loads only the retained replicas; retired GPUs may remain occupied by
other experiments. Changing model, GPU count, mask or physical context
requests a new allocation. The cap is at most eight, depends on available
coding GPUs, and persists across service restarts.
Profiles and task history are retained. Retire named specialists by stopping new
assignments and reassigning queued tasks using native Kanban, not deleting
profiles. For a running task, use the native reclaim operation only after
checkpointing; it may interrupt current work.

Unmasked Qwen4 allocations choose suitable free GPUs instead of assuming
the first N indices are available. An explicit GPU count never silently
shrinks; omitting the count chooses the largest eligible allocation.
Explicit CUDA_VISIBLE_DEVICES masks retain their ordering. Impossible
allocations exit with status 78 under systemd instead of repeatedly restarting.
Persistent profiles deny common commands that stop/restart their own
gateway and fleet service, and verify these rules through Hermes's dry-run
approval evaluator. These conservative patterns are not OS isolation and
cannot prevent every indirect shell/script invocation or same-user signal.
Do not schedule self-restarts from the agent. Run downloads and long
experiments independently (for example with systemd-run --user --unit
talkie-download --working-directory "$PWD" /bin/bash /absolute/path/to/download.sh);
record the unit/job ID and inspect it before retrying. Interactive turns
are not automatically replayed after interruption; Kanban owns task recovery.

Use --fleet-home PATH to reuse a previously saved fleet directory rather than
creating the default persistent one. Repeating the normal --persistent
launch attaches automatically if that fleet is running, even if startup
settings differ (with a warning; the running settings are retained).
Use --attach to require an existing fleet without starting a new one.
Add --resume latest to resume a chat. Reconnecting attaches
to the currently running version, not a hot upgrade of the supervisor.
From the TUI, ask the director to decompose and dispatch the research
objective using Kanban rather than transient delegation. To see the board
from a separate shell, set both HERMES_HOME and HERMES_KANBAN_HOME to the
printed fleet home and run hermes kanban list.

The launcher prints the exact systemd service name and log/stop commands.
The supervisor's stdout/stderr are appended to the private `fleet-service.log` inside the fleet home (mode 0600); journal access is not required. Logout/reboot survival depends on host user-service policy. To stop and disable it, use the printed
systemctl --user disable --now command. The persistent supervisor restarts an exited gateway without rebuilding
the inference fleet. An exited Ollama daemon is removed from coding
routing until its individual restart and inference probe succeed; healthy
replicas keep serving. If the main supervisor dies, systemd restarts the
service. In-flight work on failed processes may be interrupted and depends
on native Kanban recovery. No 100% uptime or automatic recovery from every
model hang is promised. Operator-configured
permissions and smart approvals are retained; blocked cards may need attention.
SSH/tmux shells with missing or stale user-manager environment are retried
against the current user's private /run/user/UID sockets. If no user manager
is available, the launcher reports the real systemctl diagnostic. No administrative access is needed or attempted. Run a foreground fleet in an authorized GPU allocation if user services are unavailable. The launcher never elevates privileges or creates a fake user bus.

A current Hermes version with gateway attach and --external-supervisor is
required. Do not start a second gateway against this board.


## Data Storage

| Environment variable | Default | Contents |
| --- | --- | --- |
| `PUSHBUTTON_DIR` | `~/.local/share/pushbutton` | Repository in `PushbuttonLocalCoders/` |
| `CLAUDE_LOCAL_STATE` | `~/.local/share/pushbutton/claude-local` | Logs, CUDA, llama.cpp builds, templates, Qwen state |
| `CLAUDE_LOCAL_CACHE` | `~/.cache/pushbutton/llama` | Model weights (space critical) |
| `PUSHBUTTON_CONFIG_DIR` | `~/.config/pushbutton-local` | `folders.json`, placement configuration |

Installers and first startup offer folder customization in a terminal. Piped
installs use defaults without prompting and still save `folders.json`. Environment
overrides take precedence over saved paths; `--local-cache DIR` takes highest cache
precedence. Startup choices are saved for later sessions. State, cache, and config
paths must not overlap.

```bash
claude-local --folders    # paths, used space, free space
qwen-local --system-info  # same report; no GPU or model download required
hermes-local --folders
```

Normal startup prints storage paths (`--quiet` suppresses that banner) and each
backend prints a safely quoted `tail -n 50 -F -- ...` log-follow command.
Before model downloads, exact Hugging Face file metadata is checked against
remaining disk space plus a fixed 10 GiB reserve, consistently applied by plan
preflight and both download modes. Unknown sizes or insufficient space
stop startup with status 2 rather than retrying a doomed download. VRAM planning
is separate from this disk-space check.

For a two-GPU setup with a separate model disk:

```bash
export CLAUDE_LOCAL_CACHE=/mnt/nvme/pushbutton-models
qwen-local 'qwen3.8:27b@gpu=0,vram=16G' 'qwen3.6:35b@gpu=1,vram=16G' --agents 2
```

For multiple users, each can set `CLAUDE_LOCAL_CACHE=/srv/models/pushbutton`
while keeping private state/config directories. Use a trusted group-writable
cache and serialize downloads; different users' startup locks do not coordinate.
Do not make state or config world-writable.

To move data, stop all backends, copy the entire cache (including blobs and
symlinks) to the new disk, set `CLAUDE_LOCAL_CACHE` or edit `folders.json`, and
verify with `--folders` before removing the old copy. See [STORAGE.md](STORAGE.md)
for the schema, migration steps, and troubleshooting. Third-party frontend
installations may retain their own data: Claude Code in `~/.claude` and Hermes
profiles/sessions in `~/.hermes`.
## Start here: help and model selection

Run an installed frontend with no model in a terminal (`qwen-local`,
`opencode-local`, `deepseek-local`, `mini-swe-local`, `claude-local`, or
`hermes-local`) to see a welcome menu: **choose models, inspect hardware/models,
preview a plan, help, or quit**. `--select` explicitly opens that menu.
Nothing is downloaded, built, or launched until you confirm the placement preview.
Piped/non-TTY no-model launches print help and exit without prompting; `--help`
does not require GPUs or the frontend toolchain. Explicit model commands keep
their existing unattended behavior.

```bash
qwen-local --select
pushbutton-select qwen3.8-flash-next qwen3.8:27b --agents 2 --plan-only
pushbutton-select 'qwen3.8:27b@gpu=0,vram=16G' \
  'qwen3.6:35b@gpu=1,vram=16G' --agents 2 --context 65536 --json
pushbutton-select --frontend claude-local qwen3.8:27b qwen3.6:35b --plan-only
```

Coder selections use independent workers and the existing joint disjoint-GPU
planner. Claude/Hermes keep their shared model-to-role semantics, not replicas.
The preview shows free/occupied/total VRAM, per-GPU leases, quant envelopes,
context, and spare GPUs. A smaller selected physical context also lowers the
default client budget; an explicitly larger client budget is rejected.
See [selector and Flash-Next validation details](docs/BACKEND_SELECTOR.md).

### Per-model slots and token budgets

Model specs accept capacity overrides alongside GPU placement:

```bash
qwen-local 'qwen3.8:27b@gpu=0,slots=2,context=65536,output=4096' \
  'qwen3.6:35b@gpu=1,slots=1,context=32768,output=4096' --agents 2
claude-local 'qwen3.8:27b@slots=2,context=196608,output=8192,compact=120000' \
  'qwen3.6:35b@slots=1,context=131072,output=8192,compact=100000'
pushbutton --slots 2 --context 65536 --frontend none 'qwen3.8:27b'
```

`context` is the **total input plus output limit per slot**, not the sum across
slots. Slots share one model's weights; `--agents` creates independent replicas.
Repeating model specs with different overrides configures individual coder
replicas. Claude/Hermes roles sharing a server must agree on its settings.

Optional spec keys are `client_context`, `compact`, `safety`, `quant`, `kv_k`, `kv_v`,
`min_tps`, `admission`, `margin`, and `force`, in addition to `slots`, `context`, `output`, `gpu`,
and `vram`. Weight quantization and K/V-cache precision are separate choices.
Explicit choices that cannot fit are rejected rather than silently reducing
context or slots. Unspecified quantization is selected from supported profiles.
For GPU models, `margin=N` selects the combined runtime/safety allowance in MiB
(zero allowed), replacing the automatic allowance when weights/KV are known.
Without architecture metadata, it adds N MiB to the unsplit envelope instead.
`force=true` permits a launch attempt despite the memory estimate, preserving
reported requirements and negative headroom. It prefers fitting quants, then
the smallest matching quant; requested context/slots and GPU isolation remain
binding. These overrides warn and may cause an out-of-memory failure at startup.
For example: `claude-local 'qwen3.6:35b@slots=2,bits=2,context=260000,force=true'`.
Coder placement configuration accepts the same per-model capacity defaults:

```json
{"models":{"qwen3.8:27b":{"gpus":[0],"vram_limit":"16G","slots":2,"context":65536,"output":4096}}}
```

Use `--placement-config` to select that file. Explicit model-spec fields override
configuration defaults and global fallback settings.
Spec token counts accept integer values or binary `K`/`M` suffixes. `compact` accepts
an absolute token count or a fraction/percentage of the resolved input budget;
its trigger must remain strictly below that budget. `safety` is a positive
token reserve.

The plan reports each server's hard context, input limit, output reserve,
compaction trigger, slots, memory envelope, and headroom. Memory estimates are
weights + KV + runtime overhead: weights use the catalogued GGUF size for the
selected quant when known (otherwise the profile's calibrated envelope), and KV
is derived from the model's attention layers/KV width × context × slots at the
chosen `kv_k`/`kv_v` precision. When a model cannot be placed, the error shows
this breakdown against the free VRAM of the allowed GPUs. These are planning
assumptions, **not an exact allocation or a measured throughput guarantee**. Admission remains
calibration-based; allocating slots does not automatically prove they are fast.

Input budgets reserve output and a safety margin. Compaction triggers leave
additional headroom for the next turn. Frontend adapters advertise resolved
budgets per model where supported; a shared session uses the smallest compatible
budget. Current upstream framework mappings are:

For every resolved worker, the enforced ordering is
`compact_trigger < input_tokens <= client_context <= context` (where `context`
is the hard per-slot limit). Adding slots does not silently lower per-slot
context; it increases the estimated memory requirement. Invalid/out-of-order
budgets fail before framework configuration is written.

| Frontend | Budget/compaction mapping |
| --- | --- |
| Qwen Code | Per-model `contextWindowSize` and `samplingParams.max_tokens`; session `context.autoCompactThreshold` uses the earliest safe model ratio. Its built-in reserves may compact earlier. |
| Hermes | Per-role `model.context_length`; `compression.threshold_tokens` applies the absolute trigger, avoiding small-window ratio floors. |
| OpenCode | Per-model `limit.context`, `limit.input`, and `limit.output`; session `compaction.reserved` leaves enough room for every model's trigger. |
| Claude Code | Shared-role budgets are bounded by verified per-slot capacity; `CLAUDE_CODE_AUTO_COMPACT_WINDOW` and `CLAUDE_CODE_MAX_OUTPUT_TOKENS` are configured explicitly in isolated settings. The supported compact window must be at least 100,000 tokens; smaller configurations fail with guidance rather than clamping upward. |
| mini-SWE / DeepSeek Harness | Requests use guarded endpoints; mini-SWE receives per-worker output limits. No verified framework autocompact override is assumed for these adapters. |

Pass `--no-telemetry` to any local frontend (or `pushbutton-select`) to set
framework opt-out switches for telemetry, error reporting, OpenTelemetry, and
tracking before the client starts. Pushbutton's own opt-in measurement queue is
also disabled persistently. This does not disable local inference, MCP, or
explicit web/search integrations. The flag must precede `--` when the frontend
uses `--` to separate its own options.

These mappings follow current upstream
[Qwen compression](https://github.com/QwenLM/qwen-code/blob/main/packages/core/src/services/chatCompressionService.ts),
[Hermes compression](https://github.com/NousResearch/hermes-agent/blob/main/website/docs/developer-guide/context-compression-and-caching.md),
and [OpenCode overflow handling](https://github.com/anomalyco/opencode/blob/dev/packages/opencode/src/session/overflow.ts).
Older frontend versions may have different semantics or ignore these settings.
Framework-specific compaction behavior is not assumed to enforce a hard limit;
the serving guard remains authoritative.
Direct frontend guards default to admission at C1; explicit `admission` may raise
that bound up to the allocated slots, without proving a throughput SLA.
The broker may promote default admission after calibration, while an explicit
admission cap remains binding. `min_tps` is checked against broker calibration
evidence; direct frontend launches warn when its throughput is unproven.
The former `route admission limit reached; retry later` HTTP 429 was generated
locally when the frontend's admission semaphore stayed busy for 60 seconds; it
was not a telemetry or external-provider request. Local gateway requests now
wait in the route queue for their admission slot instead of expiring as a 429.
Large tool results can cross a threshold in one turn: summarize or limit them
before retrying an oversized request. History is never silently discarded by
the request guard.

The serving guards count fully rendered requests with backend tokenization where
available, including tool definitions and template overhead. Unsupported counting
paths must not be mistaken for exact token counts; backend context enforcement
and disabled llama.cpp context shifting provide the final safety boundary.
Changing to a smaller-context model requires its own budget check and may require
compacting first.
Unconfigured `pushbutton` launches retain measured backend selection and automatic
slot reservation; explicit placement, slots, quant, or cache overrides use the
llama.cpp capacity planner. Unsupported specialized token-counting paths fail
closed with an actionable error instead of silently changing the chosen backend.

### Qwen3.8 Flash-Next: existing support, not locally measured speed

Flash-Next is already in the llama.cpp planner with six profiles. At 262,144
context their **conservative planning envelopes** are 136/116/112/104/99/94 GiB;
these are not measured allocations. The existing four-32-GiB-card recommendation
is `UD-IQ4_XS` (116 GiB). Multiple independent copies need disjoint GPU groups.

`sglang-v100` (4× V100 32 GiB, NVLink recipe) and `vllm-flashnext-3090`
(4× RTX 3090 24 GiB) are existing **experimental benchmark adapters**, not
drop-in coder/Claude/Hermes launch backends. Architecture eligibility does not
prove memory fit or runtime correctness. The 3090 adapter's default `mtp` profile
is limited to 65,536 context; deeper upstream profiles need separate validation
and, for FP8 KV, calibration. There are **no repository-local Flash-Next
measurements** in this change, so selector PP/TG remains unknown without matching
evidence. Published ~118–120 tok/s V100 MTP and ~115–117 tok/s 3090 MTP results
are upstream claims under specific prompt/profile conditions, not local promises.

No CPU/expert offloading or unified-memory spill is silently enabled. Supporting
a new offload recipe would require a separate adapter, loader/RAM/topology checks,
and measured correctness/performance validation.

---

## Frontends: change the command, keep the model idea

### Claude Code

```bash
claude-local qwen3.8:27b
claude-local qwen3.8:27b --resume
claude-local nemotron-3.5-lightning qwen3.6:35b qwen3.8:27b --resume
```

`claude-local` maps one to four positional models onto Haiku/Sonnet/Opus/Fable,
starts the needed local backends, injects local subagents, and passes normal
Claude Code flags through, with validation of context-policy overrides.

It verifies live llama.cpp **per-slot capacity**, derives explicit Claude
auto-compaction/output budgets, and checks the full native-tokenized request
before inference. Auto-compaction alone cannot prevent every oversized tool
result or resumed transcript. See [context budgeting and recovery](CLAUDE_LOCAL.md#context-budgeting-and-auto-compaction)
for version requirements, isolated settings, and safe overrides.

### Hermes Bot Mode

```bash
hermes-local qwen3.8:27b
hermes-local nemotron-3.5-lightning qwen3.6:35b qwen3.8:27b
```

Hermes creates durable Pushbutton manager/fast/coder/reviewer/deep Bot profiles.
Use the Desktop UI to delegate work between the Bots; their memory/profile state
persists while the local model endpoints are refreshed on each launch.

### RAG/chat models on a stock RTX 3090 (24 GiB)

Use one model at a time and start with a 65,536-token slot:

```bash
hermes-local 'gemma4:26b@context=65536,quant=Q4_K_M'
hermes-local 'gemma4:12b@context=65536,quant=Q6_K'
hermes-local 'qwen4:35b-a3b@context=65536,quant=IQ4_XS'
```

These selectors use text-only instruction-tuned GGUFs, embedded chat templates
and the existing context/slot planner, with Q8 KV defaults. The planner also
offers lower-memory quantizations; no model-specific speed or tool-use score
is claimed from local testing. Run `pushbutton-select --frontend hermes-local
MODEL --context 65536 --plan-only` first to check live free VRAM.

Qwen4 is **experimental**. Its IQ4_XS artifact is approximately 32 GB on disk
including the PLE lookup table; the GPU planner conservatively budgets 20 GiB
of resident weights before KV/buffers, using mmap and lazy PLE loading with the
lookup table on CPU/disk, not CPU expert offload or unified-memory spill.
A fast local SSD and current upstream llama.cpp (Qwen4 support merged
December 3, 2026) are required. If free VRAM is insufficient, try IQ3_XXS;
do not force a fit. Disk checks still include both shards and the reserve.
The CPU planner conservatively charges all weights. A cached llama.cpp build
that predates the new architectures must be refreshed with
`CLAUDE_LOCAL_REBUILD=1 hermes-local ...` (or `--update-engine` for the generic
instance). GPU estimates assume default sliding-window allocation for Gemma and
lazy table loading for Qwen4; they are not measured allocation guarantees.

Sources: [Gemma 26B GGUF](https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF),
[Gemma 12B GGUF](https://huggingface.co/bartowski/gemma-4-12B-it-GGUF),
[Qwen4 GGUF and lazy-load recipe](https://huggingface.co/stealth-model/Qwen4-35B-A3B-GGUF),
[upstream Qwen4 support](https://github.com/ggml-org/llama.cpp/pull/33626).

### Qwen Code

```bash
qwen-local qwen3.8:27b --agents 1
qwen-local qwen3.8-flash-next --agents 2
```

Qwen Code uses native Agent Team/subagent model assignments. With one model and
`--agents N`, Pushbutton creates N independent model replicas when hardware permits.

### OpenCode

```bash
opencode-local qwen3.8:27b --agents 1
opencode-local qwen3.8-flash-next --agents 2
```

OpenCode gets a primary Pushbutton orchestrator and independent subagents bound
to the planned local endpoints.

### DeepSeek Harness

```bash
deepseek-local qwen3.8:27b --agents 1
deepseek-local qwen3.8-flash-next --agents 2
```

The DeepSeek Harness frontend uses the Pushbutton replica pool through a local
OpenAI-compatible router.

### mini-SWE-agent

Interactive single trajectory:

```bash
mini-swe-local qwen3.8:27b --agents 1
```

True parallel independent trajectories/race:

```bash
mini-swe-local qwen3.8-flash-next --agents 2 \
  --swarm "Fix the failing tests, implement the repair, and verify it."
```

mini-SWE is not a nested-subagent frontend; `--swarm` deliberately launches one
independent mini-SWE trajectory per planned backend.

---

## Replica-aware multi-GPU examples

### 8x V100 32 GB: recommended two-agent high-end layout

```bash
qwen-local qwen3.8-flash-next --agents 2
```

Target placement: 4 V100s + 4 V100s.

The same hardware plan can be used with another supported coder frontend by
changing the command name:

```bash
opencode-local qwen3.8-flash-next --agents 2
deepseek-local qwen3.8-flash-next --agents 2
```

### 8x V100 32 GB: recommended four-agent heterogeneous layout

```bash
qwen-local \
  qwen3.8-flash-next \
  qwen3.8:27b \
  qwen3.6:35b \
  nemotron-3.5-lightning \
  --agents 4
```

Target placement: 4 + 1 + 1 + 1 GPUs, deliberately preserving one V100 for
other work. The planner treats tiny quant-quality differences as less important
than preserving a useful spare GPU when quality is otherwise close.

### 8x V100 32 GB: two different large models

DeepSeek + Flash-Next:

```bash
qwen-local deepseek-v4-flash qwen3.8-flash-next --agents 2
```

GLM + Flash-Next:

```bash
qwen-local glm-5.3-flash qwen3.8-flash-next --agents 2
```

These are large-model alternatives, not additions to the four-agent mixed
layout: each large model can consume roughly four 32 GB V100s at the selected
full-context profile.

### Explicit GPU pins and per-model VRAM leases

Placement constraints can be attached directly to each model selector:

```bash
qwen-local \
  'qwen3.8:27b@gpu=0,vram=16G' \
  'qwen3.6:35b@gpu=1,vram=16G' \
  --agents 2
```

On a 2x RTX 3090 24 GB system this pins the first model to physical GPU 0 and
the second to GPU 1 while exposing only 16 GiB/card to each model planner. At
256K context the current catalogue chooses `IQ3_XXS` for Qwen3.8-27B and
`UD-IQ3_XXS` for Qwen3.6-35B. The remaining roughly 8 GiB/card stays available
to other work such as training.

Preview the selection without building llama.cpp or downloading weights:

```bash
qwen-local \
  'qwen3.8:27b@gpu=0,vram=16G' \
  'qwen3.6:35b@gpu=1,vram=16G' \
  --agents 2 --plan-only
```

For an exact multi-GPU placement use `+` between physical GPU indices:

```bash
qwen-local 'qwen3.8-flash-next@gpu=0+1+2+3,vram=30G' --agents 1
```

`vram=` is a per-selected-GPU lease. CUDA unified-memory spill remains disabled.
After a capped llama.cpp server loads, Pushbutton also reads that process's
actual allocation from `nvidia-smi`; if it exceeds the lease, the server is
terminated rather than silently taking the reserved memory.

Persistent defaults live at `~/.config/pushbutton-local/placement.json` by
default (override with `--placement-config FILE` or `PUSHBUTTON_PLACEMENT_CONFIG`):

```json
{
  "models": {
    "qwen3.8:27b": {"gpus": [0], "vram_limit": "16G"},
    "qwen3.6:35b": {"gpus": [1], "vram_limit": "16G"}
  }
}
```

With that file present the equivalent launch is simply:

```bash
qwen-local qwen3.8:27b qwen3.6:35b --agents 2
```

Inline `@gpu=` / `@vram=` values override persistent defaults for that launch.

---

## Current model families

The hardware-aware local planner currently knows these selectors:

| Selector | Intended use |
|---|---|
| `gemma4:26b` | Gemma 4 26B-A4B instruction-tuned RAG/chat MoE |
| `gemma4:12b` | Gemma 4 12B instruction-tuned RAG/chat |
| `qwen4:35b-a3b` | Experimental Qwen4 MoE, lazy PLE lookup on SSD |
| `ornith-1.5:9b` | Small dense coder; GGUF joint placement |
| `qwen3.5:9b` | Small hybrid coding/reasoning model; GGUF metadata-resolved Q4 |
| `granite4.2:8b` | Tool-calling/coding assistant; GGUF metadata-resolved Q4 |
| `mellum2` | JetBrains Mellum2 Instruct, 12B total / 2.5B active MoE |
| `qwen3:8b` | Reasoning/code generation; GGUF metadata-resolved Q4 |
| `qwen2.5-coder:7b` | Instruct code editing/completion; shorter native context |
| `granite4.2:3b` | Lightweight assistant; GGUF metadata-resolved Q4 |
| `ornith-1.5:35b-a3b` | MoE coder; GGUF joint placement |
| `qwen3.8-flash-next` | Highest-end local coding agent; multi-GPU |
| `qwen3.8:27b` | Strong dense coder; excellent single 24/32 GB GPU target |
| `qwen3.6:35b` | Fast MoE coder; excellent V100/3090 target |
| `nemotron-3.5-lightning` | Fast alternate/orchestrator model |
| `deepseek-v4-flash` | Large high-quality agent model; multi-GPU |
| `glm-5.3-flash` | Large alternate agent model; multi-GPU/forked llama.cpp path |

Aliases such as `q38`, `q36`, `nemotron`, `deepseek`, and `glm` are also accepted.
Pushbutton chooses the actual quant based on live free VRAM and the requested
worker layout.

Ornith aliases `ornith`, `ornith-9b`, and `ornith-35b` are also accepted.
Its GGUF profiles use conservative memory estimates and the embedded chat
template. FIT does not validate GPU execution or speed; vendor capability
benchmarks remain upstream hints, not local measurements. Ornith 397B remains
catalog-only because it has no concrete GGUF planning profiles.

---

## Build/state and model-cache locations

The locations are independently configurable:

- `PUSHBUTTON_DIR` — repository/bootstrap install root
- `CLAUDE_LOCAL_STATE` — builds, private CUDA/GCC, llama.cpp source/builds, logs,
  plans, frontend state
- `CLAUDE_LOCAL_CACHE` — downloaded GGUF/model cache

Example:

```bash
export PUSHBUTTON_DIR=/mnt/fast/pushbutton
export CLAUDE_LOCAL_STATE=/mnt/fast/pushbutton-state
export CLAUDE_LOCAL_CACHE=/mnt/models/pushbutton-llama
```

Then run any frontend normally:

```bash
qwen-local qwen3.8:27b --agents 1
```

Installed `claude-local` additionally accepts:

```bash
claude-local qwen3.8:27b \
  --local-state /mnt/fast/pushbutton-state \
  --local-cache /mnt/models/pushbutton-llama
```

`--local-cache` is also accepted by the replica-aware coder launcher. For a
single convention that works across all coder frontends, the environment
variables are recommended.

---

## Web search / MCP

### Claude Code local models

The installed `claude-local` command creates an isolated MCP configuration with
Exa's hosted MCP endpoint on first use and preserves it on subsequent launches. Local Qwen, Nemotron,
DeepSeek and GLM models therefore get provider-neutral web search and page fetch
inside Claude Code without relying on Anthropic's hosted WebSearch service.

Built-in `WebSearch` and `WebFetch` are disabled for local sessions; the model is
instructed to use the exact connected MCP tool names. Startup discloses the
selected server names and the persistent config path (normally
`~/.local/share/pushbutton/claude-local/web-mcp.json`). Check `/mcp` for a connected
`pushbutton-web` server and use its advertised search/fetch tools.

**Change the backend:** edit the disclosed JSON and restart. The launcher does
not overwrite it. Alternatively, use `--local-web-config /absolute/path/web.json`
before ordinary Claude flags, or set `CLAUDE_LOCAL_WEB_CONFIG` persistently in
your shell environment. Supply a Claude-compatible `mcpServers` configuration
for Exa, Tavily, or a SearXNG MCP adapter; a plain SearXNG HTTP endpoint is not an
MCP server. Keep provider credentials out of source control and prefer the
provider's environment/credential mechanism.

If an old transcript keeps calling `web_search`, start a fresh session with a
handoff summary. The gateway rejects unsupported web calls immediately with MCP
recovery guidance instead of replaying slow inference or suggesting a temporary
outage. Other tool schemas remain strictly validated.

Claude may still ask permission for the MCP search tool. Choose **“Yes, and don't
ask again”** only for the specific read-only search tool and directory you trust.
This consent is separate from backend selection and can be reviewed with
`/permissions`; the launcher does not automatically approve MCP tools. Local
Claude settings/session storage is isolated under the local state directory, so
changing that directory may require consent again.

Disable the automatic web MCP layer for a session with:

```bash
claude-local qwen3.8:27b --local-no-web
```

This does not enable hosted WebSearch/WebFetch. You may still supply custom MCP
tools with Claude's `--mcp-config` flag. For Anthropic's built-in web services,
use a supported Anthropic API deployment outside the local launcher; it never
falls back to the cloud.

### Qwen Code local models

The installed `qwen-local` command automatically loads a Qwen Code system-default
configuration for Exa MCP and restricts it to the read-only/default search and
page-fetch tools (`web_search_exa`, `web_fetch_exa`).

This matters because Qwen Code's built-in server-side web search is not enabled
for arbitrary local model endpoints; MCP is the portable path.

Hermes has its own native web-search/extraction configuration. OpenCode likewise
has native web search/fetch support; those frontends do not require the Qwen or
Claude MCP shim.

---

## Local Claude timeout / streaming policy

Local inference has very different latency from Anthropic's hosted API. A large
prompt on one RTX 3090 or V100 can spend substantial time in prompt processing,
and several Claude subagents can otherwise queue behind a single `llama-server
-np 1` backend.

The installed `claude-local` wrapper therefore defaults to:

- a 30-minute Claude API request budget
- a 15-minute stream-idle budget
- only two API retries instead of repeatedly replaying an expensive local request
- local subagent stall budget of 30 minutes
- Claude tool-use concurrency defaults to the minimum configured slot count across routed models
- one safe gateway retry only before an SSE response is committed downstream

These can all be overridden with the corresponding Claude Code environment
variables (`API_TIMEOUT_MS`, `CLAUDE_STREAM_IDLE_TIMEOUT_MS`,
`CLAUDE_CODE_MAX_RETRIES`, `CLAUDE_CODE_MAX_TOOL_USE_CONCURRENCY`, etc.).
`CLAUDE_CODE_MAX_TOOL_USE_CONCURRENCY` limits client-side tool use; it does not
increase backend capacity or strictly serialize every API request. Local agent
teams can also compete for the same backend.

When `claude-local` detects Auto permission mode from the command line or settings,
it warns before downloading/building models and offers to continue in Auto mode,
continue without local agent teams, switch this launch to `default` or
`acceptEdits`, or cancel. Auto mode keeps its classifier checks, but when any
routed model has one slot, classifier requests may queue and hit a timeout.
`default` retains interactive permission prompts; `acceptEdits` auto-approves
edits while other permission checks still apply. Neither choice bypasses
permissions. In a non-interactive Auto launch, setup stops when any routed
model has one slot unless you pass `--local-allow-single-slot-auto` to
acknowledge the risk. Explicit `--permission-mode default` and
`--permission-mode acceptEdits` avoid Auto's classifier request.

If you use Claude Code's `auto` permission mode on a slow single-GPU local model,
remember that auto mode itself uses model-classified background safety checks.
`default` or `acceptEdits` avoids adding that classifier traffic when you do not
need it.

`claude-local` sets `CLAUDE_CODE_AUTO_MODE_SERVER=0` by default because its local
gateway cannot run Anthropic's server-side classifier. Auto mode still works
using Claude Code's own classifier requests, but does not get the no-charge
server-side checks. Set `CLAUDE_CODE_AUTO_MODE_SERVER=1` to override this for a
gateway that implements those checks; the setting is scoped to the `claude-local`
launch and is not saved in Claude Code configuration.

For a single RTX 3090, a smaller context is often a better responsiveness/reliability
tradeoff than allocating 262K merely because it fits:

```bash
claude-local qwen3.8:27b \
  --local-context 131072
```

The client budget is derived automatically from verified backend capacity.
With a 131,072-token slot, defaults are a 114,688-token custom-model window,
106,496-token compaction window and 8,192-token output budget, plus reserves.
Claude Code 2.1.221+ and native llama.cpp Anthropic counting are required.
Settings/sessions are isolated under `$CLAUDE_LOCAL_STATE/claude-config`;
ordinary user/project settings (including permission customizations) are not loaded.

`147023 > 131072` is a context-budget error, **not a network error**.
The old client-budget ≤ requested-context check was insufficient.
Lowering a threshold does not retroactively fix an oversized saved transcript:
even `/compact` may fail. Start a **new session** with a saved handoff summary,
without `--resume`/`--continue`; only use a temporary larger backend when its
model/hardware fit has been verified. Do not blindly increase context or VRAM.

---

## What Pushbutton automates

On the current NVIDIA/Linux path it can:

- inventory each NVIDIA GPU and current free VRAM
- account for compute capability and PCIe link capability
- choose curated model quants and KV/cache profiles
- plan disjoint multi-model placements before launching anything
- preserve independent replicas for true agent concurrency
- build CUDA llama.cpp for the selected GPU architectures
- provision a private CUDA toolkit/nvcc and compatible GCC when needed
- share the on-disk GGUF cache across sessions/frontends
- select free ports and isolate frontend/runtime state
- stream model-load/download/server status to the terminal
- inject local Claude subagents, Qwen Agent Team definitions, OpenCode subagents,
  DeepSeek replica routing, or mini-SWE swarm workers
- provide web search/fetch through MCP or the frontend's native tools

CUDA unified-memory spill remains disabled by default; the planner should choose
something that actually fits rather than silently turning VRAM pressure into a
very slow CPU/RAM fallback.

---

## CPU-only and multi-CPU hosts (Xeon Phi, AVX-512, VNNI, AMX, EPYC, ARM)

When no working NVIDIA GPU is found, `pushbutton`, `claude-local` and `coder-local`
automatically deploy every model on the CPU (set `PUSHBUTTON_DISABLE_CPU_FALLBACK=1`
to fail instead). `lib/cpu_platform.py` handles the CPU-specific work:

- **Detection**: `/proc/cpuinfo` and sysfs NUMA nodes. It identifies the CPU family
  (KNL/KNM, Haswell, Skylake-SP, Cascade Lake, Cooper Lake, Ice Lake, Sapphire/Emerald/Granite
  Rapids, Zen 2–5, Neoverse, Apple), sockets, physical cores, NUMA layout, and
  MCDRAM/HBM in flat mode (CPU-less NUMA nodes) or cache mode.
- **Build**: a llama.cpp CPU build per ISA (`build-cpu-<tier>-<hash>`) that enables exactly
  the extensions the host reports: AVX2/FMA/F16C, AVX-512, AVX-512 VNNI (Cascade Lake+),
  AVX-512 BF16, AVX-VNNI, and AMX (Sapphire Rapids+). KNL/KNM lack AVX-512 BW/VL/DQ, so
  they use the AVX2 kernels with `-mtune=knl`. For binaries shared across different hosts,
  `PUSHBUTTON_CPU_BUILD=portable` builds every variant with runtime dispatch.
- **Quant choice**:
  - With MCDRAM/HBM, the best-quality quant whose weights and KV fit the on-package
    memory (flat mode), or whose weights fit the MCDRAM cache (cache mode).
  - Otherwise, the best-quality quant estimated to reach the decode target (`min_tps`,
    default `pushbutton_policy.MIN_DECODE_TOK_S`, 25 tok/s), falling back to the fastest high-quality quant.
- **Launch strategy**:
  - On a Phi in flat mode: `numactl --membind=<MCDRAM node>` with `--no-mmap`.
  - On multi-socket hosts: `--numa distribute`/`isolate`.
  - With several instances: one NUMA node group each.
  - Physical-core thread counts (with SMT batch threads on KNL), and optional
    `--no-mmap`/`--mlock`.
- **Measured over estimated**: once `pushbutton-cpu-bench` has measured a model on an
  identical host layout, the planner uses the fastest measured strategy.

```bash
python3 lib/cpu_platform.py detect                 # what was detected, build flags, capacities
python3 lib/cpu_platform.py plan qwen3.6:35b       # quant, strategy and tok/s estimate on this host
./pushbutton-cpu-bench qwen3.6:35b                 # benchmark every applicable strategy
./pushbutton-cpu-bench --summarize                 # regenerate benchmarks/cpu/RESULTS.md
```

Estimated load time and PP/TG at 0/4K/16K/32K context depth for 21 reference CPUs and every
CPU-planned model are in [benchmarks/cpu/ESTIMATES.md](benchmarks/cpu/ESTIMATES.md).
Measured strategy benchmarks are in [benchmarks/cpu/RESULTS.md](benchmarks/cpu/RESULTS.md).
Install `numactl` for NUMA/MCDRAM binding. Without it, the launchers start unbound and
print a warning.

---

## Telemetry

On first interactive run, `pushbutton` shows the full disclosure and disclaimer
(`pushbutton_metrics.CONSENT_TEXT`) and asks `Enable telemetry? [Y/n]`. Pressing Enter enables it.
Non-interactive first runs never enable telemetry silently. Users who opted in under an older
disclosure are asked again, and nothing is queued or uploaded until they answer. Change your
choice at any time with `--telemetry-on` / `--telemetry-off`; opting out also clears the queue.

When enabled, compact records are queued locally and uploaded **at most once every 5
minutes**. This limit is enforced across processes with a file lock, and failed attempts
also back off. Records contain:
- model weight load time;
- PP and TG tok/s at each context depth;
- model, quant and backend;
- hardware type: GPU names, or CPU model/family/ISA tier, MCDRAM mode and launch strategy.

Records never contain prompts, outputs, usernames, hostnames or paths.

Where the data goes:

| stage | where | contents |
|---|---|---|
| ingest | always-on relay ([telemetry/worker](telemetry/worker), Cloudflare Worker) or self-hosted `pushbutton-telemetry-collector` | adds receive time and a **keyed hash of the sender IP**; the raw IP is never stored |
| raw store | a **private** GitHub data repository | hashed records, readable only by maintainers |
| public | GitHub Pages benchmark dashboard built by `telemetry/aggregate.py` | anonymized aggregates only: medians per model/quant/hardware/strategy/depth, shown only when ≥3 contributors share a group |

The client sends to `upload_url` in `~/.config/pushbutton-local/telemetry.json` (set with
`--telemetry-url`), `PUSHBUTTON_TELEMETRY_UPLOAD_URL`, or `pushbutton_metrics.DEFAULT_UPLOAD_URL`
once the maintainers' relay is deployed. With no URL, records stay queued. Setup is in
[telemetry/README.md](telemetry/README.md).

---

## Diagnostics

```bash
claude-local doctor
claude-local models
```

Local logs live under:

```text
$CLAUDE_LOCAL_STATE/logs/
```

(default `~/.local/share/pushbutton/claude-local/logs/`).

If Claude reports a dropped/incomplete stream after updating, inspect actual
backend errors with:

```bash
grep -Ei 'error|fatal|failed|cuda|out of memory|oom' \
  "${CLAUDE_LOCAL_STATE:-$HOME/.local/share/pushbutton/claude-local}"/logs/*.log \
  | tail -100
```

A remaining incomplete stream accompanied by CUDA/OOM/fatal lines is a backend
failure rather than a Claude timeout. Reduce context or let a future automatic
replan choose a lower-memory profile; do not keep increasing client timeouts for
an unhealthy backend.

---

## General / legacy installer

### Normal-use PP/TG visibility

Requests through `pushbutton-broker` record the backend's actual
`timings.prompt_per_second` and `timings.predicted_per_second` when supplied,
including the final event of streaming responses. PP can also be derived from
backend processed-token counts and prefill duration. TG uses the reported rate,
since decode-step counting differs between backend versions.
This performs no extra inference or depth sweep.

Each request produces a `performance` line in the broker log and a sanitized record in
`~/.local/share/pushbutton/runtime/observations/YYYY-MM-DD.jsonl`
(`PUSHBUTTON_RUNTIME_DIR` overrides the metrics directory). Records include `pp`, `tg`,
`pp_method`, `tg_method`, `prompt_ms`, `predicted_ms`, `prompt_processed_tokens`,
`cached_tokens` when reported, prompt depth and concurrency at admission.
Prompt depth is the full input token count, not the uncached suffix processed by PP;
concurrency is not a continuous trace of backend occupancy.

Backends without phase timings retain explicitly labeled `broker-ttft` /
`broker-stream` estimates for streaming requests. Non-streaming responses without
timings have unavailable rates, rather than treating response delivery as token generation.
No prompt or output text is persisted in these observations. With telemetry enabled,
the same numeric metadata is queued for upload; the deployed community dashboard
keeps depth, concurrency and measurement methods separate.

The original all-in-one installer remains available for Ollama, Apple Silicon,
ROCm, CPU, Docker, benchmarking and network-node workflows:

```bash
curl -fsSL https://raw.githubusercontent.com/StewartSethA/PushbuttonLocalCoders/main/install.sh | bash
```

The new replica-aware coder path is NVIDIA/Linux-first. On Linux hosts without an NVIDIA GPU,
it deploys on the CPU automatically (see above).

---

## Requirements

For the new local coder path:

- Linux
- working NVIDIA driver / `nvidia-smi`, or CPU-only (automatic fallback; `numactl`
  recommended on NUMA and Xeon Phi hosts)
- `bash`, `curl`, `git`, Python 3
- CUDA toolkit/nvcc do **not** have to be preinstalled; Pushbutton can provision
  a compatible private toolchain

Frontend-specific CLIs are installed automatically when practical.

---

## Download Speed

`claude-local`, `coder-local`, and `hermes-local` download model weights before
starting llama.cpp, with live download progress in the terminal. They use
**aria2c** automatically: up to four simultaneous files and three connections
per file, with resumable chunks. On Linux, a missing aria2c triggers a silent,
non-interactive apt/dnf installation attempt (bounded to 30 seconds plus cleanup).
No password prompts or manual installation are required. If installation or the
parallel download fails, the launcher falls back to the Hugging Face CLI,
automatically installing it in a private runtime virtual environment if needed.

Use `--no-parallel` to skip aria2c and its installation, for example:

```bash
claude-local qwen3.8:27b --no-parallel --local-cache /mnt/models
```

Parallel downloads can substantially improve throughput, but **5–10× is not
guaranteed**: network speed, Hugging Face rate limits, and storage matter.
Metadata and disk-space validation still apply in sequential mode. Network,
authentication, or disk errors are reported rather than starting a server with
incomplete weights. See [STORAGE.md](STORAGE.md) for storage and resume details.

## License

MIT


### One-command acceptance tests

Run the installer with `--ollama-fleet qwen4 --gpus 16 --context auto --mtp 3 --approval-slots 2 --approval-context 65536 --protect-processes --self-test` on an idle NVIDIA host. It starts a test fleet, checks routing, tool calls, parallel inference, throughput, file-backed memory, real Hermes delegation and actual long-context retrieval, then tears down. Vision is checked only when the loaded model advertises it. Use `--test-context 65536` for a shorter long-context check; the default tests the configured window. A million-token run requires explicit context and sufficient memory. The per-run report stays in the fleet log directory. On macOS, `bash test-mac-claude.sh` restarts the user's Ollama app, checks real native Anthropic overlap and resumes Claude with its client-side classifier enabled. It does not prove actual classifier verdicts until a guarded tool is exercised in Claude.

For a single invocation including optional stages, run `curl -fsSL https://raw.githubusercontent.com/StewartSethA/PushbuttonLocalCoders/main/test-fleet.sh | bash -s -- --full`. The full test runs the 16-GPU fleet, single-GPU sharing, tuned batch, explicit 1M, and vision stages sequentially (vision may download a separate ~31 GB model; requires 40 GiB free unless already cached). Omit `--full` for the core 16-GPU suite. The Mac script also runs a nonpersistent headless Auto-mode Bash smoke test with `classifyAllShell` requested, then resumes the original session only on successful tool execution. It reports separately when explicit classifier decision logs cannot be recognized.

On macOS, launch the acceptance script with terminal stdin intact: `p=$(mktemp) && curl -fsSL https://raw.githubusercontent.com/StewartSethA/PushbuttonLocalCoders/main/test-mac-claude.sh -o "$p" && bash "$p"`. This allows interactive Claude to inherit the original terminal descriptors. When piped into bash, the script instead prints the direct resume command after testing, avoiding the Bun kqueue failure observed with reopened `/dev/tty` descriptors. No server restart is necessary just to resume after a passing test.


For custom diagnostics that import Hermes internals, use `hermes-python SCRIPT [ARGS...]` instead of system `python3`. The helper locates the PM-committed dependency environment (or a legacy venv when no committed selection exists), verifies `ruamel.yaml` and the actual Hermes approval API, and preserves the active session's `HERMES_HOME`. It never installs Python packages or changes project Python. Use `hermes-python --runtime-path` for the selected executable. In shell test harnesses preserve the Python exit status across cleanup; do not end a failed test with an unconditional success marker.


Interactive Hermes fleet state now survives normal exits and failed launches. New sessions are isolated under `~/.local/state/pushbutton/hermes-fleets/` (or `PUSHBUTTON_FLEET_STATE_DIR`). To choose a stable private directory, add `--fleet-home "$HOME/.local/state/pushbutton/hermes-main"`. Restart with the same model/fleet flags and directory plus `--resume latest` (or the actual session ID). Existing unrelated directories are rejected, a per-directory lock prevents concurrent use, and saved JSON settings and denial rules are retained while fleet endpoints are refreshed. If Hermes has rewritten the config in non-JSON YAML, the launcher refuses to overwrite it and reports the path. Automated `--self-test` still uses disposable state. This does not recover already-deleted old temporary sessions.


### Context-budget recovery

The capacity proxy rejects oversized inputs without modifying history and returns an OpenAI-compatible `error.code: context_length_exceeded` and measured/estimated input budget metadata. Hermes recognizes this code and the `Maximum context length exceeded` message as an overflow requiring its own context-compression recovery, rather than a malformed request. Tokenizer/capacity-validation failures are reported separately and do not falsely claim an overflow. The proxy does not compact or truncate messages, raise the physical context, or reduce the configured output reserve. If compaction cannot fit an exceptionally large current tool result, reduce that result (read in chunks) or manually compact the conversation. Restart the managed launcher/proxy to load the updated error contract.
