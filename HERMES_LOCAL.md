# Pushbutton Hermes Bot Mode

`hermes-local` automatically selects a local backend. A working visible NVIDIA
GPU on Linux uses the existing hardware-aware CUDA llama.cpp stack and GGUF
planner. macOS and other hosts use native Ollama (Metal/MLX-capable runtime on
Apple Silicon, CPU or other GPU hardware supported by Ollama elsewhere). Use
`--ollama` to force the native path. Fleet orchestration is optional, enabled by
`--ollama-fleet`; it remains a separate NVIDIA/Linux implementation.

Hermes keeps its normal durable profiles, sessions, memories, skills and routines
under `~/.hermes/`. Both ordinary backends use the same profile names.

## Install and run

In your project directory, on macOS or Linux:

```bash
bash <(curl -fsSL https://raw.githubusercontent.com/StewartSethA/PushbuttonLocalCoders/main/install-hermes-local.sh) qwen3.8:27b --tui
```

Subsequent launches and resumption:

```bash
export PATH="$HOME/.local/bin:$PATH"
hermes-local qwen3.8:27b --tui
hermes-local qwen3.8:27b --tui --resume
```

The native path also remembers its last model selection, allowing
`hermes-local --tui --resume` without a model argument. `--select` prompts for
Ollama tags on native hosts and opens the hardware-aware model selector on CUDA.
`--desktop` and `--cli` remain available. To resume in a terminal, use `--tui`
(default for native resume) or `--cli`. Desktop has its own session picker.

Native Ollama uses the ordinary shared model store, a private loopback daemon,
and one loaded model at a time. It installs Ollama in user space if absent and
never restarts the existing system or desktop Ollama daemon. Model tags are
Ollama registry tags, not CUDA-specific GGUF selectors; `--local-cache` selects
an alternate Ollama model store and `--slots` selects daemon parallelism. The
native path intentionally stops its owned daemon when the terminal session ends;
for Desktop it stays alive in the launching terminal until Ctrl-C. It does not
support the CUDA `--local-keep-servers` switch. Sessions and model files survive.

`--context auto` (native default) chooses a conservative context tier; for the
known `qwen3.8:27b` model on sufficient unified/host memory the native 262144-token
window is attempted first, then smaller tiers if the real inference/context probe
fails. Other models start at 65536 tokens. Use `--context N` / `--local-context N`
to explicitly choose a context of at least 64000 tokens; an explicit context is
never silently reduced. The launcher tests the actual local OpenAI-compatible
route and reads the running model's context from Ollama before starting Hermes.
On Apple Silicon it also checks reported GPU residency. Hardware fit and speed
still depend on the selected tag, quant, available memory and Ollama version.

Optional research fleet (Linux/NVIDIA):

```bash
hermes-local qwen3.8:27b --ollama-fleet --gpus 4 --context auto --tui
```

The original `hermes-local --ollama-fleet MODEL ...` spelling remains supported.
Fleet persistence and fleet session homes are only needed for fleet-specific
workflows, not ordinary sessions.

## Models

The positional model mapping intentionally matches `claude-local`:

```text
1 model : Haiku = Sonnet = Opus = Fable
2 models: Haiku = #1, Sonnet/Opus/Fable = #2
3 models: Haiku = #1, Sonnet = #2, Opus/Fable = #3
4 models: Haiku, Sonnet, Opus, Fable respectively
```

Examples:

```bash
hermes-local qwen3.6:35b

hermes-local nemotron-3.5-lightning qwen3.6:35b

hermes-local \
  nemotron-3.5-lightning \
  qwen3.6:35b \
  qwen3.8:27b
```

For native Ollama, supply an installed/pullable Ollama tag. CUDA built-ins are the same catalogue as `claude-local`:

- `qwen3.6:35b`
- `qwen3.8:27b`
- `nemotron-3.5-lightning`
- `glm-5.3-flash`

## Bot roster

The first launch creates durable Hermes profiles. With the default prefix they are:

- `pushbutton-manager` — project-manager / orchestrator; Sonnet-role model
- `pushbutton-fast` — reconnaissance / triage; Haiku-role model
- `pushbutton-coder` — implementation; Sonnet-role model
- `pushbutton-reviewer` — correctness / regression review; Opus-role model
- `pushbutton-deep` — architecture / difficult debugging; Fable-role model

The launcher updates the model endpoint/configuration required to reach the selected local backend. Hermes memory, sessions, skills, routines, and user-edited `SOUL.md` files remain durable between launches.

Profile descriptions are populated so Hermes Kanban/decomposition can route work by role. The manager profile is configured as the Kanban orchestrator and defaults unmatched work to the coder profile.

## Frontends

Desktop Bot Mode is the default:

```bash
hermes-local qwen3.6:35b
```

Hermes TUI:

```bash
hermes-local qwen3.6:35b --tui
hermes-local qwen3.6:35b --tui --resume
```

Classic Hermes CLI:

```bash
hermes-local qwen3.6:35b --cli
hermes-local qwen3.6:35b --cli --resume
```

## Notes

`hermes-local` deliberately keeps the default model route local. It does not silently sign into ChatGPT, Claude, Nous Portal, OpenRouter, or any other cloud provider.

You can still configure a Hermes profile manually to use Codex OAuth or another cloud provider after the local Bot roster exists. That is separate from the Pushbutton local model mapping.

The current llama.cpp backends use `-np 1`. Distinct model servers can run concurrently, but multiple Hermes Bots sharing one model backend may serialize inference. A future scheduler improvement can replicate a model or raise parallel slots automatically when spare GPUs and KV-cache headroom make that worthwhile.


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

