# Pushbutton Hermes Bot Mode

`hermes-local` runs Hermes Desktop Bot Mode on the same hardware-aware local llama.cpp stack used by `claude-local`.

It shares:

- CUDA/toolchain state under `~/.local/share/pushbutton/claude-local`
- llama.cpp builds under the same state directory
- GGUF downloads under `~/.cache/pushbutton/llama`
- the same model catalogue, quant selection, context sizing, GPU placement, and V100/A100/RTX hardware planning

Hermes itself keeps its normal durable profiles, sessions, memories, skills, and routines under `~/.hermes/`.

## Install

After merge:

```bash
curl -fL https://raw.githubusercontent.com/StewartSethA/PushbuttonLocalCoders/main/install-hermes-local.sh \
  | bash -s -- --system qwen3.6:35b
```

During development:

```bash
curl -fL https://raw.githubusercontent.com/StewartSethA/PushbuttonLocalCoders/refs/heads/feature/hermes-bot-frontend/install-hermes-local.sh \
  | PUSHBUTTON_REF=feature/hermes-bot-frontend bash -s -- \
    --system qwen3.6:35b
```

Subsequent launches:

```bash
hermes-local qwen3.6:35b
```

The default frontend is Hermes Desktop. Bot Mode is built into current Hermes Desktop and enabled by default.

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

Supported built-ins are the same catalogue as `claude-local`:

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

The launcher updates only the model endpoint/configuration required to reach the current local llama.cpp servers. Hermes memory, sessions, skills, routines, and user-edited `SOUL.md` files remain durable between launches.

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

