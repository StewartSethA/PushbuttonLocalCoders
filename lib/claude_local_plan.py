#!/usr/bin/env python3
"""Hardware-aware model and GPU planner for claude-local.

No third-party Python dependencies. The planner treats VRAM as a hard resource:
concurrently served model instances receive disjoint GPU sets. A single model is
placed on the freest viable GPU set, with system-aware maximum PCIe link
capability as the next placement tie-breaker. Multiple requested models are
planned jointly before any server is started so an early assignment cannot
strand a later model.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from typing import Iterable

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pushbutton_capacity as capacity

MIB_PER_GIB = 1024


@dataclass(frozen=True)
class GPU:
    index: int
    name: str
    total_mib: int
    free_mib: int
    compute_cap: str = ""
    pci_bus: str = ""
    # pcie_gen/width are the maximum possible link for this GPU in this system,
    # not the instantaneous idle link state. NVML documents max generation as
    # system-aware (e.g. a Gen2 GPU in a Gen1 slot reports Gen1).
    pcie_gen: int = 0
    pcie_width: int = 0
    pcie_current_gen: int = 0
    pcie_current_width: int = 0

    @property
    def free_gib(self) -> float:
        return self.free_mib / MIB_PER_GIB

    @property
    def link_score(self) -> int:
        return max(1, self.pcie_gen) * max(1, self.pcie_width)

    @property
    def speed_score(self) -> int:
        # Memory bandwidth dominates single-token GGUF decode. This table is
        # deliberately coarse and is only a late placement tie-breaker.
        n = self.name.lower()
        known = [
            ("b200", 8000), ("h200", 4800), ("h100", 3350), ("a100", 1900),
            ("4090", 1008), ("3090", 936), ("v100", 900), ("4080", 717),
            ("4070 ti", 504), ("4070", 504), ("4060 ti", 288), ("4060", 272),
            ("p40", 346),
        ]
        for token, bandwidth in known:
            if token in n:
                return bandwidth
        try:
            major, minor = (int(x) for x in self.compute_cap.split(".", 1))
            return 150 + major * 40 + minor * 5
        except Exception:
            return 200


@dataclass(frozen=True)
class Profile:
    model: str
    display: str
    repo: str
    quant: str
    required_mib: int
    quality: int
    native_context: int = 262144
    kv_k: str = "q4_0"
    kv_v: str = "q4_0"
    batch: int = 512
    ubatch: int = 256
    flash_attn: str = "on"
    template: str = "embedded"  # embedded | qwen-fixed
    build: str = "upstream"     # upstream | glm53
    extra_env: tuple[tuple[str, str], ...] = ()
    note: str = ""
    source_spec: str = ""
    weight_mib: float | None = None
    attention_layers: int | None = None
    kv_width: int | None = None
    kv_key_width: int | None = None
    kv_value_width: int | None = None
    architecture_source: str = ""
    architecture_notes: tuple[str, ...] = ()
    # Curated GPU-only memory assumptions; CPU planning still charges complete files.
    sliding_layers: int = 0
    sliding_kv_width: int = 0
    sliding_window: int = 0
    gpu_weight_mib: float | None = None
    cached: bool = False

    @property
    def hf_spec(self) -> str:
        return self.source_spec or f"{self.repo}:{self.quant}"


ALIASES = {
    "gemma4:26b": "gemma4:26b",
    "gemma4:26b-a4b": "gemma4:26b",
    "gemma4-26b": "gemma4:26b",
    "gemma-4-26b-a4b": "gemma4:26b",
    "gemma4-26b-a4b": "gemma4:26b",
    "gemma-4:26b": "gemma4:26b",
    "gemma4:12b": "gemma4:12b",
    "gemma4-12b": "gemma4:12b",
    "gemma-4-12b": "gemma4:12b",
    "gemma-4:12b": "gemma4:12b",
    "qwen4:35b-a3b": "qwen4:35b-a3b",
    "qwen4:35b": "qwen4:35b-a3b",
    "qwen4-35b": "qwen4:35b-a3b",
    "qwen4-35b-a3b": "qwen4:35b-a3b",
    "qwen4": "qwen4:35b-a3b",
    "q4": "qwen4:35b-a3b",
    "ornith-1.5:9b": "ornith-1.5:9b", "ornith": "ornith-1.5:9b",
    "ornith-1.5": "ornith-1.5:9b", "ornith-9b": "ornith-1.5:9b",
    "ornith-1.5-9b": "ornith-1.5:9b",
    "ornith-1.5:35b-a3b": "ornith-1.5:35b-a3b", "ornith-35b": "ornith-1.5:35b-a3b",
    "ornith-1.5:35b": "ornith-1.5:35b-a3b",
    "ornith-1.5-35b": "ornith-1.5:35b-a3b", "ornith-1.5-35b-a3b": "ornith-1.5:35b-a3b",
    "qwen3.8:27b": "qwen3.8:27b", "qwen3.8-27b": "qwen3.8:27b", "q38": "qwen3.8:27b",
    "qwen3.8": "qwen3.8:27b", "qwen38": "qwen3.8:27b",
    "qwen3.8-flash-next": "qwen3.8-flash-next", "qwen3.8:flash-next": "qwen3.8-flash-next",
    "qwen38-flash-next": "qwen3.8-flash-next", "qwen38next": "qwen3.8-flash-next", "q38next": "qwen3.8-flash-next",
    "qwen3.6:35b": "qwen3.6:35b", "qwen3.6-35b": "qwen3.6:35b", "q36": "qwen3.6:35b",
    "qwen3.6": "qwen3.6:35b", "qwen36": "qwen3.6:35b",
    "nemotron-3.5-lightning": "nemotron-3.5-lightning", "nemotron3.5-lightning": "nemotron-3.5-lightning",
    "nemotron": "nemotron-3.5-lightning", "nemotron-lightning": "nemotron-3.5-lightning",
    "glm-5.3-flash": "glm-5.3-flash", "glm5.3-flash": "glm-5.3-flash", "glm53": "glm-5.3-flash",
    "glm": "glm-5.3-flash",
    "deepseek-v4-flash": "deepseek-v4-flash", "deepseek-v4-flash-0731": "deepseek-v4-flash",
    "deepseek-v4": "deepseek-v4-flash", "deepseek": "deepseek-v4-flash", "dsv4": "deepseek-v4-flash",
}

# required_mib includes model weights, full native context at the listed KV
# quant, compute buffers, and a modest CUDA safety margin. Profiles are ordered
# best quality first. Values are conservative planning envelopes, not promises.
PROFILES: dict[str, tuple[Profile, ...]] = {
    "gemma4:26b": (
        Profile("gemma4:26b", "Gemma 4 26B-A4B IT", "bartowski/google_gemma-4-26B-A4B-it-GGUF", "Q6_K", 34816, 98, native_context=262144, kv_k="q8_0", kv_v="q8_0", attention_layers=5, kv_width=1024, sliding_layers=25, sliding_kv_width=2048, sliding_window=1024, architecture_source="vendor-config:google/gemma-4-26B-A4B-it", architecture_notes=("SWA cache includes window, batch and allocator padding; full-attention layers counted separately",), note="Text-only RAG/chat; stock upstream llama.cpp; SWA estimated"),
        Profile("gemma4:26b", "Gemma 4 26B-A4B IT", "bartowski/google_gemma-4-26B-A4B-it-GGUF", "Q5_K_M", 30720, 97, native_context=262144, kv_k="q8_0", kv_v="q8_0", attention_layers=5, kv_width=1024, sliding_layers=25, sliding_kv_width=2048, sliding_window=1024, architecture_source="vendor-config:google/gemma-4-26B-A4B-it", architecture_notes=("SWA cache includes window, batch and allocator padding; full-attention layers counted separately",), note="Text-only RAG/chat; stock upstream llama.cpp; SWA estimated"),
        Profile("gemma4:26b", "Gemma 4 26B-A4B IT", "bartowski/google_gemma-4-26B-A4B-it-GGUF", "Q4_K_M", 28672, 95, native_context=262144, kv_k="q8_0", kv_v="q8_0", attention_layers=5, kv_width=1024, sliding_layers=25, sliding_kv_width=2048, sliding_window=1024, architecture_source="vendor-config:google/gemma-4-26B-A4B-it", architecture_notes=("SWA cache includes window, batch and allocator padding; full-attention layers counted separately",), note="Text-only RAG/chat; stock upstream llama.cpp; SWA estimated"),
        Profile("gemma4:26b", "Gemma 4 26B-A4B IT", "bartowski/google_gemma-4-26B-A4B-it-GGUF", "Q3_K_M", 25600, 90, native_context=262144, kv_k="q8_0", kv_v="q8_0", attention_layers=5, kv_width=1024, sliding_layers=25, sliding_kv_width=2048, sliding_window=1024, architecture_source="vendor-config:google/gemma-4-26B-A4B-it", architecture_notes=("SWA cache includes window, batch and allocator padding; full-attention layers counted separately",), note="Text-only RAG/chat; stock upstream llama.cpp; SWA estimated"),
    ),
    "gemma4:12b": (
        Profile("gemma4:12b", "Gemma 4 12B IT", "bartowski/gemma-4-12B-it-GGUF", "Q6_K", 22528, 98, native_context=262144, kv_k="q8_0", kv_v="q8_0", attention_layers=8, kv_width=512, sliding_layers=40, sliding_kv_width=2048, sliding_window=1024, architecture_source="vendor-config:google/gemma-4-12B-it", architecture_notes=("SWA cache includes window, batch and allocator padding; full-attention layers counted separately",), note="Text-only RAG/chat; stock upstream llama.cpp; SWA estimated"),
        Profile("gemma4:12b", "Gemma 4 12B IT", "bartowski/gemma-4-12B-it-GGUF", "Q5_K_M", 21504, 97, native_context=262144, kv_k="q8_0", kv_v="q8_0", attention_layers=8, kv_width=512, sliding_layers=40, sliding_kv_width=2048, sliding_window=1024, architecture_source="vendor-config:google/gemma-4-12B-it", architecture_notes=("SWA cache includes window, batch and allocator padding; full-attention layers counted separately",), note="Text-only RAG/chat; stock upstream llama.cpp; SWA estimated"),
        Profile("gemma4:12b", "Gemma 4 12B IT", "bartowski/gemma-4-12B-it-GGUF", "Q4_K_M", 20480, 95, native_context=262144, kv_k="q8_0", kv_v="q8_0", attention_layers=8, kv_width=512, sliding_layers=40, sliding_kv_width=2048, sliding_window=1024, architecture_source="vendor-config:google/gemma-4-12B-it", architecture_notes=("SWA cache includes window, batch and allocator padding; full-attention layers counted separately",), note="Text-only RAG/chat; stock upstream llama.cpp; SWA estimated"),
    ),
    "qwen4:35b-a3b": (
        Profile("qwen4:35b-a3b", "Qwen4 35B-A3B", "stealth-model/Qwen4-35B-A3B-GGUF", "IQ4_XS", 43008, 95, native_context=1048576, kv_k="q8_0", kv_v="q8_0", extra_env=(("LLAMA_ARG_LAZY_MODE", "on"), ("LLAMA_ARG_LOAD_MODE", "mmap"), ("LLAMA_ARG_OVERRIDE_TENSOR", "per_layer_token_embd=CPU")), attention_layers=10, kv_width=640, gpu_weight_mib=20*1024, architecture_source="vendor-config:Qwen/Qwen4-35B-A3B", architecture_notes=("Hybrid recurrent state and indexer cache allowance; resident weight estimate assumes lazy PLE table",), note="Experimental Qwen4 (llama.cpp Dec 3 2026 or newer); PLE n-gram table lazy-loaded from disk; fast SSD required"),
        Profile("qwen4:35b-a3b", "Qwen4 35B-A3B", "stealth-model/Qwen4-35B-A3B-GGUF", "IQ3_XXS", 39936, 90, native_context=1048576, kv_k="q8_0", kv_v="q8_0", extra_env=(("LLAMA_ARG_LAZY_MODE", "on"), ("LLAMA_ARG_LOAD_MODE", "mmap"), ("LLAMA_ARG_OVERRIDE_TENSOR", "per_layer_token_embd=CPU")), attention_layers=10, kv_width=640, gpu_weight_mib=17*1024, architecture_source="vendor-config:Qwen/Qwen4-35B-A3B", architecture_notes=("Hybrid recurrent state and indexer cache allowance; resident weight estimate assumes lazy PLE table",), note="Experimental Qwen4 (llama.cpp Dec 3 2026 or newer); PLE n-gram table lazy-loaded from disk; fast SSD required"),
    ),
    # Catalog weights plus context/buffer overhead, rounded up to whole GiB.
    # These envelopes are planning estimates, not local allocation/speed evidence.
    "ornith-1.5:9b": (
        Profile("ornith-1.5:9b", "Ornith 1.5 9B", "ornith-ai/Ornith-1.5-9B-GGUF", "Q8_0", 17*1024, 100),
        Profile("ornith-1.5:9b", "Ornith 1.5 9B", "ornith-ai/Ornith-1.5-9B-GGUF", "Q6_K", 15*1024, 98),
        Profile("ornith-1.5:9b", "Ornith 1.5 9B", "ornith-ai/Ornith-1.5-9B-GGUF", "Q5_K_M", 14*1024, 97),
        Profile("ornith-1.5:9b", "Ornith 1.5 9B", "ornith-ai/Ornith-1.5-9B-GGUF", "Q4_K_M", 13*1024, 95),
    ),
    "ornith-1.5:35b-a3b": (
        Profile("ornith-1.5:35b-a3b", "Ornith 1.5 35B-A3B", "ornith-ai/Ornith-1.5-35B-A3B-GGUF", "Q8_0", 49*1024, 100),
        Profile("ornith-1.5:35b-a3b", "Ornith 1.5 35B-A3B", "ornith-ai/Ornith-1.5-35B-A3B-GGUF", "Q6_K", 40*1024, 98),
        Profile("ornith-1.5:35b-a3b", "Ornith 1.5 35B-A3B", "ornith-ai/Ornith-1.5-35B-A3B-GGUF", "Q5_K_M", 36*1024, 97),
        Profile("ornith-1.5:35b-a3b", "Ornith 1.5 35B-A3B", "ornith-ai/Ornith-1.5-35B-A3B-GGUF", "Q4_K_M", 33*1024, 95),
    ),
    "qwen3.8:27b": (
        Profile("qwen3.8:27b", "Qwen3.8 27B", "unsloth/Qwen3.8-27B-GGUF", "Q8_0", 35*1024, 100, template="qwen-fixed"),
        Profile("qwen3.8:27b", "Qwen3.8 27B", "unsloth/Qwen3.8-27B-GGUF", "UD-Q6_K", 28*1024, 98, template="qwen-fixed"),
        Profile("qwen3.8:27b", "Qwen3.8 27B", "unsloth/Qwen3.8-27B-GGUF", "UD-Q5_K_M", 25*1024, 97, template="qwen-fixed"),
        Profile("qwen3.8:27b", "Qwen3.8 27B", "unsloth/Qwen3.8-27B-GGUF", "UD-Q4_K_M", 22*1024, 95, template="qwen-fixed"),
        Profile("qwen3.8:27b", "Qwen3.8 27B", "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF", "IQ3_XXS", 15000, 91, template="qwen-fixed", note="full-context 16 GB profile"),
        Profile("qwen3.8:27b", "Qwen3.8 27B", "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF", "IQ2_S", 14200, 86, template="qwen-fixed", note="lower-bit fallback with extra VRAM margin"),
        Profile("qwen3.8:27b", "Qwen3.8 27B", "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF", "IQ2_XS", 13500, 80, template="qwen-fixed"),
    ),
    "qwen3.8-flash-next": (
        Profile("qwen3.8-flash-next", "Qwen3.8 Flash Next", "unsloth/Qwen3.8-Flash-Next-GGUF", "UD-Q4_K_XL", 136*1024, 100, batch=256, ubatch=128, note="quality tier for >128 GB practical free VRAM; stock llama.cpp, no MTP"),
        Profile("qwen3.8-flash-next", "Qwen3.8 Flash Next", "unsloth/Qwen3.8-Flash-Next-GGUF", "UD-IQ4_XS", 116*1024, 97, batch=256, ubatch=128, note="recommended stable 4x32 GB V100 profile at 256K context; MTP disabled"),
        Profile("qwen3.8-flash-next", "Qwen3.8 Flash Next", "unsloth/Qwen3.8-Flash-Next-GGUF", "UD-Q3_K_XL", 112*1024, 94, batch=256, ubatch=128, note="high-headroom 4x32 GB profile"),
        Profile("qwen3.8-flash-next", "Qwen3.8 Flash Next", "unsloth/Qwen3.8-Flash-Next-GGUF", "UD-IQ3_XXS", 104*1024, 91, batch=256, ubatch=128, note="balanced fallback"),
        Profile("qwen3.8-flash-next", "Qwen3.8 Flash Next", "unsloth/Qwen3.8-Flash-Next-GGUF", "UD-Q2_K_XL", 99*1024, 86, batch=256, ubatch=128, note="maximum-headroom 4x32 GB fallback"),
        Profile("qwen3.8-flash-next", "Qwen3.8 Flash Next", "unsloth/Qwen3.8-Flash-Next-GGUF", "UD-IQ1_M", 94*1024, 80, batch=256, ubatch=128, note="low-bit fallback"),
    ),
    "qwen3.6:35b": (
        Profile("qwen3.6:35b", "Qwen3.6 35B-A3B", "unsloth/Qwen3.6-35B-A3B-GGUF", "UD-Q6_K", 35*1024, 100, template="qwen-fixed"),
        Profile("qwen3.6:35b", "Qwen3.6 35B-A3B", "unsloth/Qwen3.6-35B-A3B-GGUF", "UD-Q5_K_M", 31800, 99, template="qwen-fixed"),
        Profile("qwen3.6:35b", "Qwen3.6 35B-A3B", "unsloth/Qwen3.6-35B-A3B-GGUF", "UD-Q4_K_M", 27*1024, 97, template="qwen-fixed"),
        Profile("qwen3.6:35b", "Qwen3.6 35B-A3B", "unsloth/Qwen3.6-35B-A3B-GGUF", "UD-IQ3_XXS", 15800, 91, template="qwen-fixed", note="measured full-context 16 GB class profile"),
        Profile("qwen3.6:35b", "Qwen3.6 35B-A3B", "unsloth/Qwen3.6-35B-A3B-GGUF", "UD-IQ2_M", 14500, 84, template="qwen-fixed"),
    ),
    "nemotron-3.5-lightning": (
        Profile("nemotron-3.5-lightning", "Nemotron 3.5 Lightning 30B-A3B", "ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF", "Q8_0", 40*1024, 100),
        Profile("nemotron-3.5-lightning", "Nemotron 3.5 Lightning 30B-A3B", "vcruz305/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF", "Q5_0", 29*1024, 98),
        Profile("nemotron-3.5-lightning", "Nemotron 3.5 Lightning 30B-A3B", "vcruz305/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF", "MXFP4_MOE", 24*1024, 96, note="agentic-quality 24 GB profile"),
        Profile("nemotron-3.5-lightning", "Nemotron 3.5 Lightning 30B-A3B", "vcruz305/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF", "MIXED-Q2_0-Q4_0-2.97BPW", 15800, 78, note="experimental 16 GB fallback; prefer Qwen for critical agent work"),
    ),
    "glm-5.3-flash": (
        Profile("glm-5.3-flash", "GLM-5.3-Flash", "unsloth/GLM-5.3-Flash-GGUF", "UD-IQ2_XXS", 120*1024, 94, flash_attn="off", build="glm53", extra_env=(("NVIDIA_TF32_OVERRIDE", "0"),), note="requires current GLM5Next llama.cpp fork"),
        Profile("glm-5.3-flash", "GLM-5.3-Flash", "unsloth/GLM-5.3-Flash-GGUF", "UD-IQ1_M", 112*1024, 87, flash_attn="off", build="glm53", extra_env=(("NVIDIA_TF32_OVERRIDE", "0"),), note="requires current GLM5Next llama.cpp fork"),
    ),
    "deepseek-v4-flash": (
        Profile("deepseek-v4-flash", "DeepSeek V4 Flash 0731", "unsloth/DeepSeek-V4-Flash-0731-GGUF", "UD-IQ3_XXS", 132*1024, 95, batch=256, ubatch=128, note="quality tier; requires >128 GB practical free VRAM at 256K context"),
        Profile("deepseek-v4-flash", "DeepSeek V4 Flash 0731", "unsloth/DeepSeek-V4-Flash-0731-GGUF", "UD-IQ2_XXS", 112*1024, 91, batch=256, ubatch=128, note="recommended 4x32 GB V100 baseline at 256K context"),
        Profile("deepseek-v4-flash", "DeepSeek V4 Flash 0731", "unsloth/DeepSeek-V4-Flash-0731-GGUF", "UD-IQ1_M", 106*1024, 85, batch=256, ubatch=128, note="extra-headroom fallback"),
        Profile("deepseek-v4-flash", "DeepSeek V4 Flash 0731", "unsloth/DeepSeek-V4-Flash-0731-GGUF", "UD-IQ1_S", 101*1024, 80, batch=256, ubatch=128, note="maximum-headroom fallback"),
    ),
}

ROLES = ("haiku", "sonnet", "opus", "fable")

SMALL_MODELS = {
    "qwen3.5:9b": {
        "display": "Qwen3.5 9B",
        "repo": "unsloth/Qwen3.5-9B-GGUF",
        "parameters_b": 9, "active_b": 9,
        "note": "Hybrid attention; general coding/reasoning/agents"},
    "granite4.2:8b": {
        "display": "Granite 4.2 8B",
        "repo": "ibm-granite/granite-4.2-8b-GGUF",
        "parameters_b": 8, "active_b": 8,
        "note": "Dense attention; tool calling/coding assistants"},
    "mellum2": {
        "display": "JetBrains Mellum2 12B-A2.5B Instruct",
        "repo": "JetBrains/Mellum2-12B-A2.5B-Instruct-GGUF-Q4_K_M",
        "parameters_b": 12, "active_b": 2.5,
        "note": "MoE coding model; all experts occupy memory; agent tool support requires probe"},
    "qwen3:8b": {
        "display": "Qwen3 8B",
        "repo": "Qwen/Qwen3-8B-GGUF",
        "parameters_b": 8, "active_b": 8,
        "note": "Reasoning/code generation; native context from selected GGUF"},
    "qwen2.5-coder:7b": {
        "display": "Qwen2.5-Coder 7B Instruct",
        "repo": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "parameters_b": 7, "active_b": 7,
        "note": "Code editing/completion; short native context may be unsuitable for Claude Code"},
    "granite4.2:3b": {
        "display": "Granite 4.2 3B",
        "repo": "ibm-granite/granite-4.2-3b-GGUF",
        "parameters_b": 3, "active_b": 3,
        "note": "Lightweight speed-first assistant"},
}
ALIASES.update({name: name for name in SMALL_MODELS})
ALIASES.update({
    "qwen3.5-9b": "qwen3.5:9b", "qwen35": "qwen3.5:9b",
    "granite-4.2-8b": "granite4.2:8b", "granite4.2-8b": "granite4.2:8b",
    "granite-4.2:8b": "granite4.2:8b",
    "jetbrains-mellum2": "mellum2", "mellum2:12b": "mellum2",
    "qwen3-8b": "qwen3:8b",
    "qwen2.5-coder-7b-instruct": "qwen2.5-coder:7b",
    "qwen2.5-coder:7b-instruct": "qwen2.5-coder:7b",
    "granite-4.2-3b": "granite4.2:3b", "granite4.2-3b": "granite4.2:3b",
    "granite-4.2:3b": "granite4.2:3b",
})


def canonical_model(name: str) -> str:
    key = name.strip().lower()
    if key not in ALIASES:
        from gguf_source import is_source
        if is_source(name.strip()):
            model = name.strip()
            register_source(model, model)
            return model
        raise ValueError(f"unknown model '{name}'")
    model = ALIASES[key]
    if model in SMALL_MODELS:
        register_source(model, SMALL_MODELS[model]["repo"] + ":Q4_K_M")
    return model


def register_source(model: str, source: str) -> None:
    """Register a GGUF only after resolving its actual size and architecture."""
    if model in PROFILES:
        return
    from gguf_source import resolve_source
    resolved = resolve_source(source)
    if (not isinstance(resolved.get("weight_bytes"), (int, float))
            or resolved["weight_bytes"] <= 0
            or not isinstance(resolved.get("context"), int) or resolved["context"] <= 0
            or not isinstance(resolved.get("attn_layers"), int) or resolved["attn_layers"] < 0
            or not isinstance(resolved.get("kv_dim"), (int, float)) or resolved["kv_dim"] < 0
            or (resolved["attn_layers"] > 0 and resolved["kv_dim"] == 0)):
        raise ValueError("GGUF metadata lacks usable size/context/attention geometry")
    preset = SMALL_MODELS.get(model, {})
    PROFILES[model] = (Profile(
        model, preset.get("display", model), resolved.get("repo") or "", resolved["quant"], 0, 95,
        native_context=resolved["context"], source_spec=resolved["download_spec"],
        weight_mib=resolved["weight_bytes"] / 2**20,
        attention_layers=resolved["attn_layers"], kv_width=resolved["kv_dim"],
        kv_key_width=resolved.get("kv_key_dim"), kv_value_width=resolved.get("kv_value_dim"),
        architecture_source=resolved.get("architecture_source", ""),
        architecture_notes=tuple(resolved.get("architecture_notes", [])),
        note=preset.get("note", "") + "; GGUF metadata resolved; embedded template/tool support must pass startup probes"),)


def model_slug(model: str) -> str:
    if "/" in model or "://" in model:
        return "gguf-" + hashlib.sha256(model.encode()).hexdigest()[:16]
    return model.replace(':', '-').replace('.', '').replace('_', '-')


def role_map(models: list[str]) -> dict[str, str]:
    if not models:
        raise ValueError("no models supplied")
    if len(models) > 4:
        raise ValueError("at most four model selectors may be supplied")
    m = [canonical_model(x) for x in models]
    if len(m) == 1:
        m = m * 4
    elif len(m) == 2:
        m = [m[0], m[1], m[1], m[1]]
    elif len(m) == 3:
        m = [m[0], m[1], m[2], m[2]]
    return dict(zip(ROLES, m))


def _query_nvidia(fields: str) -> list[str]:
    if not shutil.which("nvidia-smi"):
        return []
    proc = subprocess.run(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        text=True, capture_output=True,
    )
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _parse_link(line: str) -> tuple[int, int]:
    parts = [x.strip() for x in line.split(",")]
    if len(parts) < 2:
        return 0, 0
    return (
        int(re.sub(r"\D", "", parts[0]) or 0),
        int(re.sub(r"\D", "", parts[1]) or 0),
    )


def inventory() -> list[GPU]:
    base = _query_nvidia("index,name,memory.total,memory.free,compute_cap,pci.bus_id")
    if not base:
        # Older nvidia-smi may not expose compute_cap.
        base = _query_nvidia("index,name,memory.total,memory.free,pci.bus_id")
        has_cc = False
    else:
        has_cc = True

    current_links = _query_nvidia("pcie.link.gen.current,pcie.link.width.current")
    max_links = _query_nvidia("pcie.link.gen.max,pcie.link.width.max")
    # Some old drivers do not expose max fields. In that case retain previous
    # behavior rather than dropping all PCIe information.
    if not max_links:
        max_links = current_links

    out: list[GPU] = []
    for i, line in enumerate(base):
        parts = [x.strip() for x in line.split(",")]
        try:
            if has_cc:
                idx, name, total, free, cc, bus = parts[:6]
            else:
                idx, name, total, free, bus = parts[:5]
                low = name.lower()
                if "v100" in low: cc = "7.0"
                elif "p40" in low: cc = "6.1"
                elif "p100" in low: cc = "6.0"
                elif "a100" in low: cc = "8.0"
                elif "3090" in low: cc = "8.6"
                elif any(x in low for x in ("4090", "4080", "4070", "4060")): cc = "8.9"
                else: cc = ""

            max_gen, max_width = _parse_link(max_links[i]) if i < len(max_links) else (0, 0)
            cur_gen, cur_width = _parse_link(current_links[i]) if i < len(current_links) else (0, 0)
            out.append(
                GPU(
                    int(idx), name, int(float(total)), int(float(free)), cc, bus,
                    max_gen, max_width, cur_gen, cur_width,
                )
            )
        except (ValueError, IndexError):
            continue
    return out


def cpu_fallback_enabled() -> bool:
    return os.environ.get("PUSHBUTTON_DISABLE_CPU_FALLBACK", "0") != "1"


def cpu_plan(requests, context: int, slots: int, rm: dict) -> dict:
    """Plan every requested instance on the CPU when no GPU is visible."""
    import cpu_platform
    from coder_local_plan import request_capacity
    info = cpu_platform.detect()
    from coder_local_plan import resolve_request_options
    items = [(r.model, resolve_request_options(r, context, slots)) for r in requests]
    choices = cpu_platform.place_requests(items, info, [r.vram_limit_mib for r in requests])
    servers = []
    for i, (request, c) in enumerate(zip(requests, choices)):
        settings = request_capacity(request, c.profile, context, slots)
        server_id = f"local-{model_slug(c.model)}"
        if sum(r.model == request.model for r in requests) > 1:
            server_id += f"-{i + 1}"
        servers.append({
            "id": server_id,
            "model": c.model,
            "profile": {**asdict(c.profile), "extra_env": dict(c.profile.extra_env),
                        "hf_spec": c.profile.hf_spec},
            "gpus": [],
            "cuda_visible_devices": "",
            "multi_gpu": False,
            "allocated_mib": c.memory_cap_mib,
            "required_mib": c.required_mib,
            "headroom_mib": c.memory_cap_mib - c.required_mib,
            "placement_policy": "cpu",
            "capacity": settings,
            "requested_gpus": None,
            "vram_limit_mib_per_gpu": request.vram_limit_mib,
            "placement_source": request.source,
            **cpu_platform.server_fields(c, info),
        })
    role_ids = {role: servers[min(i, len(servers) - 1)]["id"] for i, role in enumerate(ROLES)}
    return {"context": context, "roles": rm, "role_ids": role_ids, "servers": servers,
            "unused_gpus": [], "placement_policy": "cpu", "device": "cpu"}


def smart_defaults(gpus: list[GPU], context: int = 262144) -> list[str]:
    if not gpus:
        if not cpu_fallback_enabled():
            raise ValueError("no NVIDIA GPU detected")
        # Small-active-parameter MoE models decode fastest on CPUs; take the
        # first preference that fits this host's RAM at the requested context.
        import cpu_platform
        info = cpu_platform.detect()
        for model in ("qwen3.6:35b", "ornith-1.5:35b-a3b", "nemotron-3.5-lightning", "ornith-1.5:9b"):
            settings = capacity.resolve_options({}, min(context, PROFILES[model][0].native_context))
            if cpu_platform.choose_profile(model, settings, info) is not None:
                return [model]
        raise ValueError("no model fits the available host RAM at this context; lower --context")
    max_free = max(g.free_mib for g in gpus)
    total_free = sum(g.free_mib for g in gpus)
    if max_free >= 15800:
        if total_free >= 42000 and len(gpus) >= 2:
            return ["nemotron-3.5-lightning", "qwen3.6:35b"]
        return ["qwen3.6:35b"]
    if max_free >= 14500:
        return ["qwen3.8:27b"]
    raise ValueError("no supported full-context profile fits the currently free VRAM")


@dataclass(frozen=True)
class Candidate:
    model: str
    profile: Profile
    required_mib: int
    gpu_positions: tuple[int, ...]
    mask: int
    free_mib: int
    link_score: int
    speed_score: int

    @property
    def card_count(self) -> int:
        return len(self.gpu_positions)

    @property
    def headroom_mib(self) -> int:
        return self.free_mib - self.required_mib


def scaled_required_mib(profile: Profile, context: int) -> int:
    return capacity.memory_estimate(profile, capacity.resolve_options({}, context))["required_mib"]


def gpu_subsets(gpus: list[GPU]) -> Iterable[tuple[int, ...]]:
    positions = range(len(gpus))
    for n in range(1, len(gpus) + 1):
        yield from itertools.combinations(positions, n)


def cache_ranked_profiles(profiles, settings=None):
    """Prefer existing complete local weights, subject to hard fit constraints."""
    import gguf_source
    cache = gguf_source.configured_cache()
    if not cache:
        return profiles
    ranked = []
    for profile in profiles:
        try:
            found = gguf_source.find_cached(profile.hf_spec, cache)
        except (ValueError, OSError):
            found = None
        ranked.append(replace(profile, cached=bool(found)))
    # A previously downloaded but non-catalogued quant must count as a
    # usable cached model, not cause an unrelated default quant download.
    import cpu_platform
    existing = {(p.repo, p.quant.upper()) for p in profiles}
    for repo in dict.fromkeys(p.repo for p in profiles if p.repo and not p.source_spec):
        template = next(p for p in profiles if p.repo == repo and not p.source_spec)
        # Models with special resident-weight assumptions require a curated
        # estimate; do not guess their VRAM requirement from GGUF byte size.
        if template.gpu_weight_mib is not None:
            continue
        for quant in gguf_source.local_quant_selectors(cache, repo):
            if (repo, quant) in existing:
                continue
            try:
                found = gguf_source.find_cached(f"{repo}:{quant}", cache)
            except (ValueError, OSError):
                found = None
            if found:
                nearest = min((p for p in profiles if p.repo == repo),
                              key=lambda p: abs(cpu_platform.quant_bpw(p.quant) - cpu_platform.quant_bpw(quant)))
                ranked.append(replace(template, quant=quant, cached=True,
                                      quality=nearest.quality,
                                      weight_mib=sum(f["size"] for f in found[1]) / 2**20,
                                      note="Locally validated, non-catalogued quant"))
    ranked = tuple(sorted(ranked, key=lambda p: (not p.cached, -p.quality)))
    settings = settings or {}
    cached = tuple(p for p in ranked if p.cached)
    if (cached and not any(settings.get(key) for key in ("quant", "bits"))
            and os.environ.get("PUSHBUTTON_ALLOW_NEW_QUANT") != "1"):
        # An automatic alias must not silently start a large new download
        # merely because a previously cached quant is temporarily too large.
        return cached
    return ranked


def best_profile_for_capacity(
    model: str, capacity_mib: int, context: int, settings: dict | None = None,
    profiles: tuple[Profile, ...] | None = None,
) -> tuple[Profile, int] | None:
    profiles = cache_ranked_profiles(PROFILES[model], settings) if profiles is None else profiles
    if not profiles:
        return None
    settings = capacity.resolve_options(
        {k: v for k, v in (settings or {}).items() if k in capacity.OPTION_KEYS and v is not None},
        context)
    if settings.get("quant") and settings["quant"] not in {p.quant.upper() for p in profiles}:
        raise ValueError(f"unsupported quant '{settings['quant']}' for {model}")
    if settings["context"] > max(p.native_context for p in profiles):
        raise ValueError(f"context exceeds supported native context for {model}")
    fallback = None
    for profile in profiles:
        if not capacity.matches_quant(profile.quant, settings):
            continue
        if settings["context"] > profile.native_context:
            continue
        req = capacity.memory_estimate(profile, settings)["required_mib"]
        if req <= capacity_mib:
            return replace(profile, kv_k=settings.get("kv_k", profile.kv_k),
                           kv_v=settings.get("kv_v", profile.kv_v)), req
        if fallback is None or req < fallback[1]:
            fallback = (replace(profile, kv_k=settings.get("kv_k", profile.kv_k),
                                kv_v=settings.get("kv_v", profile.kv_v)), req)
    return fallback if settings.get("force") else None


def placement_candidates(model: str, gpus: list[GPU], context: int,
                         settings: dict | None = None, exact_gpus=None,
                         profiles: tuple[Profile, ...] | None = None) -> list[Candidate]:
    raw: list[Candidate] = []
    profiles = cache_ranked_profiles(PROFILES[model] if profiles is None else profiles, settings)
    for positions in gpu_subsets(gpus):
        group = [gpus[p] for p in positions]
        if exact_gpus is not None and {g.index for g in group} != set(exact_gpus):
            continue
        free_mib = sum(g.free_mib for g in group)
        picked = best_profile_for_capacity(model, free_mib, context, settings, profiles)
        if picked is None:
            continue
        profile, req = picked
        raw.append(
            Candidate(
                model=model,
                profile=profile,
                required_mib=req,
                gpu_positions=positions,
                mask=sum(1 << p for p in positions),
                free_mib=free_mib,
                link_score=sum(g.link_score for g in group),
                speed_score=sum(g.speed_score for g in group),
            )
        )

    # Drop a larger GPU subset when a strict subset of those same GPUs already
    # fits an equal-or-better quant. This bounds the global search without
    # discarding useful placements.
    useful: list[Candidate] = []
    for c in raw:
        dominated = any(
            other is not c
            and other.card_count < c.card_count
            and (other.headroom_mib >= 0 or c.headroom_mib < 0)
            and (other.profile.cached, other.profile.quality) >= (c.profile.cached, c.profile.quality)
            and (other.mask & c.mask) == other.mask
            for other in raw
        )
        if not dominated:
            useful.append(c)
    return useful


def single_model_choice(
    model: str, gpus: list[GPU], context: int
) -> Candidate | None:
    """Pick the freest viable remaining GPU set; max link speed breaks ties."""
    candidates = placement_candidates(model, gpus, context)
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda c: (
            c.headroom_mib < 0,
            not c.profile.cached,
            c.card_count,             # do not split unless necessary
            -c.free_mib,              # most free remaining first
            -c.link_score,            # then max system-aware PCIe capability
            -c.profile.quality,       # then best quant on that placement
            -c.speed_score,           # late tie: local memory bandwidth
            tuple(gpus[p].index for p in c.gpu_positions),
        ),
    )


def _candidate_score(c: Candidate, sonnet_model: str) -> tuple[int, ...]:
    """Additive lexicographic contribution; larger totals are better."""
    is_sonnet = c.model == sonnet_model
    return (
        -int(c.headroom_mib < 0),              # prefer complete fitting plans
        int(c.profile.cached),                # avoid new downloads when a cached quant fits
        -c.card_count,                         # preserve concurrency
        c.profile.quality,                    # maximize aggregate quant quality
        c.free_mib if is_sonnet else 0,       # roomy daily-driver placement
        c.link_score if is_sonnet else 0,     # fast daily-driver PCIe path
        c.headroom_mib,                       # allocator robustness
        c.free_mib,                           # prefer freer overall layout
        c.link_score,                         # then better links overall
        c.speed_score if is_sonnet else 0,
        c.speed_score,
    )


def _score_add(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(x + y for x, y in zip(a, b))


def joint_model_choices(
    models: list[str] | list[int], gpus: list[GPU], context: int, sonnet_model: str,
    candidate_map: dict | None = None,
) -> list[Candidate] | None:
    """Find the best complete disjoint model/GPU plan before launching."""
    if not models:
        return []

    candidates = candidate_map if candidate_map is not None else {
        m: placement_candidates(m, gpus, context) for m in models}
    if any(not candidates[m] for m in models):
        return None

    if len(gpus) > 16:
        # Avoid an exponential search on unusually large clusters. Place the
        # hardest models first, with the same freest/link-aware local policy.
        remaining = list(gpus)
        result: list[Candidate] = []
        order = sorted(
            models,
            key=lambda m: min(c.required_mib for c in candidates[m]),
            reverse=True,
        )
        for model in order:
            available = {gpus.index(g) for g in remaining}
            viable = [c for c in candidates[model] if set(c.gpu_positions) <= available]
            local = min(viable, key=lambda c: (c.headroom_mib < 0, not c.profile.cached, c.card_count, -c.free_mib, -c.link_score,
                                               -c.profile.quality, -c.speed_score)) if viable else None
            if local is None:
                return None
            chosen = [gpus[p] for p in local.gpu_positions]
            physical_positions = tuple(gpus.index(g) for g in chosen)
            result.append(
                Candidate(
                    model=local.model,
                    profile=local.profile,
                    required_mib=local.required_mib,
                    gpu_positions=physical_positions,
                    mask=sum(1 << p for p in physical_positions),
                    free_mib=local.free_mib,
                    link_score=local.link_score,
                    speed_score=local.speed_score,
                )
            )
            remaining = [g for g in remaining if g not in chosen]
        by_model = dict(zip(order, result))
        return [by_model[m] for m in models]

    # Hardest-first ordering reduces branching only; the global score chooses
    # the resulting assignment. The bitmask makes disjointness explicit.
    order = sorted(
        models,
        key=lambda m: min(c.required_mib for c in candidates[m]),
        reverse=True,
    )
    zero_score = (0,) * 11

    @lru_cache(maxsize=None)
    def search(
        i: int, used_mask: int
    ) -> tuple[tuple[int, ...], tuple[Candidate, ...]] | None:
        if i == len(order):
            return zero_score, ()
        model = order[i]
        best = None
        local = sorted(
            candidates[model],
            key=lambda c: (
                c.card_count,
                -c.profile.quality,
                -c.free_mib,
                -c.link_score,
                -c.headroom_mib,
            ),
        )
        for c in local:
            if c.mask & used_mask:
                continue
            tail = search(i + 1, used_mask | c.mask)
            if tail is None:
                continue
            tail_score, tail_choices = tail
            score = _score_add(_candidate_score(c, sonnet_model), tail_score)
            proposal = (score, (c,) + tail_choices)
            if best is None or score > best[0]:
                best = proposal
        return best

    found = search(0, 0)
    if found is None:
        return None
    _, choices = found
    by_model = dict(zip(order, choices))
    return [by_model[m] for m in models]


def ordered_group_for_layer_split(candidate: Candidate, gpus: list[GPU]) -> list[GPU]:
    group = [gpus[p] for p in candidate.gpu_positions]
    if len(group) <= 1:
        return group
    # Keep the slowest endpoint at an edge of the layer pipeline rather than
    # between two faster GPU partitions.
    slowest = min(group, key=lambda g: (g.link_score, g.speed_score))
    rest = sorted(
        (g for g in group if g != slowest),
        key=lambda g: (-g.link_score, -g.speed_score),
    )
    return [slowest] + rest


def unplaceable_detail(request, gpus: list[GPU], context: int, slots: int = 1,
                       profiles: tuple[Profile, ...] | None = None) -> str:
    """Explain why one request has no placement: smallest fitting need vs. free VRAM."""
    from coder_local_plan import resolve_request_options
    settings = resolve_request_options(request, context, slots)
    allowed = [g for g in gpus if request.gpu_indices is None or g.index in request.gpu_indices]
    limit = request.vram_limit_mib
    per_gpu = [min(g.free_mib, limit) if limit else g.free_mib for g in allowed]
    free_mib = sum(per_gpu)
    where = (f"GPU(s) {[g.index for g in allowed]}" if request.gpu_indices is not None
             else f"all {len(allowed)} GPU(s)")
    if limit:
        where += f" capped at {limit / MIB_PER_GIB:.1f} GiB each"
    label = request.model + (f"@gpu={'+'.join(map(str, request.gpu_indices))}"
                             if request.gpu_indices is not None else "")
    profiles = cache_ranked_profiles(PROFILES[request.model] if profiles is None else profiles, settings)
    estimates = [(capacity.memory_estimate(p, settings), p) for p in profiles
                 if capacity.matches_quant(p.quant, settings) and settings["context"] <= p.native_context]
    if not estimates:
        return f"{label}: no profile matches the requested quant/bits/context"
    est, profile = min(estimates, key=lambda x: x[0]["required_mib"])
    text = f"{label}: smallest matching quant {profile.quant} is estimated to need {est['required_mib'] / MIB_PER_GIB:.1f} GiB"
    if "weights_mib" in est:
        text += (f" (weights {est['weights_mib'] / MIB_PER_GIB:.1f} + KV {est['kv_mib'] / MIB_PER_GIB:.1f} "
                 f"for {settings['slots']} slot(s) x {settings['context']:,} tokens at "
                 f"{est['kv_k']}/{est['kv_v']} + runtime/margin {est['overhead_mib'] / MIB_PER_GIB:.1f}; "
                 f"weights source: {est['weights_source']}; KV uses planning architecture)")
        if "nominal_weights_gb" in est:
            nominal = est["nominal_weights_gb"]
            text += (f"; nominal packed weights {nominal:.2f} GB"
                     f" ({nominal * 1e9 / 2**30:.2f} GiB, Gparams * bits / 8),"
                     f" plus estimated quantization/mixed-precision overhead"
                     f" {est['quantization_overhead_mib'] / MIB_PER_GIB:.2f} GiB"
                     f" ({est['effective_bits_per_weight']:g} effective bits/weight)")
    text += f"; {where} have {free_mib / MIB_PER_GIB:.1f} GiB free"
    if len(per_gpu) > 1:
        text += f" (largest single GPU {max(per_gpu) / MIB_PER_GIB:.1f} GiB)"
    if any(p.cached for p in profiles) and not any(settings.get(k) for k in ("quant", "bits")):
        text += ("; cached quant(s) retained. Specify MODEL@quant=Q explicitly or set "
                 "PUSHBUTTON_ALLOW_NEW_QUANT=1 to allow an uncached quant download")
    return text


def discover_fallback_profiles(model: str) -> tuple[Profile, ...]:
    """Rank all GGUF variants in known and matching-base Hub repositories."""
    import cpu_platform
    import gguf_source
    profiles = PROFILES[model]
    if any(p.source_spec for p in profiles):
        return profiles
    known_repos = list(dict.fromkeys(p.repo for p in profiles))
    inventories = {}
    for repo in known_repos:
        try:
            inventories[repo] = gguf_source.fetch_metadata(repo)
        except (ValueError, OSError) as exc:
            print(f"Warning: {model}: cannot check quants in {repo}: {exc}", file=sys.stderr)
    catalog_base = cpu_platform._catalog().get(model, {}).get("hf_model")
    bases = {catalog_base} if catalog_base else set().union(
        *(gguf_source.base_model_ids(data) for data in inventories.values()))
    searched = set(known_repos)
    for base_model in sorted(bases)[:4]:
        try:
            repos = gguf_source.search_gguf_repositories(base_model)
        except (ValueError, OSError) as exc:
            print(f"Warning: {model}: cannot search HF repositories for {base_model}: {exc}",
                  file=sys.stderr)
            continue
        for repo in repos:
            if repo in searched:
                continue
            if len(searched) >= len(known_repos) + 150:
                break
            searched.add(repo)
            try:
                data = gguf_source.fetch_metadata(repo)
                declared = gguf_source.base_model_ids(data)
                if declared and declared <= bases:
                    inventories[repo] = data
            except (ValueError, OSError) as exc:
                print(f"Warning: {model}: cannot inspect HF repository {repo}: {exc}",
                      file=sys.stderr)
    if not bases:
        print(f"Warning: {model}: no direct base-model identity available; "
              "search is limited to configured repositories.", file=sys.stderr)
    discovered = []
    curated_quants = "|".join(re.escape(q) for q in sorted(
        {p.quant.upper() for p in profiles}, key=lambda q: (-len(q), q)))
    for repo, metadata in inventories.items():
        metadata = {**metadata, "siblings": [
            item for item in metadata.get("siblings", []) if isinstance(item, dict)]}
        template = next((p for p in profiles if p.repo == repo), profiles[0])
        artifacts = {}
        for item in metadata.get("siblings", []):
            filename = str(item.get("rfilename", ""))
            if re.search(r"(?:^|[-_./])mtp(?:[-_./]|$)", filename, re.I):
                continue
            name = filename.rsplit("/", 1)[-1].upper()
            match = re.search(
                r"(?:^|[-.])(" + curated_quants
                + r"|(?:UD-)?(?:IQ|Q|TQ|MXFP|NVFP|FP|BF|F)[0-9]+(?:_[A-Z0-9]+)*)"
                r"(?=(?:-[0-9]{5}-OF-[0-9]{5})?\.GGUF$)", name)
            if match and "mmproj" not in name.lower():
                group = re.sub(r"-[0-9]{5}-of-[0-9]{5}(?=\.gguf$)", "", filename)
                artifacts.setdefault(group, (filename, match[1]))
        for filename, quant in artifacts.values():
            try:
                resolved = gguf_source.resolve_files(f"{repo}/{filename}", metadata)
            except ValueError:
                continue
            original = next((p for p in profiles if p.repo == repo and p.quant == quant), template)
            discovered.append(replace(
                original, repo=repo, quant=quant,
                weight_mib=resolved["weight_bytes"] / 2**20,
                source_spec=resolved["download_spec"],
                note="Hub-discovered quant; base-model identity from repository metadata"))
    # Retain estimates only when that configured repository could not be checked.
    print(f"Warning: {model}: checked {len(inventories)} repository inventories; "
          f"found {len(discovered)} verified GGUF artifact(s).", file=sys.stderr)
    discovered.extend(p for p in profiles if p.repo not in inventories)
    ranked = [replace(p, quality=round(cpu_platform.quant_bpw(p.quant) * 1000))
              for p in discovered]
    return tuple(sorted(ranked, key=lambda p: (
        -p.quality, -(p.weight_mib or 0), p.repo, p.hf_spec)))


def plan(models: list[str], gpus: list[GPU], context: int, slots: int = 1,
         defaults: dict | None = None, client_context: int | None = None,
         agents: int | None = None) -> dict:
    # Lazy import keeps the existing coder -> base API import cycle harmless.
    from coder_local_plan import (parse_model_spec, candidates_for_request,
                                  request_capacity, apply_client_context, expand_workers)
    capacity.resolve_options({}, context, slots)
    requests = expand_workers([parse_model_spec(m, defaults) for m in capacity.model_bits_specs(models)], agents)
    requests = apply_client_context(requests, context, client_context)
    rm = role_map([r.model for r in requests])
    if not gpus and cpu_fallback_enabled():
        return cpu_plan(requests, context, slots, rm)
    instances = list(range(len(requests)))
    candidate_map = {i: candidates_for_request(requests[i], gpus, context, slots,
                                              quality_filter=False) for i in instances}
    if len(instances) == 1:
        candidates = candidate_map[0]
        picked = min(candidates, key=lambda c: (c.headroom_mib < 0, not c.profile.cached, c.card_count, -c.free_mib, -c.link_score,
                     -c.profile.quality, -c.speed_score,
                     tuple(gpus[p].index for p in c.gpu_positions))) if candidates else None
        choices = [picked] if picked else None
        policy = "freest-then-link"
    else:
        choices = joint_model_choices(instances, gpus, context, rm["sonnet"], candidate_map)
        policy = "joint-global-plan"

    fallback_profiles = {}
    if not choices:
        print("Warning: curated quants cannot fit the requested context/slots on disjoint GPUs; "
              "searching HF repositories for fitting GGUF quants.", file=sys.stderr)
        for i, request in enumerate(requests):
            if any(key in request.capacity for key in ("quant", "bits")) or request.capacity.get("force"):
                continue
            cached = cache_ranked_profiles(PROFILES[request.model], request.capacity)
            if cached and all(p.cached for p in cached) and os.environ.get("PUSHBUTTON_ALLOW_NEW_QUANT") != "1":
                fallback_profiles[request.model] = cached
                continue
            if request.model not in fallback_profiles:
                fallback_profiles[request.model] = discover_fallback_profiles(request.model)
            candidate_map[i] = candidates_for_request(
                request, gpus, context, slots, quality_filter=False,
                profiles=fallback_profiles[request.model])
        if len(instances) == 1:
            picked = min(candidate_map[0], key=lambda c: (
                c.headroom_mib < 0, not c.profile.cached, c.card_count, -c.free_mib, -c.link_score,
                -c.profile.quality, -c.speed_score,
                tuple(gpus[p].index for p in c.gpu_positions))) if candidate_map[0] else None
            choices = [picked] if picked else None
        else:
            choices = joint_model_choices(instances, gpus, context, rm["sonnet"], candidate_map)

    if not choices or any(c is None for c in choices):
        unplaceable = [i for i in instances if not candidate_map[i]]
        if unplaceable:
            raise ValueError(
                "cannot place requested model set: "
                + "; ".join(unplaceable_detail(
                    requests[i], gpus, context, slots, fallback_profiles.get(requests[i].model))
                    for i in unplaceable)
                + ". Lower context/slots, use smaller KV types (kv_k/kv_v), fewer bits, or more GPUs. "
                "Set MODEL@margin=N (MiB) to choose the runtime/margin allowance, "
                "or MODEL@force=true to try despite the estimate (may run out of memory)"
            )
        raise ValueError(
            f"cannot place requested model set at context {context:,} without "
            f"sharing/overcommitting GPUs; free VRAM is "
            f"{[round(g.free_gib, 1) for g in gpus]} GiB"
            + "; " + "; ".join(unplaceable_detail(
                request, gpus, context, slots, fallback_profiles.get(request.model))
                for request in requests)
            + ". Each concurrent model needs a disjoint GPU set. "
            "Lower context/slots, select a smaller quant, or add GPUs; "
            "requested limits were not changed."
        )

    servers = []
    used_mask = 0
    for i, (request, c) in enumerate(zip(requests, choices)):
        assert c is not None
        used_mask |= c.mask
        group = ordered_group_for_layer_split(c, gpus)
        settings = request_capacity(request, c.profile, context, slots)
        preferred = next(p for p in PROFILES[request.model]
                         if capacity.matches_quant(p.quant, request.capacity))
        if c.profile.cached:
            print(f"[pushbutton] {request.model}: using cached quant {c.profile.quant}; "
                  f"preserving {settings['context']:,} token context and {settings['slots']} slot(s).",
                  file=sys.stderr)
        elif c.profile.quant != preferred.quant:
            print(f"Warning: {request.model}: automatically selecting next best fit quant "
                  f"{c.profile.quant} instead of {preferred.quant}; "
                  f"{settings['slots']} slot(s) x {settings['context']:,} tokens, "
                  f"estimated {c.required_mib / MIB_PER_GIB:.2f} GiB / "
                  f"{c.free_mib / MIB_PER_GIB:.2f} GiB available. "
                  "Deploying this quant.", file=sys.stderr)
        bits = capacity.quant_bits(c.profile.quant)
        if bits is not None and bits < 4:
            print(f"Warning: {request.model}: {c.profile.quant} is below 4 bits "
                  f"({bits}-bit); possible quality degradation, including coding and tool use.",
                  file=sys.stderr)
        server_id = f"local-{model_slug(c.model)}"
        if sum(r.model == request.model for r in requests) > 1:
            server_id += f"-{i + 1}"
        servers.append(
            {
                "id": server_id,
                "model": c.model,
                "profile": {
                    **asdict(c.profile),
                    "extra_env": dict(c.profile.extra_env),
                    "hf_spec": c.profile.hf_spec,
                },
                "gpus": [asdict(g) for g in group],
                "cuda_visible_devices": ",".join(str(g.index) for g in group),
                "multi_gpu": len(group) > 1,
                "allocated_mib": c.free_mib,
                "required_mib": c.required_mib,
                "headroom_mib": c.headroom_mib,
                "placement_policy": policy,
                "capacity": settings,
                "requested_gpus": list(request.gpu_indices) if request.gpu_indices is not None else None,
                "vram_limit_mib_per_gpu": request.vram_limit_mib,
                "placement_source": request.source,
            }
        )

    role_ids = {
        role: servers[min(i, len(servers) - 1)]["id"]
        for i, role in enumerate(ROLES)
    }
    return {
        "context": context,
        "roles": rm,
        "role_ids": role_ids,
        "servers": servers,
        "unused_gpus": [
            asdict(g)
            for pos, g in enumerate(gpus)
            if not (used_mask & (1 << pos))
        ],
        "placement_policy": policy,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inventory")
    lp = sub.add_parser("plan")
    lp.add_argument("models", nargs="*")
    lp.add_argument("--context", type=int, default=262144)
    lp.add_argument("--slots", type=int, default=1)
    lp.add_argument("--agents", type=int)
    lp.add_argument("--client-context", type=int)
    lp.add_argument("--placement-config", default=os.path.expanduser(
        os.environ.get("PUSHBUTTON_PLACEMENT_CONFIG", "~/.config/pushbutton-local/placement.json")))
    lp.add_argument("--smart", action="store_true")
    sub.add_parser("catalogue")
    args = ap.parse_args()
    try:
        if args.cmd == "inventory":
            print(json.dumps([asdict(x) for x in inventory()], indent=2))
            return 0
        if args.cmd == "catalogue":
            data = {
                m: [
                    {**asdict(p), "extra_env": dict(p.extra_env), "hf_spec": p.hf_spec}
                    for p in ps
                ]
                for m, ps in PROFILES.items()
            }
            data.update({
                model: [{**spec, "model": model, "quant": "Q4_K_M",
                         "hf_spec": spec["repo"] + ":Q4_K_M", "native_context": None,
                         "metadata_required": True}]
                for model, spec in SMALL_MODELS.items() if model not in data
            })
            print(json.dumps(data, indent=2))
            return 0
        gpus = inventory()
        selected = os.environ.get("PUSHBUTTON_SELECTOR_GPU_INDICES")
        if selected is not None:
            try:
                indices = {int(x) for x in selected.split(",") if x}
            except ValueError as exc:
                raise ValueError("invalid selector GPU pool") from exc
            if not indices or not indices <= {g.index for g in gpus}:
                raise ValueError("selector GPU pool is empty or no longer visible")
            gpus = [g for g in gpus if g.index in indices]
        models = args.models
        if args.smart or not models:
            models = smart_defaults(gpus, args.context)
        from coder_local_plan import load_placement_config
        defaults = load_placement_config(args.placement_config)
        print(json.dumps(plan(models, gpus, args.context, args.slots, defaults,
                              args.client_context, args.agents), indent=2))
        return 0
    except ValueError as exc:
        print(f"claude-local planner: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
