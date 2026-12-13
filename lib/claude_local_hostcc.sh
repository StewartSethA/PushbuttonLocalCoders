#!/usr/bin/env bash
# Select/provision a modern host compiler compatible with CUDA 12.8/12.9.
# Intended to be sourced by install-claude-local.sh and runtime launchers.
#
# CUDA accepts some much older GCC versions, but current llama.cpp dependencies
# (notably bundled BoringSSL) can exercise compiler bugs in old toolchains.  Use
# GCC 11+ for the entire C/C++ build, while keeping <=14 for CUDA 12.x support.

claude_local_hostcc_major() {
    local cc="$1" v
    [[ -x "$cc" ]] || command -v "$cc" >/dev/null 2>&1 || return 1
    v="$($cc -dumpfullversion -dumpversion 2>/dev/null | head -1)" || return 1
    printf '%s\n' "${v%%.*}"
}

claude_local_bootstrap_micromamba() {
    local state="$1" mm="$1/bin/micromamba" platform
    if [[ -x "$mm" ]]; then printf '%s\n' "$mm"; return 0; fi
    case "$(uname -m)" in
        x86_64|amd64) platform=linux-64 ;;
        aarch64|arm64) platform=linux-aarch64 ;;
        *) echo "[claude-local] unsupported Linux architecture for private host compiler: $(uname -m)" >&2; return 1 ;;
    esac
    mkdir -p "$state/bin"
    echo "[claude-local] Bootstrapping micromamba for a CUDA-compatible host compiler..." >&2
    curl -fL --show-error "https://micro.mamba.pm/api/micromamba/$platform/latest" \
      | tar -xj -C "$state/bin" --strip-components=1 bin/micromamba
    chmod +x "$mm"
    printf '%s\n' "$mm"
}

claude_local_use_hostcc() {
    local cc="$1" cxx="$2" major
    major="$(claude_local_hostcc_major "$cc" 2>/dev/null || true)"
    [[ "$major" =~ ^[0-9]+$ ]] || return 1
    (( major >= 11 && major <= 14 )) || return 1
    export CC="$cc" CXX="$cxx" NVCC_CCBIN="$cc" CUDAHOSTCXX="$cxx"
    return 0
}

claude_local_install_private_hostcc() {
    local mm="$1" state="$2" hostprefix="$3" preferred="$4"
    local attempt retry_root
    # The first attempt reuses the normal cache. A corrupt archive must never
    # be accepted or repeatedly extracted from that cache. Retry in isolated
    # private roots instead of cleaning shared caches or deleting environments.
    for attempt in 1 2 3; do
        if (( attempt == 1 )); then
            if MAMBA_ROOT_PREFIX="$state/micromamba-root" "$mm" create -y -p "$hostprefix" \
                -c conda-forge "gcc=$preferred" "gxx=$preferred"; then
                return 0
            fi
        else
            retry_root="$(mktemp -d "$state/micromamba-hostcc-retry.XXXXXXXX")" || return 1
            echo "[claude-local] Compiler installation retry $attempt/3 with fresh package cache: $retry_root" >&2
            if MAMBA_ROOT_PREFIX="$retry_root" CONDA_PKGS_DIRS="$retry_root/pkgs" \
                "$mm" create -y -p "$hostprefix" -c conda-forge "gcc=$preferred" "gxx=$preferred"; then
                return 0
            fi
        fi
    done
    echo "[claude-local] Private GCC $preferred installation failed after three attempts. Package integrity checks remain enabled. Inspect the errors above and check storage/RAM if corruption persists." >&2
    return 1
}

claude_local_private_runtime() {
    local prefix="$1" libdir="$1/lib" runtime
    # The compiler driver may find libgomp during compilation, but the linker
    # and ELF loader must also find it as a transitive shared dependency.
    if [[ ! -r "$libdir/libgomp.so.1" ]]; then
        runtime="$("$CXX" -print-file-name=libgomp.so.1)" || return 1
        if [[ "$runtime" == "$prefix/"* && -r "$runtime" ]]; then
            libdir="$(dirname "$runtime")"
        else
            echo "[claude-local] Private compiler is missing libgomp.so.1 under $prefix; repair the compiler environment before building." >&2
            return 1
        fi
    fi
    export PUSHBUTTON_HOSTCC_LIBDIR="$libdir"
    case ":${LD_LIBRARY_PATH:-}:" in
        *":$libdir:"*) ;;
        *) export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}";;
    esac
    case ":${LIBRARY_PATH:-}:" in
        *":$libdir:"*) ;;
        *) export LIBRARY_PATH="$libdir${LIBRARY_PATH:+:$LIBRARY_PATH}";;
    esac
    echo "[claude-local] Private compiler runtime: $libdir" >&2
}

claude_local_prepare_hostcc() {
    local state="${CLAUDE_LOCAL_STATE:-$HOME/.local/share/pushbutton/claude-local}"
    local cc cxx major hostprefix mm preferred="${PUSHBUTTON_HOST_GCC:-12}" max_major=14 nvcc_version
    [[ "$preferred" =~ ^(11|12|13|14)$ ]] || { echo "PUSHBUTTON_HOST_GCC must be 11–14" >&2; return 1; }
    nvcc_version="$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p' | tail -1 || true)"
    case "$nvcc_version" in 12.0|12.1|12.2|12.3) max_major=12;; 12.4|12.5|12.6|12.7) max_major=13;; esac
    if (( preferred > max_major )); then
        echo "Requested GCC $preferred exceeds the conservative host compiler range for CUDA $nvcc_version." >&2; return 1
    fi

    # Respect an explicitly selected complete C/C++ toolchain when it is both
    # modern enough for current dependencies and accepted by CUDA 12.x.
    cc="${CC:-$(command -v gcc 2>/dev/null || true)}"
    cxx="${CXX:-$(command -v g++ 2>/dev/null || true)}"
    major="$(claude_local_hostcc_major "$cc" 2>/dev/null || true)"
    if [[ "$major" =~ ^[0-9]+$ ]] && (( major >= 11 && major <= max_major )) &&
       { [[ -z "${PUSHBUTTON_HOST_GCC:-}" ]] || [[ "$major" == "$preferred" ]]; } && \
       [[ -n "$cxx" ]] && claude_local_use_hostcc "$cc" "$cxx"; then
        export PUSHBUTTON_HOSTCC_KEY="gcc$major"
        if [[ "$cc" == "$state/gcc-$major/bin/"* ]]; then
            claude_local_private_runtime "$state/gcc-$major" || return 1
        fi
        return 0
    fi

    if [[ -n "$cc" ]]; then
        major="$(claude_local_hostcc_major "$cc" 2>/dev/null || true)"
        if [[ "$major" =~ ^[0-9]+$ ]] && (( major < 11 )); then
            echo "[claude-local] GCC $major is too old for a reliable current llama.cpp/BoringSSL build; selecting a compatible compiler privately." >&2
        elif [[ "$major" =~ ^[0-9]+$ ]] && (( major > 14 )); then
            echo "[claude-local] GCC $major is newer than the CUDA 12.x supported host range; selecting a compatible compiler privately." >&2
        fi
    fi

    # Prefer a stable GCC 12 toolchain on older hosts, without changing system
    # defaults. An explicit PUSHBUTTON_HOST_GCC selects a different major.
    if command -v "gcc-$preferred" >/dev/null 2>&1 && command -v "g++-$preferred" >/dev/null 2>&1; then
        cc="$(command -v "gcc-$preferred")"; cxx="$(command -v "g++-$preferred")"
        claude_local_use_hostcc "$cc" "$cxx" || return 1
        export PUSHBUTTON_HOSTCC_KEY="gcc$preferred"
        echo "[claude-local] Using GCC $preferred for llama.cpp and CUDA host compilation: $CC" >&2
        return 0
    fi

    hostprefix="$state/gcc-$preferred"
    if [[ ! -x "$hostprefix/bin/gcc" || ! -x "$hostprefix/bin/g++" ]]; then
        mm="$(claude_local_bootstrap_micromamba "$state")" || return 1
        echo "[claude-local] Installing private GCC $preferred compiler (system compiler unchanged)..." >&2
        claude_local_install_private_hostcc "$mm" "$state" "$hostprefix" "$preferred" || return 1
    fi
    claude_local_use_hostcc "$hostprefix/bin/gcc" "$hostprefix/bin/g++" || return 1
    claude_local_private_runtime "$hostprefix" || return 1
    export PUSHBUTTON_HOSTCC_KEY="gcc$preferred"
    echo "[claude-local] Using private GCC $preferred for llama.cpp and CUDA host compilation: $CC" >&2
}
