"""Build a private Ollama with an older, driver-compatible CUDA toolkit."""
import fcntl
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

from ollama_user_install import binary_version, download, latest_release, version, writable_directory


def legacy_gpu_arches(devices):
    """Return CUDA architectures if any selected GPU has a pre-550 driver."""
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,driver_version,compute_cap", "--format=csv,noheader"],
        text=True)
    rows = {}
    for line in raw.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3:
            rows[parts[0]] = parts[1:]
    if any(gpu not in rows for gpu in devices):
        raise RuntimeError("Cannot determine NVIDIA driver/architecture for all selected GPUs.")
    try:
        old = any(int(rows[gpu][0].split(".")[0]) < 550 for gpu in devices)
        if not old:
            return None
        arches = sorted({int(rows[gpu][1].replace(".", "")) for gpu in devices})
    except ValueError as exc:
        raise RuntimeError("Cannot parse NVIDIA driver/compute capability.") from exc
    return arches


def cuda_toolkit():
    configured = os.environ.get("OLLAMA_LOCAL_CUDA_ROOT")
    nvcc = str(Path(configured).expanduser() / "bin/nvcc") if configured else shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("Pre-550 NVIDIA driver requires a compatible local CUDA toolkit. "
                           "Install CUDA 12.3 in your user space or set OLLAMA_LOCAL_CUDA_ROOT.")
    nvcc = Path(nvcc).resolve()
    info = subprocess.check_output([str(nvcc), "--version"], text=True)
    match = re.search(r"release\s+(12)\.([0-3])(?:,|\s)", info)
    if not match:
        raise RuntimeError("For a pre-550 driver, this fallback requires CUDA 12.0–12.3; "
                           f"found {nvcc}: {info.strip()}")
    return nvcc.parent.parent, f"{match[1]}.{match[2]}"


def ensure_go(root, required):
    existing = shutil.which("go")
    if existing:
        result = subprocess.run([existing, "version"], capture_output=True, text=True)
        if result.returncode == 0 and version(result.stdout) and version(result.stdout) >= version(required):
            return Path(existing).resolve()
    arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(platform.machine())
    if not arch:
        raise RuntimeError("No automatic Go download for this CPU architecture.")
    target = root / ("go" + required + "-" + arch)
    if (target / "bin/go").is_file():
        return target / "bin/go"
    filename = f"go{required}.linux-{arch}.tar.gz"
    with urlopen("https://go.dev/dl/?mode=json&include=all", timeout=30) as response:
        releases = json.load(response)
    asset = next((f for release in releases for f in release.get("files", [])
                  if f.get("filename") == filename), None)
    if not asset or not asset.get("sha256"):
        raise RuntimeError(f"Cannot verify official Go archive {filename}.")
    print(f"Installing Go {required} locally (no sudo).", flush=True)
    with tempfile.TemporaryDirectory(prefix=".go-", dir=root) as tmp:
        work = Path(tmp)
        archive = work / filename
        download({"browser_download_url": "https://go.dev/dl/" + filename,
                  "digest": "sha256:" + asset["sha256"], "size": asset.get("size")}, archive)
        subprocess.run(["tar", "-xzf", str(archive), "-C", str(work)], check=True)
        (work / "go").rename(target)
    return target / "bin/go"


def build_failure_summary(logfile, start=0):
    """Prioritize actual diagnostics over interleaved successful make targets."""
    with logfile.open("r", errors="replace") as stream:
        stream.seek(start)
        lines = stream.read().splitlines()
    pattern = re.compile(
        r"fatal error|error:|undefined reference|cannot find|not found|"
        r"no such file|killed|requires go|requires.*version|"
        r"^#\s+\S+|^go:|Error [1-9]|CMake Error|FAILED:",
        re.I)
    unique = list(dict.fromkeys(line for line in lines if pattern.search(line)))
    if len(unique) > 15:
        unique = unique[:9] + unique[-6:]
    return "\n".join(line[:240] for line in (unique or lines[-15:]))


def ollama_version_flag(tag):
    # Upstream defaults to 0.0.0 even when the source is a tagged checkout.
    if not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
        raise ValueError(f"Invalid Ollama release tag: {tag!r}")
    return f"-DOLLAMA_VERSION={tag[1:]}"


def legacy_cpu_cmake_flags():
    # Ollama's local runner requests ALL_VARIANTS by default, including
    # Sapphire Rapids (AVX512-BF16 and AMX), which GCC 9 cannot compile.
    # Top-level GGML cache arguments are forwarded after its default args.
    # Keep dynamic CPU backend support and use the portable CPU variant.
    return ["-DGGML_CPU_ALL_VARIANTS=OFF",
            "-DGGML_NATIVE=OFF",
            "-DGGML_AVX512_BF16=OFF",
            "-DGGML_AMX_TILE=OFF",
            "-DGGML_AMX_INT8=OFF",
            "-DGGML_AMX_BF16=OFF",
            "-DGGML_AVX_VNNI=OFF"]


def ensure_legacy_ollama(arches, no_update=False):
    toolkit, cuda = cuda_toolkit()
    root = writable_directory(os.environ.get("OLLAMA_FLEET_INSTALL_DIR",
                               str(Path.home() / ".local/share/pushbutton/ollama")))
    key = "cuda" + cuda + "-sm" + "-".join(map(str, arches))
    cache = writable_directory(root / "source-builds" / key)
    with (cache / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cached = []
        for prefix in cache.glob("v*"):
            binary = prefix / "bin/ollama"
            if binary.is_file() and (prefix / "lib/ollama/cuda_v12/libggml-cuda.so").is_file():
                v = binary_version(binary)
                if v:
                    cached.append((v, binary))
        best = max(cached, default=(None, None), key=lambda pair: pair[0])
        if no_update and best[1]:
            return str(best[1])
        try:
            tag = latest_release()["tag_name"]
        except (OSError, ValueError, KeyError) as exc:
            if best[1]:
                print(f"Release check failed; reusing compatible source build: {best[1]}", flush=True)
                return str(best[1])
            # The installed official binary can identify the exact source tag
            # when the release API is temporarily unavailable.
            installed = binary_version(root / "current/bin/ollama")
            if not installed:
                raise RuntimeError(f"Cannot resolve Ollama source version: {exc}") from exc
            tag = "v" + ".".join(map(str, installed))
        if not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
            raise RuntimeError(f"Unexpected stable source tag {tag!r}")
        if best[1] and best[0] >= version(tag):
            print(f"Reusing driver-compatible Ollama: {best[1]}", flush=True)
            return str(best[1])
        for name in ("git", "cmake", "gcc", "g++", "tar"):
            if not shutil.which(name):
                raise RuntimeError(f"Source build requires {name} on PATH (no sudo attempted).")
        arch_arg = ";".join(f"{a}-real" for a in arches)
        jobs = max(1, int(os.environ.get("OLLAMA_BUILD_JOBS", "8")))
        logfile = cache / (tag + "-build.log")
        print(f"Building Ollama {tag} with CUDA {cuda}, architectures {arch_arg}, "
              f"no sudo. Build log: {logfile}", flush=True)
        # Preserve source, CMake state, and compiled objects on failed builds.
        work = writable_directory(cache / ("work-" + tag))
        src, build, prefix = work / "src", work / "build", work / "install"
        if build.exists():
            print(f"Resuming existing build: {build}", flush=True)
        log_start = logfile.stat().st_size if logfile.exists() else 0
        with logfile.open("a") as log:
            def run(cmd, env=None):
                log.write("\n$ " + " ".join(map(str, cmd)) + "\n")
                log.flush()
                try:
                    subprocess.run(list(map(str, cmd)), check=True, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
                except subprocess.CalledProcessError as exc:
                    summary = build_failure_summary(logfile, log_start)
                    raise RuntimeError(f"Source build failed; preserved {work}; see {logfile}\n{summary}") from exc
            if not src.exists():
                run(["git", "clone", "--depth", "1", "--branch", tag,
                     "https://github.com/ollama/ollama.git", src])
            else:
                if not (src / ".git").exists() or not (src / "go.mod").is_file():
                    raise RuntimeError(f"Incomplete source checkout at {src}; preserved for inspection.")
                run(["git", "-C", src, "diff", "--exit-code", "HEAD", "--"])
                head = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
                expected = subprocess.check_output(["git", "-C", str(src), "rev-parse", tag + "^{commit}"], text=True).strip()
                if head != expected:
                    raise RuntimeError(f"Unexpected source revision at {src}; refusing to reuse it.")
            match = re.search(r"^go\s+(\d+\.\d+\.\d+)\s*$", (src / "go.mod").read_text(), re.M)
            if not match:
                raise RuntimeError("Cannot determine required Go toolchain from go.mod.")
            go = ensure_go(root, match[1])
            env = dict(os.environ, PATH=os.pathsep.join([str(go.parent), str(toolkit / "bin"), os.environ.get("PATH", "")]),
                       CUDACXX=str(toolkit / "bin/nvcc"), CUDA_HOME=str(toolkit),
                       GOTOOLCHAIN="local")
            run(["cmake", "-S", src, "-B", build,
                 "-DOLLAMA_LLAMA_BACKENDS=cuda_v12",
                 ollama_version_flag(tag),
                 *legacy_cpu_cmake_flags(),
                 "-DCMAKE_BUILD_TYPE=Release",
                 f"-DCMAKE_CUDA_ARCHITECTURES={arch_arg}",
                 f"-DCUDAToolkit_ROOT={toolkit}",
                 f"-DGO_EXECUTABLE={go}",
                 "-DCMAKE_CUDA_FLAGS=-Wno-deprecated-gpu-targets -t 2"], env)
            run(["cmake", "--build", build, "--parallel", jobs], env)
            run(["cmake", "--install", build, "--prefix", prefix], env)
        binary = prefix / "bin/ollama"
        backend = prefix / "lib/ollama/cuda_v12"
        if not binary.is_file() or not (backend / "libggml-cuda.so").is_file():
            raise RuntimeError(f"Build completed without expected CUDA runtime payload. See {logfile}.")
        # Keep CUDA runtime lookup local to the compatible distribution.
        # Do not copy libcuda: the kernel-matched system driver is required.
        for name in ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"):
            dest = backend / name
            if not dest.exists():
                source = next((p for p in (toolkit / "lib64" / name,
                                          toolkit / "targets/x86_64-linux/lib" / name,
                                          toolkit / "targets/aarch64-linux/lib" / name) if p.is_file()), None)
                if source:
                    shutil.copy2(source.resolve(), dest)
        reported = binary_version(binary)
        if reported != version(tag):
            result = subprocess.run([str(binary), "--version"],
                                    env=dict(os.environ, OLLAMA_HOST="127.0.0.1:0"),
                                    capture_output=True, text=True, timeout=10)
            detail = (result.stdout + "\n" + result.stderr).strip()[:400]
            raise RuntimeError(f"Source-built executable reported {reported}, expected {tag}; "
                               f"exit={result.returncode}; {detail}. See {logfile}.")
        final = cache / tag
        if final.exists():
            raise RuntimeError(f"Existing incomplete build at {final}; preserve it and choose a different OLLAMA_FLEET_INSTALL_DIR.")
        prefix.rename(final)
        print(f"Compatible build ready: {final / 'bin/ollama'}", flush=True)
        return str(final / "bin/ollama")
