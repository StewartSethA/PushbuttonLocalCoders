"""User-owned, version-aware Ollama provisioning for private Linux fleets."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen
from contextlib import redirect_stdout

RELEASE_API = "https://api.github.com/repos/ollama/ollama/releases/latest"


def writable_directory(path):
    """Exercise actual directory permissions (ACLs, mounts, quotas), not group guesses."""
    path = Path(path).expanduser()
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix=".pushbutton-write-", dir=path):
            pass
    except OSError as exc:
        raise RuntimeError(f"User {os.geteuid()} cannot write to {path}: {exc}") from exc
    return path.resolve()


def version(text):
    matches = re.findall(r"\bv?(\d+)\.(\d+)\.(\d+)\b", text)
    return tuple(map(int, matches[-1])) if matches else None


def binary_version(path):
    if not path:
        return None
    try:
        # Do not ask a different, already-running system daemon for its version.
        env = dict(os.environ, OLLAMA_HOST="127.0.0.1:0")
        result = subprocess.run([str(path), "--version"], env=env,
                                capture_output=True, text=True, timeout=10)
        return version(result.stdout + "\n" + result.stderr)
    except (OSError, subprocess.TimeoutExpired):
        return None


def latest_release():
    req = Request(RELEASE_API, headers={"User-Agent": "PushbuttonLocalCoders",
                                       "Accept": "application/vnd.github+json"})
    with urlopen(req, timeout=15) as response:
        return json.load(response)


def linux_asset(release):
    arch = {"x86_64": "amd64", "aarch64": "arm64", "arm64": "arm64"}.get(platform.machine())
    if platform.system() != "Linux" or not arch:
        raise RuntimeError("Automatic NVIDIA fleet installation supports Linux x86_64 and ARM64.")
    for name in (f"ollama-linux-{arch}.tar.zst", f"ollama-linux-{arch}.tgz"):
        for asset in release.get("assets", []):
            if asset.get("name") == name:
                url = asset.get("browser_download_url", "")
                if not url.startswith("https://github.com/ollama/ollama/releases/download/"):
                    raise RuntimeError("Unexpected Ollama release asset URL.")
                return asset
    raise RuntimeError(f"Official Ollama release has no Linux {arch} archive.")


def download(asset, path):
    digest = hashlib.sha256()
    req = Request(asset["browser_download_url"], headers={"User-Agent": "PushbuttonLocalCoders"})
    with urlopen(req, timeout=120) as response, path.open("wb") as out:
        while True:
            data = response.read(1024 * 1024)
            if not data:
                break
            out.write(data)
            digest.update(data)
    expected = asset.get("digest")
    if expected and expected != "sha256:" + digest.hexdigest():
        raise RuntimeError("Ollama release archive checksum mismatch.")
    if asset.get("size") and path.stat().st_size != asset["size"]:
        raise RuntimeError("Ollama release archive size mismatch.")


def extract_archive(archive, dest, work):
    if archive.name.endswith(".tgz"):
        subprocess.run(["tar", "-xzf", str(archive), "-C", str(dest)], check=True)
        return
    # GNU tar needs a zstd executable. Some clusters have neither zstd nor
    # administrator permissions; install only a private Python decompressor.
    if shutil.which("zstd"):
        subprocess.run(["tar", "--zstd", "-xf", str(archive), "-C", str(dest)], check=True)
        return
    try:
        import zstandard
    except ImportError:
        deps = work / "python-deps"
        subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(deps),
                        "zstandard"], check=True)
        sys.path.insert(0, str(deps))
        import zstandard
    with archive.open("rb") as source:
        with zstandard.ZstdDecompressor().stream_reader(source) as reader:
            with subprocess.Popen(["tar", "-xf", "-", "-C", str(dest)],
                                  stdin=subprocess.PIPE) as tar:
                shutil.copyfileobj(reader, tar.stdin, length=1024 * 1024)
                tar.stdin.close()
                if tar.wait():
                    raise RuntimeError("Could not extract Ollama archive.")


def provision(root, release):
    asset = linux_asset(release)
    tag = release.get("tag_name", "")
    if not re.fullmatch(r"v?\d+\.\d+\.\d+", tag):
        raise RuntimeError(f"Unexpected stable Ollama release tag: {tag!r}")
    # Download and validate before publishing an atomic pointer. Keep previous
    # version directories intact; other running fleets may still use them.
    with tempfile.TemporaryDirectory(prefix=".install-", dir=root) as tmp:
        work = Path(tmp)
        archive = work / asset["name"]
        print(f"Downloading official Ollama {tag} to user-owned {root}", flush=True)
        download(asset, archive)
        dest = work / "distribution"
        dest.mkdir()
        extract_archive(archive, dest, work)
        binary = dest / "bin/ollama"
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise RuntimeError("Downloaded Ollama archive has no executable bin/ollama.")
        if binary_version(binary) != version(tag):
            raise RuntimeError("Downloaded Ollama executable did not report the expected version.")
        final = Path(tempfile.mkdtemp(prefix=tag + "-", dir=root))
        final.rmdir()
        dest.rename(final)
        link = work / "current"
        link.symlink_to(final.name)
        # The link must be relative to root once moved, not to work.
        os.replace(link, root / "current")
        return final / "bin/ollama"


def ensure_ollama(no_update=False):
    root = Path(os.environ.get("OLLAMA_FLEET_INSTALL_DIR",
                               str(Path.home() / ".local/share/pushbutton/ollama"))).expanduser()
    private = root / "current/bin/ollama"
    candidates = [str(private)] if private.is_file() else []
    system = shutil.which("ollama")
    if system and system not in candidates:
        candidates.append(system)
    installed = [(v, Path(p).resolve()) for p in candidates if (v := binary_version(p))]
    best = max(installed, default=(None, None), key=lambda entry: entry[0])
    if no_update and best[1]:
        print(f"Using installed Ollama {best[0]} at {best[1]} (update check disabled).", flush=True)
        return str(best[1])
    try:
        release = latest_release()
        wanted = version(release.get("tag_name", ""))
        if wanted is None:
            raise ValueError("invalid release metadata")
    except (OSError, ValueError) as exc:
        if best[1]:
            print(f"Could not check Ollama releases ({exc}); reusing {best[1]}.", file=sys.stderr)
            return str(best[1])
        raise RuntimeError(f"Cannot check official Ollama releases and no usable local binary: {exc}") from exc
    if best[1] and best[0] >= wanted:
        print(f"Ollama is current: {best[1]}", flush=True)
        return str(best[1])
    root = writable_directory(root)
    print(f"Installing/updating Ollama as UID {os.geteuid()} without sudo or system service changes.", flush=True)
    with (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if binary_version(private) and binary_version(private) >= wanted:
            return str(private.resolve())
        return str(provision(root, release))


if __name__ == "__main__":
    # Shell callers capture exactly one executable path. Keep diagnostics visible.
    try:
        with redirect_stdout(sys.stderr):
            binary = ensure_ollama(no_update="--no-update" in sys.argv[1:])
        print(binary)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Ollama provisioning failed: {exc}", file=sys.stderr)
        sys.exit(1)
