"""Shared, fail-closed GGUF source resolution using only the standard library."""
import hashlib
import http.client
import ipaddress
import json
import os
import pathlib
import re
import socket
import struct
import urllib.parse
import urllib.request
import urllib.error
import tempfile
import time
import sys
import math
import email.utils
from datetime import datetime, timezone

MAX_PREFIX = 8 * 1024 * 1024
MAX_LOCAL_GGUF_PREFIX = 64 * 1024 * 1024
HF_HOST = "huggingface.co"
_REJECTED_AUTH = set()
_RATE_LIMITED_UNTIL = 0.0


def validate_url(url, dns=True, signed_redirect=False):
    if not isinstance(url, str) or any(ord(c) < 33 or ord(c) == 127 for c in url):
        raise ValueError("Unsafe URL characters")
    parsed = urllib.parse.urlsplit(url)
    decoded = urllib.parse.unquote(url)
    if any(ord(c) < 32 or ord(c) == 127 for c in decoded) or "\\" in decoded:
        raise ValueError("Unsafe encoded URL characters")
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.fragment or "\\" in url):
        raise ValueError("GGUF URLs must be public HTTPS without credentials or fragments")
    try:
        port = parsed.port or 443
    except ValueError as error:
        raise ValueError("Invalid URL port") from error
    if port != 443:
        raise ValueError("Only HTTPS port 443 is supported")
    for key, _ in urllib.parse.parse_qsl(parsed.query):
        if not signed_redirect and re.search(r"token|auth|key|secret|password|credential|signature", key, re.I):
            raise ValueError("Credential-bearing URL query is not allowed")
    host = parsed.hostname.rstrip(".").lower()
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError("URL host is not public")
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        if not dns:
            return url
        try:
            addresses = [ipaddress.ip_address(item[4][0])
                         for item in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
        except OSError as error:
            raise ValueError("Cannot validate public URL host") from error
    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("URL host resolves to a non-public address")
    return url


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl, signed_redirect=True)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and urllib.parse.urlsplit(newurl).hostname != HF_HOST:
            redirected.remove_header("Authorization")
        return redirected


class _PublicHTTPSConnection(http.client.HTTPSConnection):
    def connect(self):
        super().connect()
        # Re-check the actual peer before any HTTP bytes are sent (DNS rebinding).
        if not ipaddress.ip_address(self.sock.getpeername()[0]).is_global:
            self.close()
            raise ValueError("HTTPS connected to a non-public address")


class _PublicHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_PublicHTTPSConnection, req, context=self._context)


def safe_open(request, timeout=30):
    if isinstance(request, str):
        request = urllib.request.Request(request)
    validate_url(request.full_url, signed_redirect=getattr(request, "_validated_redirect", False))
    if urllib.parse.urlsplit(request.full_url).hostname != HF_HOST:
        request.remove_header("Authorization")
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _SafeRedirect(),
                                       _PublicHTTPSHandler()).open(request, timeout=timeout)


def hf_headers():
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        home = os.environ.get("HF_HOME", str(
            pathlib.Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "huggingface"))
        path = pathlib.Path(os.path.expandvars(os.environ.get(
            "HF_TOKEN_PATH", str(pathlib.Path(home) / "token")))).expanduser()
        if path.is_file():
            token = path.read_text().strip()
    if token and any(ord(c) < 32 or ord(c) == 127 for c in token):
        raise ValueError("Invalid HF token")
    auth = "Bearer " + token if token else None
    return {"Authorization": auth} if auth and auth not in _REJECTED_AUTH else {}


def offline():
    return any(os.environ.get(name, "").lower() in ("1", "true", "yes", "on")
               for name in ("HF_HUB_OFFLINE", "PUSHBUTTON_HF_OFFLINE"))


def hf_open(request, timeout=30):
    """Authenticated HF request, with one public retry on rejected credentials.

    Do not treat a genuine 429 as an expired token or evade a rate limit.
    Respect short Retry-After windows; report longer waits without hammering HF.
    """
    global _RATE_LIMITED_UNTIL
    if offline():
        raise ValueError("Hugging Face offline mode: network access disabled")
    if time.monotonic() < _RATE_LIMITED_UNTIL:
        raise ValueError("Hugging Face rate-limit cooldown is active; use cached models or retry later")
    rejected = False
    retries = 0
    while True:
        try:
            return safe_open(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            if (error.code == 401 and request.get_header("Authorization") and not rejected):
                rejected = True
                _REJECTED_AUTH.add(request.get_header("Authorization"))
                request.remove_header("Authorization")
                print("[pushbutton] Hugging Face token rejected; trying public access once. "
                      "Renew credentials with hf auth login for authenticated downloads.", file=sys.stderr)
                error.close()
                continue
            if error.code == 429:
                retry_after = error.headers.get("Retry-After", "") if error.headers else ""
                try:
                    delay = float(retry_after)
                except ValueError:
                    try:
                        delay = (email.utils.parsedate_to_datetime(retry_after) -
                                 datetime.now(timezone.utc)).total_seconds()
                    except (ValueError, TypeError, OverflowError):
                        delay = 2 ** (retries + 1)
                if retries < 2 and 0 <= delay <= 10:
                    retries += 1
                    error.close()
                    time.sleep(delay)
                    continue
                _RATE_LIMITED_UNTIL = time.monotonic() + max(30, delay)
                error.close()
                raise ValueError("Hugging Face rate limited (HTTP 429). "
                                 "Wait for the rate-limit window to reset; check/renew HF_TOKEN "
                                 "or run hf auth login. Cached models remain available.") from error
            if error.code in (401, 403):
                error.close()
                raise ValueError("Hugging Face authorization failed; renew HF_TOKEN or run "
                                 "hf auth login and confirm repository access.") from error
            raise


def configured_cache():
    return (os.environ.get("CLAUDE_LOCAL_CACHE") or os.environ.get("PUSHBUTTON_LOCAL_CACHE")
            or os.environ.get("HF_HUB_CACHE"))


def cache_search_roots(cache):
    """Search configured storage first, then established HF/llama caches."""
    home = pathlib.Path(os.environ.get("XDG_CACHE_HOME") or pathlib.Path.home() / ".cache")
    hf_home = pathlib.Path(os.environ.get("HF_HOME") or home / "huggingface")
    candidates = [cache, os.environ.get("HF_HUB_CACHE"),
                  os.environ.get("HUGGINGFACE_HUB_CACHE"), hf_home / "hub",
                  os.environ.get("LLAMA_CACHE"), home / "llama.cpp"]
    for extra in os.environ.get("PUSHBUTTON_MODEL_SEARCH_PATH", "").split(os.pathsep):
        if extra:
            candidates.append(extra)
    return list(dict.fromkeys(pathlib.Path(p).expanduser().resolve()
                              for p in candidates if p))


def repo_roots(cache, repo):
    name = "models--" + repo.replace("/", "--")
    return list(dict.fromkeys(root / prefix / name
                 for root in cache_search_roots(cache)
                 for prefix in ("", "hub", "hf/hub", "llama")))


def local_metadata(cache, repo, revision="main"):
    for root in repo_roots(cache, repo):
        paths = [root / "metadata.json"]
        if re.fullmatch(r"[a-fA-F0-9]{40,64}", revision):
            paths.insert(0, root / revision / "metadata.json")
        for path in paths:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if (isinstance(data, dict) and isinstance(data.get("siblings"), list)
                        and data.get("id", repo) == repo
                        and (revision == "main" or data.get("sha") == revision)):
                    return data
            except (OSError, ValueError):
                pass
    return None


def store_metadata(cache, repo, data, revision="main"):
    root = repo_roots(cache, repo)[0]
    sha = data.get("sha", "")
    directories = [root / sha] if isinstance(sha, str) and re.fullmatch(r"[a-fA-F0-9]{40,64}", sha) else []
    if revision == "main":
        directories.append(root)
    for directory in directories:
        staging = None
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix=".metadata-",
                                             dir=directory, delete=False) as stream:
                staging = pathlib.Path(stream.name)
                json.dump(data, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(staging, directory / "metadata.json")
        except OSError as error:
            print(f"Warning: could not cache HF metadata for {repo}: {error}", file=sys.stderr)
        finally:
            if staging is not None:
                staging.unlink(missing_ok=True)


def local_file_candidates(cache, repo, revision, item, include_flat=True):
    name = item["name"]
    digest = item.get("sha256")
    for root in repo_roots(cache, repo):
        if re.fullmatch(r"[a-fA-F0-9]{40,64}", revision or ""):
            yield root / revision / name
            yield root / "snapshots" / revision / name
        if isinstance(digest, str) and re.fullmatch(r"[a-fA-F0-9]{40,64}", digest):
            yield root / "blobs" / digest
    # Flat llama.cpp paths are unversioned; only use for the mutable main
    # selector, with the exact inventory size, never for an explicit commit.
    if include_flat:
        for base in cache_search_roots(cache):
            yield base / (repo.replace("/", "_") + "_" + name.replace("/", "_"))


def complete_local_file(path, size):
    try:
        resolved = path.resolve()
        return (path.is_file() and path.stat().st_size == size
                and not any(part.endswith((".incomplete", ".downloadInProgress", ".part", ".aria2"))
                            for part in resolved.parts)
                and not pathlib.Path(str(path) + ".aria2").exists()
                and not pathlib.Path(str(resolved) + ".aria2").exists())
    except OSError:
        return False


def cached_files(cache, source, data):
    """Return exact complete files from a known inventory, without networking."""
    from pushbutton_download import select_files
    if not data:
        return None
    revision = data.get("sha", "")
    if not isinstance(revision, str) or not re.fullmatch(r"[a-fA-F0-9]{40,64}", revision):
        return None
    if source["revision"] != "main" and revision != source["revision"]:
        return None
    try:
        files = select_files(data, source["selector"])
    except (ValueError, TypeError):
        return None
    for item in files:
        candidates = local_file_candidates(cache, source["repo"], revision, item,
                                           include_flat=source["revision"] == "main")
        path = next((p for p in candidates if complete_local_file(p, item["size"])), None)
        if path is None:
            return None
        item["local_path"] = str(path)
    return files


def cache_debug(message):
    if os.environ.get("PUSHBUTTON_CACHE_DEBUG") == "1":
        print("[pushbutton] Cache: " + message, file=sys.stderr)


def validate_legacy_file(path, size):
    limit = min(MAX_PREFIX, size)
    with path.open("rb") as stream:
        while True:
            stream.seek(0)
            try:
                return read_gguf_metadata(stream.read(limit), file_size=size,
                                          max_prefix=MAX_LOCAL_GGUF_PREFIX)
            except _NeedMore:
                if limit >= min(MAX_LOCAL_GGUF_PREFIX, size):
                    raise ValueError("GGUF header exceeds local validation limit or is incomplete")
                limit = min(limit * 2, size, MAX_LOCAL_GGUF_PREFIX)


def recover_cached_inventory(cache, source):
    from pushbutton_download import select_files
    repo = source["repo"]
    for root in repo_roots(cache, repo):
        for parent in (root, root / "snapshots"):
            if not parent.is_dir():
                continue
            for directory in sorted(parent.iterdir(), reverse=True):
                rev = directory.name
                if (not directory.is_dir() or not re.fullmatch(r"[a-fA-F0-9]{40,64}", rev)
                        or (source["revision"] != "main" and source["revision"] != rev)
                        or local_metadata(cache, repo, rev) is not None):
                    continue
                entries = []
                try:
                    for path in directory.rglob("*.gguf"):
                        size = path.stat().st_size
                        if complete_local_file(path, size):
                            entries.append({"rfilename": path.relative_to(directory).as_posix(), "size": size})
                    data = {"id": repo, "sha": rev, "siblings": entries, "local_recovered": True}
                    selected = select_files(data, source["selector"])
                    for item in selected:
                        path = directory / item["name"]
                        validate_legacy_file(path, item["size"])
                        item["local_path"] = str(path)
                    # Persist only the validated selection, not unrelated
                    # uninspected files; don't replace the online main manifest.
                    return {**data, "siblings": [e for e in entries
                              if e["rfilename"] in {f["name"] for f in selected}]}, selected
                except (OSError, ValueError, UnicodeError) as error:
                    if entries:
                        cache_debug(f"{directory}: {error}")
                    continue
    if source["revision"] == "main" and local_metadata(cache, repo) is None:
        # Old hf download --local-dir layouts have no immutable revision.
        # Restrict them to directory names that identify the exact repository.
        unversioned = list(dict.fromkeys(
            [p for root in repo_roots(cache, repo) for p in (root, root / "main")]
            + [base / repo for base in cache_search_roots(cache)]))
        for directory in unversioned:
            found = recover_unversioned_inventory(directory, source)
            if found:
                return found
        for base in cache_search_roots(cache):
            files = recover_flat_inventory(base, source)
            if files:
                return files
    return None


def recover_unversioned_inventory(directory, source):
    from pushbutton_download import select_files
    if not directory.is_dir():
        return None
    entries = []
    try:
        for path in directory.iterdir():
            # Include quant subdirectories but not immutable revision, blob,
            # or snapshot directories; those are handled separately.
            paths = [path] if path.is_file() else (
                path.rglob("*.gguf") if re.fullmatch(r"(?:UD-)?(?:IQ|Q|BF|F)\d[A-Za-z0-9_.-]*", path.name, re.I) else [])
            for file in paths:
                if file.suffix.lower() != ".gguf":
                    continue
                size = file.stat().st_size
                if complete_local_file(file, size):
                    entries.append({"rfilename": file.relative_to(directory).as_posix(), "size": size})
        data = {"id": source["repo"], "siblings": entries, "local_only": True}
        selected = select_files(data, source["selector"])
        for item in selected:
            path = directory / item["name"]
            validate_legacy_file(path, item["size"])
            item["local_path"] = str(path)
        return data, selected
    except (OSError, ValueError, UnicodeError) as error:
        if entries:
            cache_debug(f"{directory}: {error}")
    return None


def recover_flat_inventory(base, source):
    from pushbutton_download import select_files
    repo = source["repo"]
    if base.is_dir():
        prefix = repo.replace("/", "_") + "_"
        entries = []
        try:
            for path in base.glob(prefix + "*.gguf"):
                size = path.stat().st_size
                if complete_local_file(path, size):
                    entries.append({"rfilename": path.name[len(prefix):], "size": size})
            data = {"id": repo, "siblings": entries, "local_only": True}
            selected = select_files(data, source["selector"])
            for item in selected:
                path = base / (prefix + item["name"])
                validate_legacy_file(path, item["size"])
                item["local_path"] = str(path)
            return data, selected
        except (OSError, ValueError, UnicodeError) as error:
            if entries:
                cache_debug(f"{base}: {error}")
    return None


def local_quant_selectors(cache, repo):
    """Candidate quant suffixes from local repo-scoped filenames only."""
    names = set()
    metadata = local_metadata(cache, repo)
    if metadata:
        for entry in metadata["siblings"]:
            if not isinstance(entry, dict):
                continue
            name = entry.get("rfilename", "")
            try:
                _filename(name)
                size = entry.get("size") or (entry.get("lfs") or {}).get("size")
                if not name.lower().endswith(".gguf") or type(size) is not int or size <= 0:
                    continue
                item = {"name": name, "sha256": (entry.get("lfs") or {}).get("sha256")}
                if any(complete_local_file(p, size) for p in local_file_candidates(
                        cache, repo, metadata.get("sha"), item)):
                    names.add(name)
            except (ValueError, TypeError, AttributeError):
                continue
    for root in repo_roots(cache, repo):
        if root.is_dir():
            names.update(path.name for path in root.rglob("*.gguf"))
    for base in cache_search_roots(cache):
        prefix = repo.replace("/", "_") + "_"
        if base.is_dir():
            names.update(path.name[len(prefix):] for path in base.glob(prefix + "*.gguf"))
            directory = base / repo
            if directory.is_dir():
                names.update(path.name for path in directory.rglob("*.gguf"))
    quants = set()
    for filename in names:
        name = pathlib.PurePosixPath(filename).name
        match = re.search(r"(?:^|[-.])((?:UD-)?(?:IQ|Q|TQ|MXFP|NVFP|FP|BF|F)[0-9]+(?:_[A-Z0-9]+)*)"
                          r"(?=(?:-[0-9]{5}-OF-[0-9]{5})?\.GGUF$)", name, re.I)
        if match and not re.search(r"mmproj|(?:^|[-.])mtp(?:[-.]|$)", name, re.I):
            quants.add(match[1].upper())
    return sorted(quants)


def find_cached(text, cache):
    """Return a verified local inventory for this selector, or None."""
    source = parse_source(text)
    if not source["repo"] or not cache:
        return None
    data = local_metadata(cache, source["repo"], source["revision"])
    files = cached_files(cache, source, data)
    if files:
        return data, files
    # Older fully downloaded revisions remain usable after main moves.
    if source["revision"] == "main":
        for root in repo_roots(cache, source["repo"]):
            if not root.is_dir():
                continue
            for directory in sorted(root.iterdir(), reverse=True):
                if not re.fullmatch(r"[a-fA-F0-9]{40,64}", directory.name):
                    continue
                older = local_metadata(cache, source["repo"], directory.name)
                files = cached_files(cache, {**source, "revision": directory.name}, older)
                if files:
                    return older, files
    found = recover_cached_inventory(cache, source)
    if not found:
        cache_debug(f"No complete {text} in " + ", ".join(map(str, cache_search_roots(cache))))
    return found


def _filename(name):
    path = pathlib.PurePosixPath(name)
    if (not name or path.is_absolute() or any(p in ("", ".", "..") for p in name.split("/"))
            or "\\" in name or any(ord(c) < 32 or ord(c) == 127 for c in name)):
        raise ValueError("Unsafe GGUF filename")
    return name


def parse_source(text):
    if not isinstance(text, str) or not text or text != text.strip() or any(
            ord(c) < 32 or ord(c) == 127 for c in text):
        raise ValueError("Invalid GGUF source")
    if text.startswith("https://"):
        validate_url(text, dns=False)
        parsed = urllib.parse.urlsplit(text)
        path = urllib.parse.unquote(parsed.path)
        if not path.lower().endswith(".gguf"):
            raise ValueError("Source URL must end with .gguf")
        if parsed.hostname == HF_HOST:
            match = re.fullmatch(r"/([\w.-]+/[\w.-]+)/resolve/([^/]+)/(.+)", path)
            if not match:
                raise ValueError("Expected Hugging Face /resolve/REV/path.gguf URL")
            repo, revision, selector = match.groups()
            if any(p in (".", "..") for p in repo.split("/")):
                raise ValueError("Unsafe Hugging Face repository")
            _filename(selector)
            if revision in (".", "..") or not re.fullmatch(r"[\w.-]+", revision):
                raise ValueError("Unsafe Hugging Face revision")
            return {"repo": repo, "revision": revision, "selector": selector, "url": text}
        _filename(path.rsplit("/", 1)[-1])
        return {"repo": None, "revision": "main", "selector": None, "url": text}
    value = text[3:] if text.startswith("hf:") else text
    location, colon, selector = value.partition(":")
    parts = location.split("/")
    if len(parts) < 2 or any(not re.fullmatch(r"[\w.-]+", p) or p in (".", "..")
                             for p in parts[:2]):
        raise ValueError("Expected owner/repo:quant or owner/repo/path.gguf")
    if len(parts) > 2:
        if colon:
            raise ValueError("Exact GGUF paths do not take a quant suffix")
        selector = _filename("/".join(parts[2:]))
        if not selector.lower().endswith(".gguf"):
            raise ValueError("Source path must end with .gguf")
    elif not colon:
        selector = "Q4_K_M"
    elif not selector:
        raise ValueError("Hugging Face source needs a quant selector")
    if not selector.lower().endswith(".gguf") and not re.fullmatch(
            r"[A-Za-z0-9_.-]+(?:,[A-Za-z0-9_.-]+)*", selector):
        raise ValueError("Invalid quant selector")
    _filename(selector)
    return {"repo": "/".join(parts[:2]), "revision": "main", "selector": selector, "url": None}


def is_source(text):
    try:
        parse_source(text)
        return True
    except (ValueError, TypeError):
        return False


def fetch_metadata(repo, revision="main"):
    url = (f"https://{HF_HOST}/api/models/{repo}/revision/"
           f"{urllib.parse.quote(revision, safe='')}?blobs=true")
    with hf_open(urllib.request.Request(url, headers=hf_headers())) as response:
        data = response.read(MAX_PREFIX + 1)
    if len(data) > MAX_PREFIX:
        raise ValueError("Hugging Face metadata exceeds safety limit")
    result = json.loads(data)
    if (not isinstance(result, dict) or not isinstance(result.get("siblings"), list)
            or result.get("id", repo) != repo):
        raise ValueError("Invalid Hugging Face metadata")
    return result


def base_model_ids(metadata):
    """Direct base-model declarations only; never follow fine-tune ancestry."""
    card = metadata.get("cardData") or {}
    if not isinstance(card, dict):
        return set()
    relation = card.get("base_model_relation")
    if relation and relation != "quantized":
        return set()
    values = card.get("base_model", [])
    values = [values] if isinstance(values, str) else values
    tags = metadata.get("tags") or []
    if not isinstance(values, list) or not isinstance(tags, list):
        return set()
    values = list(values)
    for tag in tags:
        if isinstance(tag, str) and tag.startswith("base_model:"):
            value = tag[len("base_model:"):]
            if ":" in value:
                kind, value = value.split(":", 1)
                if kind != "quantized":
                    return set()
            values.append(value)
    result = set()
    for value in values:
        if isinstance(value, str):
            try:
                if parse_source(value)["repo"] == value:
                    result.add(value)
            except ValueError:
                pass
    return result


def search_gguf_repositories(base_model):
    """Bounded Hub search; returned IDs still require model-card verification."""
    if parse_source(base_model)["repo"] != base_model:
        raise ValueError("Invalid base-model repository")
    query = urllib.parse.urlencode({
        "search": base_model.split("/")[-1], "filter": "gguf",
        "full": "true", "limit": 50,
    })
    url = f"https://{HF_HOST}/api/models?{query}"
    repos = []
    seen_pages = set()
    for _ in range(3):
        if url in seen_pages:
            break
        seen_pages.add(url)
        with hf_open(urllib.request.Request(url, headers=hf_headers())) as response:
            data = response.read(MAX_PREFIX + 1)
            links = response.headers.get("Link", "")
        if len(data) > MAX_PREFIX:
            raise ValueError("Hugging Face search exceeds safety limit")
        entries = json.loads(data)
        if not isinstance(entries, list):
            raise ValueError("Invalid Hugging Face search response")
        for entry in entries[:50]:
            repo = entry.get("id") if isinstance(entry, dict) else None
            if not isinstance(repo, str):
                continue
            try:
                if parse_source(repo)["repo"] == repo and repo not in repos:
                    repos.append(repo)
            except ValueError:
                continue
        next_link = re.search(r'<([^>]+)>;\s*rel="next"', links)
        if not next_link:
            return repos
        url = next_link[1]
        parsed = urllib.parse.urlsplit(url)
        if (parsed.scheme != "https" or parsed.netloc != HF_HOST
                or parsed.path != "/api/models" or parsed.fragment):
            raise ValueError("Unsafe Hugging Face search pagination URL")
    return repos


def cache_directory(cache, resolved):
    root = pathlib.Path(cache).expanduser().resolve()
    if resolved["repo"]:
        return root / ("models--" + resolved["repo"].replace("/", "--")) / resolved["revision"]
    return root / "urls" / resolved["revision"]


def resolve_files(text, metadata=None, cache=None):
    source = parse_source(text)
    if source["repo"]:
        # Import lazily: downloader shares this resolver but owns selector validation.
        from pushbutton_download import select_files
        cache = cache or configured_cache()
        cached = find_cached(text, cache) if cache and metadata is None else None
        data = metadata if metadata is not None else (cached[0] if cached else None)
        if data is None and cache:
            data = local_metadata(cache, source["repo"], source["revision"])
            # Reuse the exact inventory from the storage preflight, even for
            # pending shards. Refresh only when the selector is absent.
            if data is not None:
                try:
                    select_files(data, source["selector"])
                    if not isinstance(data.get("sha"), str) or not re.fullmatch(r"[a-fA-F0-9]{40,64}", data["sha"]):
                        data = None
                except ValueError:
                    data = None
        if data is None:
            if offline():
                raise ValueError("Hugging Face offline mode: provide complete metadata.json or cached model")
            data = fetch_metadata(source["repo"], source["revision"])
            if cache:
                store_metadata(cache, source["repo"], data, source["revision"])
        if cached and data.get("local_only"):
            files = cached[1]
            return {**source, "requested_revision": source["revision"], "local_only": True,
                    "files": files, "weight_bytes": sum(f["size"] for f in files),
                    "download_spec": text}
        revision = data.get("sha", "")
        if not isinstance(revision, str) or not re.fullmatch(r"[a-fA-F0-9]{40,64}", revision):
            raise ValueError("Cannot confirm Hugging Face model revision")
        if re.fullmatch(r"[a-fA-F0-9]{40,64}", source["revision"]) and revision != source["revision"]:
            raise ValueError("Hugging Face metadata does not match pinned revision")
        files = cached[1] if cached else select_files(data, source["selector"])
        for item in files:
            item["url"] = (f"https://{HF_HOST}/{source['repo']}/resolve/{revision}/"
                           + urllib.parse.quote(item["name"]))
    else:
        if offline():
            raise ValueError("GGUF URL resolution requires a network connection in offline mode")
        url = source["url"]
        validate_url(url)
        name = _filename(urllib.parse.unquote(urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1]))
        if re.fullmatch(r".*-\d{5}-of-\d{5}\.gguf", name, re.I):
            raise ValueError("Public URL shards require a Hugging Face repository inventory")
        with safe_open(urllib.request.Request(url, headers={"Range": "bytes=0-0"})) as response:
            size = _response_size(response)
            etag = response.headers.get("ETag", "")
            modified = response.headers.get("Last-Modified", "")
        revision = hashlib.sha256(
            (url + "\n" + str(size) + "\n" + etag + "\n" + modified).encode()).hexdigest()
        files = [{"name": name, "size": size, "url": url, "etag": etag}]
    return {**source, "requested_revision": source["revision"], "revision": revision, "files": files,
            "weight_bytes": sum(f["size"] for f in files),
            "download_spec": files[0]["url"]}


def _response_size(response):
    content_range = response.headers.get("Content-Range", "")
    match = re.fullmatch(r"bytes \d+-\d+/(\d+)", content_range)
    size = int(match[1]) if match else int(response.headers.get("Content-Length", "0"))
    if not match and response.status != 200:
        raise ValueError("Cannot confirm remote GGUF size")
    if size <= 0:
        raise ValueError("Cannot confirm remote GGUF size")
    return size


class _NeedMore(ValueError):
    pass


def read_gguf_metadata(data, file_size=None, max_prefix=MAX_PREFIX):
    """Read GGUF v2/v3 metadata only; never parse tensors or execute model code."""
    offset = 0

    def take(size):
        nonlocal offset
        if size > max_prefix or offset + size > max_prefix:
            raise ValueError("GGUF metadata exceeds safety limit")
        if offset + size > len(data):
            raise _NeedMore("Incomplete GGUF metadata prefix")
        result = data[offset:offset + size]
        offset += size
        return result

    def number(fmt):
        return struct.unpack("<" + fmt, take(struct.calcsize("<" + fmt)))[0]

    def string():
        return take(number("Q")).decode("utf-8")

    formats = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
               6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def value(kind, keep=True):
        if kind in formats:
            return number(formats[kind])
        if kind == 8:
            if not keep:
                take(number("Q"))
                return None
            return string()
        if kind == 9:
            element, count = number("I"), number("Q")
            if count > max_prefix or element == 9:
                raise ValueError("Unsupported GGUF metadata array")
            if element in formats and not keep:
                take(count * struct.calcsize("<" + formats[element]))
                return None
            values = [] if keep else None
            for _ in range(count):
                item = value(element, keep)
                if keep:
                    values.append(item)
            return values
        raise ValueError("Unsupported GGUF metadata value type")

    if take(4) != b"GGUF" or number("I") not in (2, 3):
        raise ValueError("Expected GGUF v2/v3 weights")
    tensor_count = number("Q")
    count = number("Q")
    if count > 100000:
        raise ValueError("GGUF metadata count exceeds safety limit")
    result = {}
    for _ in range(count):
        key, kind = string(), number("I")
        keep = not key.startswith("tokenizer.")
        item = value(kind, keep)
        if keep:
            if key in result:
                raise ValueError("Duplicate GGUF metadata key")
            result[key] = item
    if file_size is not None:
        # Recover a legacy final cache file without a saved Hub inventory only
        # when its GGUF tensor directory demonstrably fits the actual file.
        # Unknown tensor formats deliberately require trusted size metadata.
        types = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22),
                 7: (32, 24), 8: (32, 34), 9: (32, 36), 10: (256, 84),
                 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
                 15: (256, 292), 16: (256, 66), 17: (256, 74), 18: (256, 98),
                 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
                 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4),
                 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2)}
        if not 0 < tensor_count <= 1000000:
            raise ValueError("Invalid GGUF tensor count")
        alignment = result.get("general.alignment", 32)
        if type(alignment) is not int or not 0 < alignment <= 4096 or alignment & (alignment - 1):
            raise ValueError("Invalid GGUF alignment")
        spans = []
        for _ in range(tensor_count):
            string()
            ndim = number("I")
            if not 1 <= ndim <= 4:
                raise ValueError("Invalid GGUF tensor dimensions")
            dims = [number("Q") for _ in range(ndim)]
            kind, position = number("I"), number("Q")
            if kind not in types or not all(dims) or position % alignment:
                raise ValueError("Cannot validate local GGUF tensor layout")
            block, size = types[kind]
            if dims[0] % block:
                raise ValueError("Invalid GGUF tensor block size")
            spans.append((position, position + math.prod(dims) // block * size))
        data_start = (offset + alignment - 1) // alignment * alignment
        end = 0
        for start, stop in sorted(spans):
            if start < end:
                raise ValueError("Overlapping GGUF tensors")
            end = stop
        if data_start + end > file_size:
            raise ValueError("Truncated GGUF tensor data")
    return result


def architecture(metadata):
    arch = metadata.get("general.architecture")
    dense = {"llama", "qwen2", "qwen2moe", "qwen3", "qwen3moe", "gemma", "gemma2",
             "gemma3", "phi2", "phi3", "falcon", "stablelm", "starcoder2", "internlm2",
             "olmo", "olmo2", "mistral", "granite", "granitemoe", "mellum"}
    hybrid = {"qwen3next", "qwen35", "qwen35moe"}
    recurrent = {"mamba", "mamba2", "rwkv6", "rwkv6qwen2", "rwkv7"}
    if arch not in dense | hybrid | recurrent | {"granitehybrid"}:
        raise ValueError(f"Cannot conservatively derive KV/context for GGUF architecture {arch!r}")

    def integer(key, default=None):
        value = metadata.get(arch + "." + key, default)
        if type(value) is not int or value <= 0:
            raise ValueError("Cannot derive GGUF KV/context: missing or invalid " + key)
        return value

    context = integer("context_length")
    layers = integer("block_count")
    if arch in recurrent:
        return {"context": context, "attn_layers": 0, "kv_dim": 0,
                "kv_key_dim": 0, "kv_value_dim": 0,
                "architecture_source": "gguf:" + arch,
                "architecture_notes": [
                    "Pure recurrent architecture: no attention KV; retain per-slot runtime/state allowance"]}
    heads = integer("attention.head_count")
    per_layer_kv = metadata.get(arch + ".attention.head_count_kv")
    if isinstance(per_layer_kv, list):
        if arch == "mellum":
            raise ValueError("Cannot derive Mellum per-layer KV heads")
        if (len(per_layer_kv) != layers or any(type(v) is not int or v < 0 for v in per_layer_kv)
                or not any(per_layer_kv)):
            raise ValueError("Cannot derive per-layer GGUF KV heads")
        kv_heads = max(per_layer_kv)
        layers = sum(v > 0 for v in per_layer_kv)
    else:
        kv_heads = integer("attention.head_count_kv")
    embedding = integer("embedding_length")
    if embedding % heads:
        raise ValueError("Cannot derive GGUF attention head dimensions")
    explicit_dimensions = arch in hybrid or arch == "granitehybrid" or arch.startswith("gemma")
    key_dim = integer("attention.key_length", None if explicit_dimensions else embedding // heads)
    value_dim = integer("attention.value_length", None if explicit_dimensions else key_dim)
    if arch == "granitehybrid" and not isinstance(per_layer_kv, list):
        raise ValueError("Cannot derive Granite hybrid attention layout from GGUF metadata")
    if arch in hybrid and not isinstance(per_layer_kv, list):
        interval = integer("full_attention_interval", metadata.get(
            arch + ".attention.full_attention_interval"))
        layers = (layers + interval - 1) // interval
        if not layers:
            raise ValueError("Cannot derive hybrid full-attention layers")
    # kv_dim includes KV heads and averages K/V, matching planners' 2 * kv_dim.
    notes = []
    if arch in hybrid or arch == "granitehybrid" or isinstance(per_layer_kv, list):
        notes.append("Only explicit full-attention layers contribute KV; retain recurrent/runtime allowance")
    if isinstance(per_layer_kv, list) and len(set(v for v in per_layer_kv if v)) > 1:
        notes.append("Unequal per-layer KV heads conservatively budgeted at maximum width")
    if arch == "mellum" or arch.startswith("gemma") or any("sliding_window" in key for key in metadata):
        notes.append("Sliding/local attention conservatively budgeted as full-context attention")
    return {"context": context, "attn_layers": layers,
            "kv_dim": kv_heads * (key_dim + value_dim) / 2,
            "kv_key_dim": kv_heads * key_dim,
            "kv_value_dim": kv_heads * value_dim,
            "architecture_source": "gguf:" + arch,
            "architecture_notes": notes}


def resolve_source(text):
    parsed = parse_source(text)
    if parsed["selector"] and "," in parsed["selector"]:
        raise ValueError("Architecture planning requires a single GGUF model variant")
    resolved = resolve_files(text)
    item = resolved["files"][0]
    cache = configured_cache()
    local = pathlib.Path(item["local_path"]) if item.get("local_path") else (cache_directory(cache, resolved) / item["name"] if cache else None)
    limit = min(128 * 1024, item["size"])
    max_prefix = MAX_LOCAL_GGUF_PREFIX if local and local.is_file() else MAX_PREFIX
    while True:
        if local and local.is_file() and local.stat().st_size == item["size"] and not pathlib.Path(
                str(local) + ".aria2").exists():
            with local.open("rb") as stream:
                prefix = stream.read(limit)
        else:
            headers = hf_headers() if resolved["repo"] else {}
            headers["Range"] = f"bytes=0-{limit - 1}"
            if item.get("etag"):
                headers["If-Match"] = item["etag"]
            with (hf_open if resolved["repo"] else safe_open)(urllib.request.Request(item["url"], headers=headers)) as response:
                if _response_size(response) != item["size"]:
                    raise ValueError("GGUF size changed during metadata resolution")
                if response.status == 206 and not response.headers.get("Content-Range", "").startswith("bytes 0-"):
                    raise ValueError("Invalid GGUF prefix range")
                prefix = response.read(limit)
        try:
            info = architecture(read_gguf_metadata(prefix, max_prefix=max_prefix))
            break
        except _NeedMore:
            if limit >= min(max_prefix, item["size"]):
                raise ValueError("Cannot derive KV/context within bounded GGUF metadata prefix")
            limit = min(limit * 4, max_prefix, item["size"])
    selector = resolved["selector"] or item["name"]
    quant = re.search(r"(?:^|[-._/])((?:UD-)?(?:(?:IQ|Q|BF|F)\d[A-Za-z0-9_]*|(?:MX|NV)FP\d))",
                      selector, re.I)
    return {**resolved, **info, "quant": quant[1].upper() if quant else "custom"}


def download(text, cache_dir):
    """Download an exact source safely and return its first GGUF shard path."""
    from pushbutton_download import download_safe, reuse_blobs, validate_space
    resolved = resolve_files(text, cache=cache_dir)
    if resolved.get("local_only"):
        return pathlib.Path(resolved["files"][0]["local_path"])
    directory = cache_directory(cache_dir, resolved)
    directory.mkdir(parents=True, exist_ok=True)
    reuse_blobs(directory, resolved["files"], cache_dir, resolved["repo"], resolved["revision"],
                include_flat=resolved.get("requested_revision", "main") == "main")
    manifest = {**resolved, "directory": str(directory), "cache": str(cache_dir)}
    validate_space(manifest)
    download_safe(manifest)
    return directory / resolved["files"][0]["name"]
