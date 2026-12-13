#!/usr/bin/env python3
"""Tiny round-robin OpenAI-compatible router for replica-aware local coders."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

HOP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
}


def prompt_fingerprint(body):
    """Bounded, content-free fingerprints of exact message prefixes."""
    if not isinstance(body, dict):
        return ()
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return ()
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                         ensure_ascii=False).encode()).digest()
    preamble = {k: body.get(k) for k in ("model", "tools", "tool_choice",
                                         "response_format", "reasoning_effort", "reasoning")}
    # Include the first user message before considering this a conversation hit.
    # Common system instructions alone should not pin unrelated conversations.
    return (digest(preamble),) + tuple(digest(message) for message in messages[:2048])


def prefix_score(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n if n >= 3 else 0


class NoAvailableReplica(RuntimeError):
    pass


class Pool:
    def __init__(self, backends: list[dict], least_busy=False, prefix_affinity=False, max_inflight=None):
        if not backends:
            raise ValueError("at least one backend is required")
        self.backends = backends
        self._active = {id(b): 0 for b in backends} if least_busy else None
        self._i = 0
        self._lock = threading.Lock()
        self._prefix = {} if least_busy and prefix_affinity else None
        self._hits = 0
        self._requests = 0
        self._unavailable = set()
        self._admission = threading.BoundedSemaphore(max_inflight) if max_inflight else None

    def next(self, fingerprint=()) -> dict:
        if self._admission is not None:
            self._admission.acquire()
        with self._lock:
            order = [(self._i + j) % len(self.backends) for j in range(len(self.backends))]
            order = [i for i in order if id(self.backends[i]) not in self._unavailable]
            if not order:
                if self._admission is not None:
                    self._admission.release()
                raise NoAvailableReplica("No healthy local replica is available.")
            if self._active is not None:
                minimum = min(self._active[id(self.backends[i])] for i in order)
                order = [i for i in order if self._active[id(self.backends[i])] == minimum]
            if self._prefix is not None and fingerprint and minimum == 0:
                def score(i):
                    return prefix_score(fingerprint, self._prefix.get(id(self.backends[i]), ()))
                best = max(order, key=score)
                if score(best):
                    self._hits += 1
                    order = [best]
            i = order[0]
            b = self.backends[i]
            self._i = (i + 1) % len(self.backends)
            self._requests += 1
            if self._active is not None:
                self._active[id(b)] += 1
                if self._active[id(b)] > 1 and self._prefix is not None:
                    self._prefix.pop(id(b), None)
            return b

    def release(self, backend, fingerprint=(), success=False):
        if self._active is not None:
            with self._lock:
                key = id(backend)
                if self._prefix is not None:
                    if success and fingerprint and self._active[key] == 1 and key not in self._unavailable:
                        self._prefix[key] = fingerprint
                    else:
                        self._prefix.pop(key, None)
                self._active[key] -= 1
        if self._admission is not None:
            self._admission.release()

    def set_available(self, url, available):
        """Stop routing to a recovering replica without disturbing active peers."""
        with self._lock:
            for backend in self.backends:
                if backend["url"] != url:
                    continue
                key = id(backend)
                was_available = key not in self._unavailable
                if available:
                    self._unavailable.discard(key)
                else:
                    self._unavailable.add(key)
                if self._prefix is not None and was_available != available:
                    self._prefix.pop(key, None)

    def inflight(self, url):
        """Count requests admitted before a replica was removed from routing."""
        with self._lock:
            if self._active is None:
                raise RuntimeError("Draining requires least-busy request accounting.")
            return sum(self._active[id(b)] for b in self.backends if b["url"] == url)

    def available_count(self):
        with self._lock:
            return len(self.backends) - len(self._unavailable)

    def stats(self):
        with self._lock:
            return {"requests": self._requests, "prefix_affinity_hits": self._hits}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "coder-local-lb/0.1"

    @property
    def pool(self) -> Pool:
        return self.server.pool  # type: ignore[attr-defined]

    def log_message(self, fmt, *args):
        if self.server.verbose:  # type: ignore[attr-defined]
            sys.stderr.write("coder-local-lb: " + (fmt % args) + "\n")

    def _json(self, status: int, obj: dict):
        raw = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/", "/health", "/health/liveliness"):
            available = self.pool.available_count()
            return self._json(200 if available else 503,
                              {"status": "ok" if available else "unavailable",
                               "replicas": len(self.pool.backends), "available_replicas": available,
                               **self.pool.stats()})
        if path in ("/v1/models", "/models"):
            models = []
            seen = set()
            for b in self.pool.backends:
                mid = b.get("model", "local-coder")
                if mid not in seen:
                    entry = {"id": mid, "object": "model", "owned_by": "coder-local"}
                    if "context_length" in b:
                        entry["context_length"] = b["context_length"]
                    models.append(entry)
                    seen.add(mid)
            return self._json(200, {"object": "list", "data": models})
        return self._json(404, {"error": {"message": "route not found"}})

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ("/v1/chat/completions", "/v1/responses", "/v1/embeddings"):
            return self._json(404, {"error": {"message": "route not found"}})
        try:
            n = int(self.headers.get("content-length", "0"))
            raw = self.rfile.read(n)
            body = json.loads(raw or b"{}")
            if not isinstance(body, dict):
                raise ValueError("request must be a JSON object")
        except Exception as exc:
            return self._json(400, {"error": {"message": f"bad JSON: {exc}"}})

        fingerprint = prompt_fingerprint(body) if self.pool._prefix is not None else ()
        try:
            backend = self.pool.next(fingerprint)
        except NoAvailableReplica as exc:
            return self._json(503, {"error": {"message": str(exc), "type": "server_error"}})
        success = False
        if backend.get("alias"):
            body["model"] = backend["alias"]
        raw = json.dumps(body, separators=(",", ":")).encode()
        parsed = urlsplit(backend["url"])
        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(parsed.hostname, parsed.port, timeout=backend.get("timeout", 3600))
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_HEADERS}
        headers["content-type"] = "application/json"
        headers["content-length"] = str(len(raw))
        committed = False
        try:
            conn.request("POST", path, body=raw, headers=headers)
            resp = conn.getresponse()
            self.send_response(resp.status, resp.reason)
            content_length = resp.getheader("content-length")
            for k, v in resp.getheaders():
                if k.lower() in HOP_HEADERS or k.lower() == "content-length":
                    continue
                self.send_header(k, v)
            if content_length:
                self.send_header("content-length", content_length)
            else:
                self.send_header("connection", "close")
                self.close_connection = True
            self.send_header("x-coder-local-backend", str(backend.get("name", backend["url"])))
            self.end_headers()
            committed = True
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
            success = 200 <= resp.status < 300
        except BrokenPipeError:
            self.close_connection = True
        except Exception as exc:
            self.close_connection = True
            if not committed and not self.wfile.closed:
                try:
                    self._json(502, {"error": {"message": f"local replica failure: {exc}"}})
                except Exception:
                    pass
        finally:
            conn.close()
            self.pool.release(backend, fingerprint, success)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.pool = Pool(config["backends"])  # type: ignore[attr-defined]
    server.verbose = args.verbose  # type: ignore[attr-defined]
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"coder-local replica router listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
