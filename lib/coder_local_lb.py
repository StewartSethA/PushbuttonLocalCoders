#!/usr/bin/env python3
"""Tiny round-robin OpenAI-compatible router for replica-aware local coders."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import signal
import select
import socket
import sys
import threading
import time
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
    def __init__(self, backends: list[dict], least_busy=False, prefix_affinity=False, max_inflight=None,
                 max_per_backend=None, reserve_director=False, wait_timeout=None):
        if not backends:
            raise ValueError("at least one backend is required")
        self.backends = backends
        self._active = {id(b): 0 for b in backends} if least_busy else None
        self._i = 0
        self._lock = threading.Lock()
        self._changed = threading.Condition(self._lock)
        if max_per_backend is not None and (not least_busy or type(max_per_backend) is not int or max_per_backend < 1):
            raise ValueError("per-replica capacity requires least-busy accounting and a positive integer")
        if reserve_director and (not least_busy or len(backends) < 2):
            raise ValueError("a reserved director requires at least two counted coding replicas")
        self._max_per_backend = max_per_backend
        self.reserve_director = reserve_director
        self.wait_timeout = wait_timeout
        self._prefix = {} if least_busy and prefix_affinity else None
        self._hits = 0
        self._requests = 0
        self._client_cancellations = 0
        self._unavailable = set()
        self._admission = threading.BoundedSemaphore(max_inflight) if max_inflight else None

    def _indices(self, lane):
        if not self.reserve_director:
            return range(len(self.backends))
        if lane == "director":
            return (0,)
        if lane == "worker":
            return range(1, len(self.backends))
        raise ValueError("reserved pools require an explicit director or worker lane")

    def next(self, fingerprint=(), *, lane="director", cancelled=None) -> dict:
        """Claim a real inference slot; never send a second request to a full replica."""
        deadline = None if self.wait_timeout is None else time.monotonic() + self.wait_timeout

        def check_wait():
            if cancelled is not None and cancelled():
                raise NoAvailableReplica("Client disconnected before admission.")
            if deadline is not None and time.monotonic() >= deadline:
                raise NoAvailableReplica("Local inference capacity wait expired.")

        acquired = False
        try:
            if self._admission is not None:
                while not self._admission.acquire(timeout=0.2):
                    check_wait()
                acquired = True
            with self._changed:
                eligible = set(self._indices(lane))
                while True:
                    check_wait()
                    order = [(self._i + j) % len(self.backends) for j in range(len(self.backends))]
                    order = [i for i in order if i in eligible and id(self.backends[i]) not in self._unavailable]
                    if not order:
                        raise NoAvailableReplica("No healthy local replica is available for this lane.")
                    if self._max_per_backend is not None:
                        order = [i for i in order if self._active[id(self.backends[i])] < self._max_per_backend]
                    if order:
                        break
                    self._changed.wait(timeout=0.2)
                minimum = 0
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
        except BaseException:
            if acquired:
                self._admission.release()
            raise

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
                self._changed.notify_all()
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
            self._changed.notify_all()

    def inflight(self, url):
        """Count requests admitted before a replica was removed from routing."""
        with self._lock:
            if self._active is None:
                raise RuntimeError("Draining requires least-busy request accounting.")
            return sum(self._active[id(b)] for b in self.backends if b["url"] == url)

    def available_count(self, lane=None):
        with self._lock:
            indices = range(len(self.backends)) if lane is None else self._indices(lane)
            return sum(id(self.backends[i]) not in self._unavailable for i in indices)

    def note_client_cancel(self):
        with self._lock:
            self._client_cancellations += 1

    def stats(self):
        with self._lock:
            return {"requests": self._requests, "prefix_affinity_hits": self._hits,
                    "max_per_backend": self._max_per_backend,
                    "client_cancellations": self._client_cancellations,
                    "director_reserved": self.reserve_director}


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
        lane = "worker" if path.startswith("/worker/") else "director"
        if lane == "worker":
            path = path[len("/worker"):]
        if path in ("/", "/health", "/health/liveliness"):
            available = self.pool.available_count(lane if lane == "worker" else None)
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
        lane = "worker" if path.startswith("/worker/") else "director"
        if lane == "worker":
            path = path[len("/worker"):]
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
        # A disconnected downstream must not leave a GPU slot occupied while we
        # wait for upstream headers or another token. Peek only; never consume
        # a subsequent pipelined request. Keep the accepted upstream socket
        # separately since http.client may transfer ownership to the response.
        done = threading.Event()
        disconnected = threading.Event()
        upstream = []
        socket_lock = threading.Lock()

        def watch_client():
            while not done.wait(0.1):
                try:
                    if not select.select([self.connection], [], [], 0)[0]:
                        continue
                    if self.connection.recv(1, socket.MSG_PEEK):
                        continue
                except (ConnectionResetError, BrokenPipeError, OSError):
                    pass
                disconnected.set()
                self.pool.note_client_cancel()
                with socket_lock:
                    for sock in upstream:
                        try:
                            sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                return

        watcher = threading.Thread(target=watch_client, daemon=True)
        watcher.start()
        try:
            backend = self.pool.next(fingerprint, lane=lane, cancelled=disconnected.is_set)
        except NoAvailableReplica as exc:
            done.set()
            watcher.join(timeout=0.5)
            if disconnected.is_set():
                self.close_connection = True
                return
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
            conn.connect()
            with socket_lock:
                upstream.append(conn.sock)
                if disconnected.is_set():
                    raise ConnectionAbortedError("downstream disconnected")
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
            success = 200 <= resp.status < 300 and not disconnected.is_set()
        except BrokenPipeError:
            self.close_connection = True
        except Exception as exc:
            self.close_connection = True
            if not committed and not self.wfile.closed and not disconnected.is_set():
                try:
                    self._json(502, {"error": {"message": f"local replica failure: {exc}"}})
                except Exception:
                    pass
        finally:
            done.set()
            watcher.join(timeout=0.5)
            conn.close()
            # HTTPResponse can own a socket independently of HTTPConnection.
            for sock in upstream:
                try:
                    sock.close()
                except OSError:
                    pass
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
