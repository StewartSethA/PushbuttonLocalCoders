#!/usr/bin/env python3
"""Prove two real streams overlap before relying on a shared classifier slot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
from urllib.request import Request, urlopen


def stream(endpoint, model, label, barrier, anthropic=False, timeout=300):
    prompt = ("Write a long numbered list of distinct simple English sentences. "
              f"Begin with the word {label}. Continue until the token limit; do not summarize.")
    headers = {"Content-Type": "application/json"}
    if anthropic:
        path = "/v1/messages"
        headers.update({"Authorization": "Bearer ollama", "anthropic-version": "2023-06-01"})
        payload = {"model": model, "max_tokens": 192, "stream": True,
                   "messages": [{"role": "user", "content": prompt}]}
    else:
        path = "/api/generate"
        payload = {"model": model, "prompt": prompt, "stream": True,
                   "keep_alive": -1, "options": {"num_predict": 192, "temperature": 0}}
    req = Request(endpoint.rstrip("/") + path, data=json.dumps(payload).encode(), headers=headers)
    barrier.wait(timeout=10)
    first = last = None
    done = False
    count = 0
    with urlopen(req, timeout=timeout) as response:
        for raw in response:
            line = raw.decode().strip()
            if anthropic:
                if not line.startswith("data:"):
                    continue
                line = line[5:].strip()
                if not line or line == "[DONE]":
                    continue
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("error") or obj.get("type") == "error":
                raise RuntimeError(str(obj.get("error", obj)))
            if anthropic:
                delta = obj.get("delta", {})
                content = obj.get("type") == "content_block_delta" and (
                    delta.get("text") or delta.get("thinking"))
                done = done or obj.get("type") == "message_stop"
            else:
                content = obj.get("response") or obj.get("thinking")
                done = done or obj.get("done", False)
            if content:
                now = time.monotonic()
                first = now if first is None else first
                last = now
                count += 1
    if not done or first is None or count < 2:
        raise RuntimeError(f"Stream {label} did not produce a complete multi-token response.")
    return first, last


def overlap_seconds(a, b):
    return min(a[1], b[1]) - max(a[0], b[0])


def verify_context(endpoint, model, context, timeout=10):
    with urlopen(endpoint.rstrip("/") + "/api/ps", timeout=timeout) as response:
        loaded = json.load(response).get("models", [])
    row = next((m for m in loaded if m.get("name") in (model, model + ":latest")), {})
    actual = row.get("context_length")
    if not isinstance(actual, int) or actual < context:
        raise RuntimeError(f"Loaded model {model} reports context_length={actual}; requested {context}.")
    print(f"Context verified: {actual} tokens per request reported by Ollama.", flush=True)


def verify_overlap(endpoint, model, anthropic=False, timeout=300, context=None):
    barrier = threading.Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = [executor.submit(stream, endpoint, model, label, barrier, anthropic, timeout)
                for label in ("ALPHA", "BRAVO")]
        a, b = [job.result() for job in jobs]
    overlap = overlap_seconds(a, b)
    if overlap <= 0:
        raise RuntimeError("Two requests completed but their generated token streams did not overlap. "
                           "The runtime may be serializing them; reduce context or use a backend supporting parallel slots.")
    if context is not None:
        verify_context(endpoint, model, context)
    print(f"Parallel inference verified: two token streams overlapped by {overlap:.2f}s.", flush=True)
    return overlap


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("endpoint")
    p.add_argument("model")
    p.add_argument("--anthropic", action="store_true")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--context", type=int, help="minimum per-request context reported after streaming")
    a = p.parse_args()
    try:
        verify_overlap(a.endpoint, a.model, a.anthropic, a.timeout, a.context)
    except (OSError, ValueError, RuntimeError) as exc:
        p.exit(1, f"Parallel inference probe failed: {exc}\n")


if __name__ == "__main__":
    main()
