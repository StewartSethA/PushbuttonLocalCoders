#!/usr/bin/env python3
"""Opt-in real vision, tool round-trip and near-capacity prompt checks on local Ollama."""
import argparse
import base64
import json
import re
import secrets
import struct
import time
import zlib
from urllib.request import Request, urlopen


def call(port, path, payload=None, timeout=600):
    req = Request(f"http://127.0.0.1:{port}{path}",
                  data=json.dumps(payload).encode() if payload is not None else None,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        result = json.load(response)
    if result.get("error"):
        raise RuntimeError(str(result["error"]))
    return result


def png(rgb, width=128, height=128):
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data) & 0xffffffff)
    rows = (b"\x00" + bytes(rgb) * width) * height
    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def chat(port, model, messages, **extra):
    result = call(port, "/v1/chat/completions", {"model": model, "messages": messages,
                 "temperature": 0, "max_tokens": 1024, "stream": False, **extra})
    return result["choices"][0]["message"]


def test_vision(port, model):
    cases = [("red", (255, 0, 0)), ("blue", (0, 0, 255))]
    for expected, rgb in cases:
        uri = "data:image/png;base64," + base64.b64encode(png(rgb)).decode()
        msg = chat(port, model, [{"role": "user", "content": [
            {"type": "text", "text": "What is the dominant color of this image? Answer with one English color word."},
            {"type": "image_url", "image_url": {"url": uri}}]}])
        actual = (msg.get("content") or "").strip().lower().strip(" .!*")
        if actual != expected:
            raise RuntimeError(f"Vision probe expected {expected!r}, got {actual!r}")
    print("VISION PASS: two distinct in-memory PNGs identified correctly through the OpenAI API.")


def test_tools(port, model):
    nonce = secrets.token_hex(5)
    messages = [{"role": "user", "content": "Call lookup_test_value with key 'probe'. "
                "After receiving the result, reply with its value exactly and nothing else."}]
    tools = [{"type": "function", "function": {"name": "lookup_test_value",
              "description": "Return the current test value for a key.",
              "parameters": {"type": "object", "properties": {"key": {"type": "string"}},
                             "required": ["key"], "additionalProperties": False}}}]
    answer = chat(port, model, messages, tools=tools)
    calls = answer.get("tool_calls") or []
    if len(calls) != 1:
        raise RuntimeError(f"Expected exactly one structured call, got {len(calls)}")
    tc = calls[0]
    fn = tc.get("function", {})
    if not tc.get("id") or fn.get("name") != "lookup_test_value" or json.loads(fn.get("arguments", "{}")) != {"key": "probe"}:
        raise RuntimeError(f"Incorrect structured tool call: {tc}")
    # Return an independently chosen value; no real shell command is executed.
    messages += [answer, {"role": "tool", "tool_call_id": tc["id"],
                          "content": nonce}]
    final = chat(port, model, messages, tools=tools)
    if (final.get("content") or "").strip() != nonce:
        raise RuntimeError(f"Tool result was not returned verbatim: {final.get('content')!r}")
    print("TOOLS PASS: structured function name/arguments, call ID and tool-result continuation.")


def records(n):
    return "".join(f"Record {i:08d}: oak river stone lantern meadow; test data only.\n" for i in range(n))


def long_context(port, model, requested, timeout):
    if requested < 8192:
        raise RuntimeError("Choose a context of at least 8192 tokens.")
    loaded = call(port, "/api/ps").get("models", [])
    row = next((m for m in loaded if m.get("name") in (model, model + ":latest")), {})
    capacity = row.get("context_length", 0)
    if not isinstance(capacity, int) or capacity < requested:
        raise RuntimeError(f"Worker reports {capacity} context, requested {requested}. Start a suitable fleet first.")
    def generate(prompt, tokens):
        return call(port, "/api/generate", {"model": model, "prompt": prompt, "think": False,
             "stream": False, "keep_alive": -1, "truncate": False, "shift": False,
             "options": {"num_ctx": capacity, "temperature": 0, "num_predict": tokens}}, timeout)
    count = 512
    sample = generate("Calibration " + secrets.token_hex(8) + "\n" + records(count), 1)
    observed = sample.get("prompt_eval_count", 0)
    if observed < count:
        raise RuntimeError("Calibration did not return usable token metrics.")
    # Target 95% of the requested window, leave space for overhead/response,
    # and report the actual count rather than claiming an exact 1M prompt.
    n = int((requested * .95 - 512) * count / observed)
    front, back = secrets.token_hex(5), secrets.token_hex(5)
    prompt = f"BEGIN key: {front}\nRemember both keys.\n" + records(n) + (
        f"END key: {back}\nReturn the BEGIN key and END key separated by a space, no other text.")
    print(f"Long-context probe: {n:,} synthetic records, requested allocation {requested:,} tokens.", flush=True)
    start = time.monotonic()
    result = generate(prompt, 64)
    elapsed = time.monotonic() - start
    tokens = result.get("prompt_eval_count", 0)
    answer = result.get("response", "")
    print(f"Actual prompt tokens={tokens:,}; wall={elapsed:.2f}s; "
          f"both keys found={front in answer and back in answer}", flush=True)
    if tokens < requested * .90:
        raise RuntimeError("Actual token count was below 90% of requested capacity; not a near-capacity result.")
    if not (front in answer and back in answer):
        raise RuntimeError("Long-context retrieval failed even though inference completed.")
    print("LONG CONTEXT PASS: near-capacity prompt processed and both boundary keys recovered.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--router-port", type=int, default=19296)
    p.add_argument("--worker-port", type=int, default=19280)
    p.add_argument("--vision", action="store_true")
    p.add_argument("--tools", action="store_true")
    p.add_argument("--long-context", type=int, metavar="TOKENS")
    p.add_argument("--timeout", type=int, default=7200)
    a = p.parse_args()
    if not (a.vision or a.tools or a.long_context):
        p.error("choose --vision, --tools or --long-context")
    try:
        if a.vision or a.tools:
            model = call(a.router_port, "/v1/models")["data"][0]["id"]
            if a.vision:
                test_vision(a.router_port, model)
            if a.tools:
                test_tools(a.router_port, model)
        if a.long_context:
            rows = call(a.worker_port, "/api/ps").get("models", [])
            if len(rows) != 1:
                raise RuntimeError("Expected one loaded model on the direct worker.")
            long_context(a.worker_port, rows[0]["name"], a.long_context, a.timeout)
    except (OSError, ValueError, RuntimeError, KeyError, IndexError) as exc:
        p.exit(1, f"Capability probe failed: {exc}\n")


if __name__ == "__main__":
    main()
