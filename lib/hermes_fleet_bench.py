#!/usr/bin/env python3
"""Read-only memory inspection and optional direct-worker inference benchmarks."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.request import Request, urlopen


def api(port, path, payload=None):
    request = Request(f"http://127.0.0.1:{port}{path}",
                      data=json.dumps(payload).encode() if payload is not None else None,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=600) as response:
        return json.load(response)


def parse_smaps(text):
    result = defaultdict(Counter)
    key = None
    for line in text.splitlines():
        if re.match(r"^[0-9a-f]+-[0-9a-f]+ ", line):
            fields = line.split(maxsplit=5)
            key = None
            if len(fields) == 6 and ("/blobs/" in fields[5] or ".gguf" in fields[5]):
                key = (fields[3], fields[4], fields[5])
                result[key]["mappings"] += 1
        elif key:
            match = re.match(r"^(Rss|Pss|Shared_Clean|Anonymous):\s+(\d+)\s+kB", line)
            if match:
                result[key][match[1]] += int(match[2])
    return result


def memory_report(ports):
    pids = set(subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                        "--format=csv,noheader,nounits"], text=True).split())
    totals = defaultdict(Counter)
    owners = defaultdict(set)
    inspected = 0
    for pid in pids:
        proc = Path("/proc") / pid
        try:
            env = (proc / "environ").read_bytes()
            host = re.search(rb"(?:^|\x00)OLLAMA_HOST=(?:http://)?127\.0\.0\.1:(\d+)(?:\x00|$)", env)
            if not host or int(host[1]) not in ports:
                continue
            maps = parse_smaps((proc / "smaps").read_text())
        except OSError:
            continue
        inspected += 1
        for key, values in maps.items():
            totals[key].update(values)
            owners[key].add(pid)
    print(f"Runner memory inspected: {inspected}/{len(ports)} (whole model blobs, not isolated Engram)")
    for key, values in sorted(totals.items(), key=lambda item: -item[1]["Pss"])[:4]:
        ratio = values["Rss"] / values["Pss"] if values["Pss"] else 0
        print(f"Inode {key[1]} | workers={len(owners[key])} maps={values['mappings']} "
              f"RSS={values['Rss']/1048576:.2f} GiB PSS={values['Pss']/1048576:.2f} GiB "
              f"shared={values['Shared_Clean']/1048576:.2f} GiB "
              f"anon={values['Anonymous']/1048576:.2f} GiB ratio={ratio:.2f}x")


def generate(port, model, tokens, unique, prompt_words=0):
    filler = " ".join(f"record-{unique}-{i}: neutral test data" for i in range(prompt_words))
    result = api(port, "/api/generate", {"model": model,
        "prompt": f"Benchmark {unique}. {filler}\nWrite a complete Python implementation of an LRU cache, "
                  "including a detailed test suite and discussion of time complexity.",
        "stream": False, "keep_alive": -1, "options": {"num_predict": tokens, "temperature": 0}})
    count, duration = result.get("eval_count", 0), result.get("eval_duration", 0)
    if not count or not duration:
        raise RuntimeError(f"Port {port}: missing valid generation metrics")
    prompt_count = result.get("prompt_eval_count", 0)
    cached = result.get("prompt_eval_cached_count")
    uncached = prompt_count - cached if isinstance(cached, int) else prompt_count
    prefill_duration = result.get("prompt_eval_duration", 0)
    return count, count / (duration / 1e9), uncached / (prefill_duration / 1e9) if prefill_duration else 0, prompt_count, cached


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", type=int, required=True, help="total fleet GPUs including classifier")
    p.add_argument("--port-base", type=int, default=19280)
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--prefill-records", type=int, default=0, help="unique synthetic records per prompt; compare batches with the same count")
    p.add_argument("--memory-only", action="store_true")
    args = p.parse_args()
    if not 1 <= args.gpus <= 16 or args.tokens < 1 or args.prefill_records < 0:
        p.error("choose 1–16 GPUs, positive token count and nonnegative record count")
    ports = list(range(args.port_base, args.port_base + args.gpus))
    memory_report(ports)
    if args.memory_only:
        return
    print("Run only while Hermes is idle: benchmark replaces worker prompt caches.")
    coders = ports if args.gpus == 1 else ports[:-1]
    models = {}
    for port in coders:
        loaded = api(port, "/api/ps").get("models", [])
        if len(loaded) != 1:
            raise RuntimeError(f"Port {port}: expected exactly one loaded model.")
        models[port] = loaded[0]["name"]
    print("Workers | mean PP tok/s* | mean TG tok/s | aggregate wall TG | prompt tokens | elapsed")
    for n in sorted({k for k in (1, 2, 4, 8, len(coders)) if k <= len(coders)}):
        start = time.monotonic()
        stamp = time.time_ns()
        with ThreadPoolExecutor(max_workers=n) as pool:
            results = list(pool.map(lambda port: generate(port, models[port], args.tokens,
                                                          f"{stamp}-{port}", args.prefill_records), coders[:n]))
        elapsed = time.monotonic() - start
        print(f"{n:7d} | {sum(r[2] for r in results)/n:14.1f} | {sum(r[1] for r in results)/n:13.1f} | "
              f"{sum(r[0] for r in results)/elapsed:17.1f} | {sum(r[3] for r in results)//n:13d} | {elapsed:.2f}s", flush=True)
        if any(r[4] is None for r in results):
            print("* Cached-token metric missing on some responses; PP may include cache hits.", flush=True)
    memory_report(ports)


if __name__ == "__main__":
    main()
