"""Headless fleet acceptance suite. Synthetic data only; no unsafe commands."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
import json
import os
from pathlib import Path
import secrets
import statistics
import subprocess
import tempfile
import threading
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import hermes_fleet_bench as bench
import ollama_capability_probe as cap
from ollama_parallel_probe import verify_overlap


def port(url):
    return urlsplit(url).port


def request(portnum, path, payload):
    req = Request(f"http://127.0.0.1:{portnum}{path}", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=600) as res:
        return json.load(res), dict(res.headers.items())


def affinity(router, model):
    nonce = secrets.token_hex(6)
    messages = [{"role":"system", "content":"Answer briefly."},
                {"role":"user", "content":f"Say hello. Test {nonce}."}]
    before = cap.call(router, "/health")["prefix_affinity_hits"]
    payload = {"model":model, "messages":messages, "max_tokens":32, "temperature":0, "stream":False}
    first, h1 = request(router, "/v1/chat/completions", payload)
    payload["messages"] = messages + [first["choices"][0]["message"], {"role":"user","content":"Say goodbye."}]
    _, h2 = request(router, "/v1/chat/completions", payload)
    after = cap.call(router, "/health")["prefix_affinity_hits"]
    a = {k.lower():v for k,v in h1.items()}.get("x-coder-local-backend")
    b = {k.lower():v for k,v in h2.items()}.get("x-coder-local-backend")
    if not a or a != b or after <= before:
        raise RuntimeError("Did not observe the same backend and increased affinity counter.")
    return f"same backend; affinity hits +{after-before}"


def throughput(urls, models, records=1000):
    def trial(n):
        barrier = threading.Barrier(n)
        stamp = secrets.token_hex(6)
        def work(i):
            barrier.wait(timeout=15)
            return bench.generate(port(urls[i]), models[i], 256, f"{stamp}-{i}", records)
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=n) as pool:
            values = list(pool.map(work, range(n)))
        wall = time.monotonic()-start
        return statistics.mean(r[1] for r in values), statistics.mean(r[2] for r in values), sum(r[0] for r in values)/wall, all(r[4] is not None for r in values)
    solo = trial(1)
    full = trial(len(urls))
    return (f"solo TG {solo[0]:.1f}, {len(urls)} concurrent TG {full[0]:.1f}/GPU, "
            f"PP {full[1]:.1f}/GPU, wall {full[2]:.1f} tok/s"
            + ("" if full[3] else " (PP cache count unavailable)"))


def memory(urls):
    from collections import Counter, defaultdict
    import re
    ports = {port(u) for u in urls}
    pids = set(subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True).split())
    totals = defaultdict(Counter)
    owners = defaultdict(set)
    for pid in pids:
        if not pid.isdecimal():
            continue
        proc = Path("/proc") / pid
        try:
            env = (proc/"environ").read_bytes()
            host = re.search(rb"(?:^|\x00)OLLAMA_HOST=(?:http://)?127\.0\.0\.1:(\d+)(?:\x00|$)",env)
            if not host or int(host[1]) not in ports:
                continue
            for key, values in bench.parse_smaps((proc/"smaps").read_text()).items():
                totals[key].update(values)
                owners[key].add(pid)
        except OSError:
            continue
    if not totals:
        raise RuntimeError("No readable model mappings.")
    key = max(totals,key=lambda k:len(owners[k]))
    v = totals[key]
    if len(owners[key]) < len(ports) or not v["Pss"] or v["Shared_Clean"] <= 0 or v["Rss"] <= v["Pss"]:
        raise RuntimeError("Did not establish shared file pages across every coding replica.")
    return f"{len(owners[key])} runners, one inode, PSS {v['Pss']/1048576:.2f} GiB, RSS/PSS {v['Rss']/v['Pss']:.2f}x (whole blob)"


def cli_agent(hermes, env, router, children):
    # Real agent, synthetic task, isolated working directory, no shell writes requested.
    before = cap.call(router, "/health")["requests"]
    with tempfile.TemporaryDirectory(prefix="pushbutton-test-agent-") as work:
        prompt = ("Use your delegate_task tool to delegate two independent read-only arithmetic tasks "
                  "to child agents: compute 17+26 and 81-29. Wait for their results, "
                  "then reply with exactly the text PBTEST 43 52. Do not run shell commands or access files.")
        result = subprocess.run([hermes,"chat","--query",prompt,"--quiet","--output-format","stream-json"],
                                env=env,cwd=work,capture_output=True,text=True,timeout=600)
        print(result.stdout)
        print(result.stderr)
        if result.returncode:
            raise RuntimeError(f"Hermes headless exit {result.returncode}; see report.")
        # Require a tool event (not merely assistant prose) and traffic through router.
        events = []
        for line in result.stdout.splitlines():
            try:
                e = json.loads(line)
                if isinstance(e,dict): events.append(e)
            except ValueError:
                pass
        def has_tool(e):
            if isinstance(e,dict):
                return any(k in ("name","tool_name","tool") and v=="delegate_task" for k,v in e.items()) or any(has_tool(v) for v in e.values())
            if isinstance(e,list): return any(has_tool(v) for v in e)
            return False
        if not any(has_tool(e) for e in events) or "PBTEST 43 52" not in result.stdout or cap.call(router,"/health")["requests"]-before < 3:
            raise RuntimeError("Did not observe structured delegation event, expected answer and additional inference traffic.")
    return "delegation event and results observed (not a 14-child execution test)"


def run_suite(args, router, urls, models, approval_url, approval_model, hermes, env, logdir, count):
    from hermes_ollama_fleet import verify_process_guard
    logdir = Path(logdir)
    report = logdir / ("acceptance-" + time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3) + ".log")
    failures = []
    skips = []
    def check(name, fn):
        try:
            with report.open("a") as f, redirect_stdout(f), redirect_stderr(f):
                print("\n=== " + name + " ===",flush=True)
                detail = fn()
            print(f"PASS  {name}" + (f": {detail}" if detail else ""),flush=True)
        except Exception as exc:
            failures.append(name)
            with report.open("a") as f:
                import traceback
                traceback.print_exc(file=f)
            print(f"FAIL  {name}: {str(exc).splitlines()[0][:150]}",flush=True)
    def skip(name, why):
        skips.append(name)
        print(f"SKIP  {name}: {why}",flush=True)
    def topology():
        health = cap.call(router,"/health")
        if health.get("replicas") != len(urls): raise RuntimeError("wrong replica count")
        for u,m in zip(urls,models):
            rows=cap.call(port(u),"/api/ps")["models"]
            if not any(x.get("name")==m and x.get("size_vram",0)>0 and x.get("context_length",0)>=args.context for x in rows):
                raise RuntimeError(f"{u} missing GPU model/context")
        return f"{count} GPUs, {len(urls)} coding, {args.context:,} context; startup GPU/MTP checks passed"
    print("\n=== Pushbutton acceptance ===",flush=True)
    check("Topology / residency / context",topology)
    check("Reviewer concurrency",lambda:f"{verify_overlap(approval_url,approval_model,context=args.approval_context or args.context):.2f}s overlap")
    if args.protect_processes:
        check("Process deny policy",lambda:verify_process_guard(hermes,env))
    else:
        skip("Process deny policy","--protect-processes not requested")
    check("Tool round trip",lambda:cap.test_tools(router,args.model))
    check("Conversation affinity",lambda:affinity(router,args.model))
    check("Concurrent PP/TG",lambda:throughput(urls,models))
    check("Shared model memory",lambda:memory(urls))
    def vision():
        caps=cap.call(port(urls[0]),"/api/show",{"model":models[0]}).get("capabilities",[])
        return "vision" in caps
    try:
        has_vision=vision()
    except Exception as exc:
        has_vision=False
        skip("Vision metadata",str(exc)[:100])
    if has_vision:
        check("Image interpretation",lambda:cap.test_vision(router,args.model))
    else:
        skip("Image interpretation","loaded model does not advertise vision")
    check("Hermes agent delegation",lambda:cli_agent(hermes,env,router,len(urls)-1))
    target=args.test_context or args.context
    check(f"Long context {target:,}",lambda:cap.long_context(port(urls[0]),models[0],target,7200))
    if target<1048576:
        skip("1M actual context","requires --context 1048576 and enough VRAM")
    print(f"SUMMARY: {len(failures)} failed, {len(skips)} skipped. Details: {report}",flush=True)
    return 1 if failures else 0
