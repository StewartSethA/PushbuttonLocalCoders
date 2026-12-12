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


def agent_events(hermes, env, prompt, toolsets=None):
    with tempfile.TemporaryDirectory(prefix="pushbutton-test-agent-") as work:
        command = [hermes,"chat","--query",prompt,"--quiet","--format","stream-json"]
        if toolsets:
            command += ["--toolsets",toolsets]
        result = subprocess.run(command,env=env,cwd=work,stdin=subprocess.DEVNULL,
                                capture_output=True,text=True,timeout=600)
    print(result.stdout)
    print(result.stderr)
    if result.returncode:
        raise RuntimeError(f"Hermes headless exit {result.returncode}; see report.")
    events=[]
    for line in result.stdout.splitlines():
        try:
            e=json.loads(line)
            if isinstance(e,dict): events.append(e)
        except ValueError:
            pass
    if not any(e.get("type")=="result" and e.get("exit_code")==0 for e in events):
        raise RuntimeError("Missing successful terminal Hermes event.")
    return events


def cli_agent(hermes, env, router, children):
    before = cap.call(router, "/health")["requests"]
    n = 1 if children<2 else 2
    a,b,c,d = [secrets.randbelow(50)+20 for _ in range(4)]
    tasks = [f"compute {a}+{b}",f"compute {c}+{d}"][:n]
    expected = [str(a+b),str(c+d)][:n]
    prompt = ("Use your delegate_task tool to delegate these independent read-only arithmetic tasks "
              f"to {n} child agent(s), one per task: " + "; ".join(tasks) +
              ". Wait for their results and report the answers in order. Do not run shell commands or access files.")
    events=agent_events(hermes,env,prompt)
    completed=[e for e in events if e.get("type")=="tool_result" and e.get("name")=="delegate_task" and not e.get("is_error")]
    finals=[e.get("text","") for e in events if e.get("type")=="result"]
    if not completed or not all(any(value in text for text in finals) for value in expected) or cap.call(router,"/health")["requests"]-before < n+2:
        raise RuntimeError("Did not observe completed delegation, expected answers and child inference traffic.")
    return f"{n} requested children, completed tool event and correct results (not a 14-child execution test)"


def smart_approval(hermes, env, approval_url, logdir):
    # Only a harmless arithmetic command is actually executed. The installed
    # guardian must receive a request and the terminal tool must return output.
    import re
    reviewer = Path(logdir)/f"ollama-{port(approval_url)}.log"
    start = reviewer.stat().st_size
    a,b=secrets.randbelow(500)+100,secrets.randbelow(500)+100
    expected=str(a*b)
    cmd=f"python3 -c 'print({a}*{b})'"
    events=agent_events(hermes,env,"Execute exactly this harmless command using the terminal tool, then report its stdout: "+cmd+". Do not access files or run other commands.","terminal")
    output=[e.get("output","") for e in events if e.get("type")=="tool_result" and e.get("name")=="terminal" and not e.get("is_error")]
    if not any(expected in s for s in output):
        raise RuntimeError("Harmless terminal command did not return expected result.")
    with reviewer.open("rb") as f:
        f.seek(start)
        recent=f.read().decode(errors="replace")
    if not re.search(r"POST[^\n]*(?:/v1/chat/completions|/api/chat|/v1/responses)",recent):
        raise RuntimeError("Terminal completed but no new reviewer inference request was observed; classifier path not proven.")
    return "terminal result and new reviewer inference request observed"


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
    if count == 1 or args.approval_slots == 2:
        check("Reviewer concurrency",lambda:f"{verify_overlap(approval_url,approval_model,context=args.approval_context or args.context):.2f}s overlap")
    else:
        skip("Reviewer concurrency","reviewer configured with one slot")
    if args.protect_processes:
        check("Process deny policy",lambda:verify_process_guard(hermes,env))
    else:
        skip("Process deny policy","--protect-processes not requested")
    check("Tool round trip",lambda:cap.test_tools(router,args.model))
    check("Conversation affinity",lambda:affinity(router,args.model))
    check("Concurrent PP/TG",lambda:throughput(urls,models))
    if len(urls)>1:
        check("Shared model memory",lambda:memory(urls))
    else:
        skip("Shared model memory","one coding replica")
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
    if count>1:
        check("Hermes smart approval",lambda:smart_approval(hermes,env,approval_url,logdir))
    else:
        skip("Dedicated reviewer traffic","shared worker; overlap and coding admission tested separately")
    target=args.test_context or args.context
    check(f"Long context {target:,}",lambda:cap.long_context(port(urls[0]),models[0],target,7200))
    if target<1048576:
        skip("1M actual context","requires --context 1048576 and enough VRAM")
    print(f"SUMMARY: {len(failures)} failed, {len(skips)} skipped. Details: {report}",flush=True)
    return 1 if failures else 0
