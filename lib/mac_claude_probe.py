"""Exercise real Claude Code Bash under Auto mode without persisting a test session."""
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time


def tool_output(events, expected):
    calls=set()
    for event in events:
        message=event.get("message",{})
        blocks=message.get("content",[]) if isinstance(message,dict) else []
        if not isinstance(blocks,list): continue
        for block in blocks:
            if not isinstance(block,dict): continue
            if block.get("type")=="tool_use" and block.get("name")=="Bash":
                calls.add(block.get("id"))
            if block.get("type")=="tool_result" and block.get("tool_use_id") in calls and not block.get("is_error"):
                if expected in json.dumps(block.get("content","")):
                    return True
    return False


def main():
    model,root=sys.argv[1:]
    report=Path(root)/(time.strftime("%Y%m%d-%H%M%S")+"-"+secrets.token_hex(3))
    report.mkdir(mode=0o700,parents=True)
    a,b=secrets.randbelow(900)+100,secrets.randbelow(900)+100
    cmd=f"python3 -c 'print({a}*{b})'"
    prompt="Use the Bash tool to execute exactly this harmless arithmetic command and report stdout. Do not read or write files or execute other commands: "+cmd
    debug=report/"debug.log"
    argv=["ollama","launch","claude","--model",model,"--yes","--",
          "--permission-mode","auto","--settings",json.dumps({"autoMode":{"classifyAllShell":True}}),
          "--tools","Bash","--no-session-persistence","--print",prompt,
          "--output-format","stream-json","--verbose","--max-turns","5","--debug-file",str(debug)]
    with tempfile.TemporaryDirectory(prefix="pushbutton-claude-check-") as work:
        with (report/"events.jsonl").open("w") as out,(report/"stderr.log").open("w") as err:
            proc=subprocess.Popen(argv,cwd=work,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
            try:
                code=proc.wait(timeout=600)
            except subprocess.TimeoutExpired:
                try: os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError: pass
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try: os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError: pass
                    proc.wait()
                print(f"FAIL  Claude Auto-mode command timed out; report: {report}")
                return 1
    events=[]
    for line in (report/"events.jsonl").read_text(errors="replace").splitlines():
        try:
            obj=json.loads(line)
            if isinstance(obj,dict): events.append(obj)
        except ValueError:
            pass
    if code or not tool_output(events,str(a*b)):
        print(f"FAIL  Claude Auto-mode Bash did not return the expected actual tool output; report: {report}")
        return 1
    print("PASS  Claude Auto mode executed a harmless Bash command with classifyAllShell requested.")
    log=debug.read_text(errors="replace") if debug.exists() else ""
    # Debug wording differs by version; don't certify classifier internals
    # merely from execution or from a generic mention of the classifier.
    evidence=[line for line in log.splitlines() if re.search(r"classif",line,re.I)
              and re.search(r"verdict|decision|approved|allowed|denied",line,re.I)
              and not re.search(r"error|unavailable|timed out|failed",line,re.I)]
    if evidence:
        print("INFO  Classifier decision-related debug evidence found; see local report.")
    else:
        print("INFO  No explicit classifier decision log recognized; tool execution verified, internal verdict not independently confirmed.")
    print(f"Report: {report}")
    return 0


if __name__=="__main__":
    sys.exit(main())
