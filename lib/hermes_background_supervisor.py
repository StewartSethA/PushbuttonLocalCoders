"""Provision a detached native Hermes cron supervisor for managed Kanban fleets.

Run only before the gateway starts, using the gateway's own Hermes runtime and
cron API. Never modify an existing job or create a second supervisor beside
operator-owned cron automation. The cron response stays local, not in chat.
"""
import argparse
import json
from pathlib import Path

NAME = "Pushbutton durable board supervisor v1"
PROMPT = """Coordinate the durable Kanban board, not the interactive chat. Inspect the current board and its explicit user-authorized root objectives first. If no outstanding authorized objective exists, stop without inventing work. Review new results, verify their cited artifacts, unblock only within existing authority, and create nonduplicative dependent follow-ups when necessary. Never redo an existing card, change approvals, terminate infrastructure, or infer permission from a blocked card. Delegate expensive work to persistent workers. Preserve independent research and append-only experiment records. Write a concise evidence-based RESEARCH_DIGEST.md in the workspace from existing documented findings, including quantitative values, denominators, baselines, negative results, limitations and artifact paths. Do not present unverified claims as discoveries. Leave research that needs human decisions explicitly blocked. Your output is local only; do not wake the interactive session."""

def provision(list_jobs, create_job, *, workspace, model, base_url):
    """No duplicate job, no change to explicit pauses or pre-existing jobs."""
    jobs = list_jobs(include_disabled=True)
    managed = [j for j in jobs if j.get("name") == NAME]
    if len(managed) > 1:
        raise RuntimeError("Duplicate managed supervisor jobs; resolve explicitly.")
    if managed:
        job = managed[0]
        if job.get("base_url") != base_url or job.get("workdir") != str(workspace):
            return {"status": "existing-route-needs-review", "job_id": job["id"]}
        return {"status": "existing", "job_id": job["id"], "enabled": job.get("enabled")}
    # Existing user-defined supervisors may coordinate this same board even
    # without a workdir. Do not infer their purpose from untrusted prompt text.
    active = [j for j in jobs if j.get("enabled", True) and not j.get("no_agent")]
    if active:
        return {"status": "operator-cron-present", "job_ids": [j["id"] for j in active]}
    job = create_job(name=NAME, schedule="every 15m", prompt=PROMPT, repeat=None,
                     deliver="local", failure_deliver="local", attach_to_session=False,
                     workdir=str(workspace), model=model, provider="custom",
                     base_url=base_url, enabled_toolsets=["kanban", "file", "terminal"],
                     reasoning_effort="low", catch_up=False)
    return {"status": "created", "job_id": job["id"]}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", required=True)
    a = p.parse_args()
    workspace = a.workspace.resolve(strict=True)
    if not workspace.is_dir() or workspace == Path.home() or workspace == Path("/"):
        raise RuntimeError("A specific research/project workspace is required.")
    from cron.jobs import list_jobs
    from cron.scheduler import create_job_with_scheduler_registration
    print(json.dumps(provision(list_jobs, create_job_with_scheduler_registration,
                               workspace=workspace, model=a.model, base_url=a.base_url)))

if __name__ == "__main__":
    main()
