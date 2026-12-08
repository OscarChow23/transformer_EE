#!/usr/bin/env python
"""Watch submitted loop jobs and report refusals, failures and refusals still to come.

    watch_queue.py            check once; print and log only what changed since the last check
    watch_queue.py --status   print the current state of every watched job (logs nothing)
    watch_queue.py --baseline mark every current event as seen without alerting (first setup)

Reads every RUNS_ROOT/rNN/TRIAL/submissions.log written in the last 14 days. Per job:
  - PENDING:  runs check_go(TRIAL) now. A problem (checkout moved off the GO commit, tracked
              files edited, signed file changed) means job-start WILL refuse it -> WARN early.
  - started:  provenance.json `refused` set -> REFUSED (job-start stopped it).
  - ended:    FAILED / TIMEOUT / CANCELLED / OUT_OF_MEMORY / NODE_FAIL -> FAILED, with the tail
              of slurm-JOBID.out. COMPLETED -> OK.
New events are appended to RUNS_ROOT/QUEUE_ALERTS.md and printed. State lives in
RUNS_ROOT/.queue_watch_state.json, so each event is reported once. Run from cron.
"""
import datetime
import glob
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loop  # noqa: E402

ALERTS = os.path.join(loop.RUNS_ROOT, "QUEUE_ALERTS.md")
STATE = os.path.join(loop.RUNS_ROOT, ".queue_watch_state.json")
LINE_RE = re.compile(r"^(\S+) (\S+)-(fhc|rhc) Submitted batch job (\d+)")
BAD = ("FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE")


def submitted_jobs():
    cutoff = time.time() - 14 * 86400
    jobs = []
    for log in glob.glob(os.path.join(loop.RUNS_ROOT, "r*", "*", "submissions.log")):
        if os.path.getmtime(log) < cutoff:
            continue
        for line in open(log):
            m = LINE_RE.match(line.strip())
            if m:
                jobs.append(dict(trial=m.group(2), horn=m.group(3), job=m.group(4)))
    return jobs


def slurm_state(job):
    out = subprocess.run(["sacct", "-X", "-n", "-P", "-j", job, "-o", "State"], capture_output=True, text=True).stdout
    return (out.split() or ["UNKNOWN"])[0].split()[0]


def check(j):
    """(status, detail) for one job."""
    rd = os.path.join(loop.trial_root(j["trial"]), j["horn"])
    state = slurm_state(j["job"])
    prov_path = os.path.join(rd, "provenance.json")
    prov = json.load(open(prov_path)) if os.path.exists(prov_path) else {}
    if prov.get("slurm_job_id") == j["job"] and prov.get("refused"):
        return "REFUSED", "job-start refused it: " + "; ".join(prov["refused"])
    if state == "PENDING":
        try:
            problems = loop.check_go(j["trial"])
        except Exception as e:  # noqa: BLE001 - report, never crash the watcher
            problems = [f"check_go raised {e!r}"]
        if problems:
            return "WILL-REFUSE", "pending, but job-start would refuse it now: " + "; ".join(problems)
        return "PENDING", ""
    if state.startswith(BAD):
        tail = ""
        outs = glob.glob(os.path.join(rd, f"slurm-{j['job']}.out"))
        if outs:
            tail = " | ".join(open(outs[0], errors="replace").read().strip().splitlines()[-3:])
        return "FAILED", f"Slurm state {state}" + (f"; log tail: {tail}" if tail else "")
    return state, ""


def main():
    rows = [(j, *check(j)) for j in submitted_jobs()]
    if "--status" in sys.argv:
        for j, status, detail in rows:
            print(f"{j['job']:>6} {status:<12} {j['trial']}-{j['horn']} {detail}")
        return
    seen = json.load(open(STATE)) if os.path.exists(STATE) else {}
    now = datetime.datetime.now().isoformat(timespec="seconds")
    new = []
    for j, status, detail in rows:
        key = f"{j['job']}:{status}"
        if status in ("REFUSED", "WILL-REFUSE", "FAILED", "COMPLETED") and key not in seen:
            seen[key] = now
            new.append(f"- {now} **{status}** job {j['job']} `{j['trial']}-{j['horn']}`: {detail or 'finished'}")
    if "--baseline" in sys.argv:
        json.dump(seen, open(STATE, "w"), indent=1)
        print(f"baseline: {len(new)} existing event(s) marked as seen, none reported")
        return
    if new:
        with open(ALERTS, "a") as f:
            f.write("\n".join(new) + "\n")
        json.dump(seen, open(STATE, "w"), indent=1)
        print("\n".join(new))


if __name__ == "__main__":
    main()
