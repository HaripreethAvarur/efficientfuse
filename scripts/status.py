"""Progress of queued full runs: one bar per workload, an overall bar, and (with --gpu) live GPU use.

    python scripts/status.py            # once
    python scripts/status.py --gpu      # also query each running job's GPU (nvidia-smi via srun)
    watch -n 60 python scripts/status.py

Reads runs/queue/order.txt and runs/queue/claimed/ (scripts/worker.sh) and each worker's
slurm-<job>.out. A case is 2 passes x (candidates + eager) x rounds x 2 trials (timing, energy);
every finished trial prints one "round r/R" line, so progress is exact. ETAs extrapolate from
the trial rate so far (5 s per trial before a workload starts).
"""

import argparse
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUEUE = ROOT / "runs" / "queue"
CATALOG = ROOT / "src" / "efficientfuse" / "workloads" / "catalog"
SECONDS_PER_TRIAL = 5.0  # before any measurement of a workload exists
WIDTH = 28
STAMP = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)  (\S+) (\S+)  (.*)$")


def bar(fraction, width=WIDTH):
    fraction = max(0.0, min(1.0, fraction))
    full = int(fraction * width)
    part = " ▏▎▍▌▋▊▉"[int((fraction * width - full) * 8)] if full < width else ""
    return "█" * full + part + " " * (width - full - len(part))


def catalog_info(name):
    """(case labels, candidates per case incl. eager) from the catalog file, without importing it."""
    text = next(CATALOG.rglob(f"{name}.py")).read_text()
    cases = re.findall(
        r'"([A-Za-z0-9_.x-]+)":\s*\{', re.search(r"cases=(\{.*?\}),\n    [a-z_]+=", text, re.S)[1]
    )
    block = re.search(r"stages=(\[.*?\n    \]|\[.*?\]|\d+)", text, re.S)
    stages = len(re.findall(r"\(\s*\"", block[1])) if block and block[1].startswith("[") else 3
    return cases, 2 * 2 ** (stages - 1) + 1


def parse_log(path, name):
    """Per case: candidates, trials done, first/last timestamps, finished flag, verdicts."""
    cases = {}
    if not path.exists():
        return cases
    for line in path.read_text(errors="replace").splitlines():
        m = STAMP.match(line)
        if not m or m[2] != name:
            continue
        when = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S").timestamp()
        case = cases.setdefault(
            m[3], {"cand": None, "trials": 0, "start": when, "last": when, "done": False, "v": []}
        )
        case["last"] = when
        message = m[4]
        if found := re.match(r"(\d+) compiled candidates \+ eager", message):
            case["cand"] = int(found[1]) + 1
        elif re.search(r"(timing|energy) round \d+/\d+ ", message):
            case["trials"] += 1
        elif message.startswith("@ "):
            case["v"].append(message.split("  (")[0])
        elif message.startswith("results:") or message.startswith("FAILED"):
            case["done"] = True
            case["failed"] = message.startswith("FAILED")
    return cases


def gpu_stats(job):
    try:
        out = subprocess.run(
            [
                "srun",
                f"--jobid={job}",
                "--overlap",
                "-n1",
                "nvidia-smi",
                "--query-gpu=utilization.gpu,power.draw,memory.used,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True  # fmt: skip
            ,
            text=True,
            timeout=30,
        ).stdout.strip()
        util, power, mem, temp = [x.strip() for x in out.splitlines()[0].split(",")]
        return (
            f"GPU {util:>3}% | {float(power):5.0f} W | {int(float(mem)) / 1024:4.1f} GB | {temp} C"
        )
    except Exception:
        return "GPU n/a"


def squeue():
    out = subprocess.run(
        ["squeue", "--me", "-h", "-o", "%i|%a|%T|%M|%j"], capture_output=True, text=True
    ).stdout
    jobs = [line.split("|") for line in out.splitlines()]
    return {j[0]: j for j in jobs if j[4] == "ef_worker"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true", help="query GPU use of running workers")
    args = parser.parse_args()
    order = (QUEUE / "order.txt").read_text().split()
    jobs = squeue()
    running = {j: v for j, v in jobs.items() if v[2] == "RUNNING"}
    total_trials = done_trials = 0
    remaining_seconds = 0.0
    rows = []
    for name in order:
        labels, default_cand = catalog_info(name)
        claim = QUEUE / "claimed" / name
        job = account = None
        if (claim / "by").exists():
            job, account = (claim / "by").read_text().split()[:2]
        cases = parse_log(ROOT / f"slurm-{job}.out", name) if job else {}
        need = got = 0
        rate = []
        for label in labels:
            case = cases.get(label, {})
            per_case = 2 * (case.get("cand") or default_cand) * 5 * 2
            trials = per_case if case.get("done") else min(case.get("trials", 0), per_case)
            need += per_case
            got += trials
            if case.get("trials"):
                rate.append((case["last"] - case["start"]) / case["trials"])
        seconds_per_trial = sum(rate) / len(rate) if rate else SECONDS_PER_TRIAL
        finished = (claim / "done").exists()
        if finished:
            got = need
        left = (need - got) * seconds_per_trial
        total_trials += need
        done_trials += got
        remaining_seconds += left
        failed = any(c.get("failed") for c in cases.values())
        if finished:
            state = "FAILED" if failed or (claim / "done").read_text().split()[0] != "0" else "done"
        elif job in running:
            state = f"running {running[job][3]}"
        elif job:
            state = "ended?" if job not in jobs else jobs[job][2].lower()
        else:
            state = "waiting"
        current = next((l for l in labels if not cases.get(l, {}).get("done")), None)
        detail = f"case {current} ({labels.index(current) + 1}/{len(labels)})" if current else ""
        if state.startswith("running") and current:
            eta = time.strftime("%H:%M", time.localtime(time.time() + left))
            detail += f", ETA {eta}"
        verdicts = [v for c in cases.values() for v in c["v"] if v.startswith("@ 5%")]
        rows.append((name, got / need, state, account, job, detail, verdicts))
    width = max(len(r[0]) for r in rows)
    now = time.strftime("%H:%M:%S")
    print(f"EfficientFuse full runs  ({now})\n")
    for name, fraction, state, account, job, detail, verdicts in rows:
        where = f"{account.split('_')[0]} job {job}" if job else ""
        print(
            f"{name:<{width}} {bar(fraction)} {fraction * 100:5.1f}%  {state:<14} {where:<24} {detail}"
        )
        if args.gpu and job in running:
            print(f"{'':<{width}}   └ {gpu_stats(job)}")
        for verdict in verdicts:
            print(f"{'':<{width}}   └ {verdict.replace('@ 5%: ', '5%: ')}")
    gpus = max(1, len(running))
    overall = done_trials / total_trials
    eta = time.strftime("%a %H:%M", time.localtime(time.time() + remaining_seconds / gpus))
    print(f"\n{'OVERALL':<{width}} {bar(overall)} {overall * 100:5.1f}%  "
          f"{len(running)} GPU(s) running, ETA about {eta} at this rate")  # fmt: skip
    waiting = sum(1 for j in jobs.values() if j[2] == "PENDING")
    print(f"{'':<{width}} {waiting} worker job(s) queued")


if __name__ == "__main__":
    main()
