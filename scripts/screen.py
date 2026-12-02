"""Quick screen: for workload variants (stages, compiler policy, sizes), does a split beat full fusion?

Not a result: CUDA Graph replay only, 3 rounds of 3 s, no validation pass. It only finds the
(workload, stages, size) combinations worth a full pipeline run.

    python scripts/screen.py scripts/screen_plan.json [--check] [--only LABEL ...]
    sbatch scripts/screen.sh [--only LABEL ...]          (on a GPU node)

plan.json: [{"workload": ..., "label": ..., "stages": [[name, start], ...] (optional),
             "gemm_backend": ... (optional), "cases": {label: params}}, ...]
Output: runs/screen/screen.csv (one row per variant and case, appended as it goes).
"""

import argparse
import csv
import dataclasses
import importlib
import json
import statistics
import time
import traceback
from pathlib import Path

from efficientfuse import report as report_mod
from efficientfuse.workloads import registry

WORK = Path(__file__).resolve().parent.parent / "runs" / "screen"  # git-ignored
OUT = WORK / "screen.csv"
FIELDS = ["time", "workload", "label", "case", "candidates", "full_uJ", "full_us",
          "separate_uJ", "best_partial", "best_partial_uJ", "best_partial_us",
          "best_split_vs_full_pct", "ci_low_pct", "ci_high_pct", "verdict_5", "verdict_15",
          "chosen_15", "fastest", "error"]  # fmt: skip


def patch(variant):
    files = registry._files()
    name = variant["workload"]
    module = importlib.import_module(
        f"efficientfuse.workloads.catalog.{files[name].parent.name}.{name}"
    )
    base = module.__dict__.setdefault("_ORIGINAL", module.WORKLOAD)
    changes = {"cases": variant["cases"]}
    if "stages" in variant:
        changes["stages"] = [tuple(s) for s in variant["stages"]]
    if "gemm_backend" in variant:
        changes["gemm_backend"] = variant["gemm_backend"]
    module.WORKLOAD = dataclasses.replace(base, **changes)


def write(row):
    new = not OUT.exists()
    with open(OUT, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def screen(variant, case, workdir):
    from efficientfuse.config import ExperimentConfig
    from efficientfuse.pipeline import MAX_GROUPINGS
    from efficientfuse.planner.calibrate import benchmark_context, create_context
    from efficientfuse.planner.verdict import decide

    definition = registry.get_definition(variant["workload"])
    config = ExperimentConfig(
        workload=variant["workload"],
        cases=(case,),
        device="cuda:0",
        modes=("graph",),
        max_partitions=MAX_GROUPINGS,
        rtol=definition.rtol,
        atol=definition.atol,
        gemm_backend=definition.gemm_backend,
        replay_input_refresh="on_change",
        rounds=3,
        window_seconds=3.0,
        eager_baseline=False,
    )
    context = create_context(config, case, exclusive_gpu=True)
    report = benchmark_context(context, workdir / f"{case}.json", exclusive_gpu=True)
    info = report_mod.describe(report)
    rows = decide([report], info, (0.05, 0.15))
    seconds, joules = rows[0]["seconds"], rows[0]["joules"]
    by_cat = {}
    for cid in joules:
        by_cat.setdefault(info[cid]["category"], []).append(cid)
    full = min(by_cat["full"], key=joules.get)
    separate = min(by_cat.get("separate", [full]), key=joules.get)
    partial = min(by_cat["partial"], key=joules.get) if by_cat.get("partial") else None
    overall = rows[0]["overall"]
    ratio = overall["ratio"] or {}
    pct = lambda x: round((x - 1) * 100, 1) if x else ""  # noqa: E731
    return {
        "candidates": len(joules),
        "full_uJ": round(joules[full] * 1e6, 2),
        "full_us": round(seconds[full] * 1e6, 2),
        "separate_uJ": round(joules[separate] * 1e6, 2),
        "best_partial": info[partial]["candidate"] if partial else "",
        "best_partial_uJ": round(joules[partial] * 1e6, 2) if partial else "",
        "best_partial_us": round(seconds[partial] * 1e6, 2) if partial else "",
        "best_split_vs_full_pct": pct(ratio.get("median")),
        "ci_low_pct": pct(ratio.get("low")),
        "ci_high_pct": pct(ratio.get("high")),
        "verdict_5": rows[0]["verdict"],
        "verdict_15": rows[1]["verdict"],
        "chosen_15": info[rows[1]["chosen"]]["candidate"],
        "fastest": info[rows[0]["fastest"]]["candidate"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("--check", action="store_true", help="CPU check of every variant only")
    parser.add_argument("--only", nargs="+", help="variant labels to run")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if args.only:
        plan = [v for v in plan if v["label"] in args.only]
    for variant in plan:
        patch(variant)
        if args.check:
            from efficientfuse.pipeline import check

            check(variant["workload"], log=lambda m, v=variant: print(f"[{v['label']}] {m}"))
            continue
        workdir = WORK / "raw" / variant["label"]
        workdir.mkdir(parents=True, exist_ok=True)
        for case in variant["cases"]:
            row = {"time": time.strftime("%H:%M:%S"), "workload": variant["workload"],
                   "label": variant["label"], "case": case}  # fmt: skip
            try:
                row.update(screen(variant, case, workdir))
            except Exception as error:  # keep screening the rest
                row["error"] = f"{type(error).__name__}: {error}"[:300]
                traceback.print_exc()
            print({k: v for k, v in row.items() if v != ""}, flush=True)
            write(row)


if __name__ == "__main__":
    main()
