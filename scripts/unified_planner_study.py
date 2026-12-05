"""Run the unified public prepare API on published winners, with a separate cache."""
import argparse
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from prepare_stock_winners import check, key, load_case, preflight, winners
from compare_published_a40 import REV
from compare_torch_compile import read_json, write_csv
from efficientfuse.planner.cache import write_json_atomic
from efficientfuse.planner.unified_selection import eligible
from efficientfuse.records import summarize_candidate

ROUNDS = 3


@contextmanager
def published_case(published, case="vit_layer/b1"):
    """Load and verify the pinned original model, inputs, and policy from the bundle."""
    from efficientfuse import workloads
    from efficientfuse.workloads import catalog, registry

    row = next(row for row in winners() if key(row) == case)
    published = Path(published).resolve()
    base = published / "src/efficientfuse/workloads"
    name = "efficientfuse.workloads.models"
    module_spec = importlib.util.spec_from_file_location(name, base / "models.py")
    models = importlib.util.module_from_spec(module_spec)
    with (patch.dict(sys.modules, {name: models}), patch.object(workloads, "models", models, create=True),
          patch.object(registry, "CATALOG", base / "catalog"),
          patch.object(catalog, "__path__", [str(base / "catalog")])):
        module_spec.loader.exec_module(models)
        model, inputs, spec, historical, manifest = load_case(row, published)
        settings = dict(workload=row["workload"], exclusive_gpu=True, selection="unified",
                        search_budget=len(historical["metadata"]["partitions"]), rounds=ROUNDS,
                        seed=spec.seed, rtol=spec.rtol, atol=spec.atol,
                        gemm_backend=row["configured_policy"], relax_triton=row["policy_category"] == "relaxed",
                        replay_input_refresh=manifest["input_refresh"])
        yield row, model, inputs, spec, historical, settings


def worker(args):
    import torch
    import efficientfuse.api as api
    from efficientfuse import PreparationError, prepare
    from efficientfuse.execution.buffers import synchronize
    from efficientfuse.measurement.energy import NvmlEnergyMeter
    from efficientfuse.planner import unified

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA A40":
        raise RuntimeError("Expected one visible NVIDIA A40")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    meter = NvmlEnergyMeter.open(torch.device("cuda:0"), exclusive_gpu=True)
    try:
        reason = meter.qualification_reason(meter.snapshot()) if meter.available else meter.reason
        if reason:
            raise RuntimeError(f"GPU qualification failed: {reason}")
        uuid = meter.identity["nvml_uuid"]
    finally:
        meter.close()
    if args.phase == "B" and read_json(args.directory / "A.json")["gpu_uuid"] != uuid:
        raise RuntimeError("Different physical GPU from calibration")

    plans, stock, searches = [], [], []
    real_context, real_stock, real_calibrate = api._context, unified.prepare_stock, api.calibrate_unified

    def context(*a, **kw):
        ctx = real_context(*a, **kw)
        if args.phase == "A":
            preflight(ctx, row, historical, args.directory)
        original = ctx.prepare_candidate

        def count(cid, *inner_args, **inner_kwargs):
            plans.append(cid)
            return original(cid, *inner_args, **inner_kwargs)

        ctx.prepare_candidate = count
        return ctx

    def stock_build(ctx, route, path):
        stock.append(route.id)
        return real_stock(ctx, route, path)

    def calibration(*a, **kw):
        searches.append("unified")
        return real_calibrate(*a, **kw)

    with (published_case(args.published, args.worker) as (row, model, inputs, spec, historical, settings),
          patch.object(api, "_context", context), patch.object(api, "calibrate_unified", calibration),
          patch.object(unified, "prepare_stock", stock_build)):
        record = {"pid": os.getpid(), "gpu_uuid": uuid, "settings": settings,
                  "compiler_cache": {name: os.environ.get(name) for name in
                                     ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_FX_GRAPH_CACHE")},
                  "benchmark_calls": searches, "planner_builds": plans, "stock_builds": stock}
        try:
            with prepare(model, inputs, cache_dir=args.directory / "decisions", **settings,
                         calibrate_on_miss=args.phase == "A", progress=lambda s: print(s, flush=True)) as executor:
                executor.run(inputs)
                synchronize(torch.device("cuda:0"))
                first_output = (perf_counter_ns() - args.spawn_ns) / 1e9
                proof = check(SimpleNamespace(run=executor.run, device=next(iter(inputs.values())).device),
                              model, inputs, spec)
                if proof["status"] != "passed":
                    raise RuntimeError(f"Two-batch eager comparison failed: {proof}")
                if args.phase == "B" and (
                    executor.cache_status != "hit" or searches or plans + stock != [executor.selected_id]
                    or executor.candidates_prepared != 1
                ):
                    raise RuntimeError("Fresh process did not rebuild exactly one route without calibration")
                record.update(status="validated", decision_key=executor.decision_key,
                              selected_id=executor.selected_id, route=executor.route,
                              groups=executor.selected_groups, stock_mode=executor.stock_mode,
                              execution_mode=executor.execution_mode, cache_status=executor.cache_status,
                              candidates_prepared=executor.candidates_prepared, correctness=proof,
                              compilation=executor._acquired.prepared.record.compilation,
                              first_output_seconds=first_output, calibration=executor.calibration)
        except PreparationError as error:
            record.update(status=error.status, reason=error.reason,
                          decision_key=error.decision_key, calibration=error.evidence)
        record["compiler_cache_counters"] = dict(torch._dynamo.utils.counters["inductor"])
        write_json_atomic(args.directory / f"{args.phase}.json", record)
        print(f"{args.worker} process {args.phase} PID {os.getpid()}: {record['status']}", flush=True)


def validation_rows(calibration):
    path = calibration.get("validation_report")
    if not path or not Path(path).is_file():
        return {}, {}
    report = read_json(path)
    rows, entries = {}, {}
    for cid, entry in report["candidates"].items():
        route = entry.get("metadata", {})
        partition = route.get("partition", {})
        family = "stock" if "stock_mode" in route else "planner"
        m = summarize_candidate(entry, report["config"]["rounds"], gpu_run=True)
        row = {"candidate_id": cid, "family": family, "stock_mode": route.get("stock_mode"),
               "execution_mode": route.get("mode"), "group_count": len(partition.get("groups", [])) or 1,
               "gpu_uuid": report["energy_identity"].get("nvml_uuid"),
               "runtime_us": m["timing"]["median"] * 1e6 if m["timing"]["median"] is not None else None,
               "energy_mj": m["energy"]["median"] * 1e3 if m["energy"]["median"] is not None else None,
               "timing_windows": m["timing"]["count"], "energy_windows": m["energy"]["count"],
               "valid": m["eligible_for_selection"]}
        entries[cid] = row
        if row["valid"]:
            rows[cid] = {"seconds": m["timing"]["median"], "joules": m["energy"]["median"], "family": family}
    return rows, entries


def preview(directory, calibration):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, entries = validation_rows(calibration)
    fastest, limit, feasible = eligible(rows) if rows else (None, None, [])
    validation = calibration.get("validation", {})
    selected = validation.get("selected_id")
    whole = next((cid for cid, row in entries.items()
                  if row["family"] == "planner" and row["group_count"] == 1 and row["execution_mode"] == "graph"), None)
    split = min((cid for cid in feasible if entries[cid]["family"] == "planner"
                 and entries[cid]["group_count"] > 1 and entries[cid]["execution_mode"] == "graph"),
                key=lambda cid: (rows[cid]["joules"], rows[cid]["seconds"], cid), default=None)
    plot = {cid: "stock " + row["stock_mode"] for cid, row in entries.items() if row["family"] == "stock"}
    if whole:
        plot[whole] = "EnergyFuse whole + replay"
    if split:
        plot[split] = f"Best eligible split + replay ({split})"
    if selected:
        plot.setdefault(selected, f"Validated route ({selected})")

    fig, ax = plt.subplots(figsize=(8.9, 5.5), layout="constrained")
    if rows:
        ax.scatter([d["seconds"] * 1e6 for d in rows.values()],
                   [d["joules"] * 1e3 for d in rows.values()],
                   s=19, alpha=.38, color="0.55", label="Other measured candidates")
        ax.axvline(limit * 1e6, linestyle="--", color="0.35", label="5% runtime cutoff")
    missing = []
    offsets = [(8, 9), (8, -13), (-8, 10), (-8, -16), (26, -22), (26, 20), (26, -1)]
    for i, (cid, label) in enumerate(plot.items()):
        if cid not in rows:
            missing.append(label)
            continue
        row = rows[cid]
        x, y = row["seconds"] * 1e6, row["joules"] * 1e3
        color = "tab:blue" if row["family"] == "stock" else "tab:green"
        ax.scatter(x, y, s=62, color=color, zorder=3)
        if cid == selected:
            ax.scatter(x, y, s=205, marker="*", color="tab:orange", edgecolor="black",
                       linewidth=.7, zorder=4, label="Validated deployment")
        dx, dy = offsets[i % len(offsets)]
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="right" if dx < 0 else "left", fontsize=8,
                    arrowprops={"arrowstyle": "-", "color": "0.45", "lw": .65})
    if missing:
        ax.text(.99, .04, "Unavailable: " + ", ".join(missing), transform=ax.transAxes,
                ha="right", fontsize=8, wrap=True)
    caption = (f"Validated route: {selected}." if selected else "No validated deployment choice.")
    if calibration.get("verdict") == "planner_latency":
        caption += " No stock mode met the runtime cutoff."
    if calibration.get("verdict") == "inconclusive" or calibration.get("status") == "inconclusive":
        caption += " Energy comparison inconclusive."
    if calibration.get("status") == "incomplete":
        caption += " Comparison incomplete. The cutoff uses available readings."
    if split is None:
        caption += " No eligible split + replay in the available readings."
    ax.set(title="ViT layer · batch 1 · fresh validation", xlabel="Median runtime (µs/call)",
           ylabel="Median GPU energy (mJ/call)")
    ax.margins(x=.17, y=.18)
    ax.grid(alpha=.25)
    if rows:
        ax.legend(loc="upper left", fontsize=8)
    fig.supxlabel(caption, fontsize=8)
    for ext in ("png", "pdf"):
        path = directory / f"vit-b1-validation.{ext}"
        fig.savefig(path, dpi=210)
        print(path.resolve(), flush=True)
    plt.close(fig)


def render(root):
    cases, implementations = [], []
    for row in winners():
        case = key(row)
        summaries = sorted((root / case).glob("attempt-*/summary.json"))
        summary = read_json(summaries[-1]) if summaries else {}
        if not summary and case != "vit_layer/b1" and not (root / case).exists():
            continue
        a, b = summary.get("A") or {}, summary.get("B") or {}
        cal = a.get("calibration") or {}
        valid = cal.get("validation", {})
        paired = valid.get("paired") or {}
        costs = cal.get("calibration_cost", {})
        stock = (valid.get("frozen") or {}).get("picks", {}).get("stock")
        stock_ok = (valid.get("frozen_eligible") or {}).get("stock")
        fastest = valid.get("fastest_id")
        rows, plotting = validation_rows(cal)
        best_stock = min((cid for cid in valid.get("eligible_ids", []) if rows[cid]["family"] == "stock"),
                         key=lambda cid: (rows[cid]["joules"], rows[cid]["seconds"], cid), default=None)
        chosen = a.get("selected_id")
        fresh = rows.get(chosen, {})
        gap = (100 * (fresh["seconds"] / rows[fastest]["seconds"] - 1)
               if fresh and fastest in rows else None)
        delta = (rows[stock]["joules"] - fresh["joules"]
                 if cal.get("verdict") == "planner_energy_win" and fresh else None)
        cases.append({"case": case, "shape": row["input_shape"], "dtype": row["dtype"],
                      "historical_pick": row["published_candidate_id"], "route": a.get("route"),
                      "new_pick": chosen, "best_eligible_stock": best_stock,
                      "frozen_stock": stock, "frozen_stock_eligible": stock_ok,
                      "runtime_us": fresh.get("seconds", 0) * 1e6 if fresh else None,
                      "energy_mj": fresh.get("joules", 0) * 1e3 if fresh else None,
                      "gap_pct": gap, "paired_saving_pct": paired.get("median_pct"),
                      "interval_pct": paired.get("interval_pct"), "lower_energy_rounds": paired.get("lower_energy_rounds"),
                      "calibration_s": costs.get("seconds"), "calibration_j": costs.get("gpu_energy_j"),
                      "energy_break_even_calls": (int(costs["gpu_energy_j"] / delta) + 1 if delta and delta > 0 else None),
                      "cache_hit": b.get("cache_status"), "candidates_prepared_on_hit": b.get("candidates_prepared"),
                      "first_output_s": b.get("first_output_seconds"), "A_pid": a.get("pid"), "B_pid": b.get("pid"),
                      "gpu_uuid": a.get("gpu_uuid"), "verdict": cal.get("verdict", summary.get("status", "pending")),
                      "outcome": summary.get("status", "pending"), "reason": summary.get("reason") or cal.get("reason")})
        implementations.extend({"case": case, **value,
                                "valid_and_eligible": cid in valid.get("eligible_ids", []),
                                "selected": cid == chosen} for cid, value in plotting.items())
    write_csv(root / "cases.csv", cases)
    if implementations:
        write_csv(root / "implementations.csv", implementations)
    counts = dict(planner_split=0, planner_whole=0, stock=0, inconclusive=0, incomplete=0)
    for case in cases:
        if case["outcome"] == "incomplete":
            counts["incomplete"] += 1
            continue
        counts["inconclusive"] += case["verdict"] == "inconclusive"
        if case["route"] == "stock":
            counts["stock"] += 1
        if case["route"] == "planner":
            groups = next(x["group_count"] for x in implementations
                          if x["case"] == case["case"] and x["selected"])
            counts["planner_split" if groups > 1 else "planner_whole"] += 1
    write_json_atomic(root / "counts.json", counts)
    lines = ["# Unified planner study", "", "The runtime limit is 1.05 times the fastest implementation "
             "overall, recomputed on fresh full-set validation. The historical stock comparison used "
             "a stock-only runtime limit.", "", "Counts can overlap when eligible stock deploys after an "
             "inconclusive energy comparison.", "", *[f"- {label.replace('_', ' ')} = {count}"
                                                      for label, count in counts.items()],
             "", "| Case | Route | Verdict | Cache | Reason |", "|---|---|---|---|---|"]
    lines.extend(f"| {x['case']} | {x['new_pick'] or '—'} | {x['verdict']} | {x['cache_hit'] or '—'} | "
                 f"{(x['reason'] or '—').replace('|', '/')} |" for x in cases)
    lines += ["", "Calibration cost brackets both measurement passes, including compilation, autotuning, "
              "correctness, warmup, profiling, pilots, and decision writing. It excludes model loading, "
              "initial export, and fresh-process deployment. Break-even uses the validation medians "
              "against the frozen eligible stock route, with no idle-energy subtraction.",
              "", "[Case results](cases.csv) · [Implementation readings](implementations.csv)"]
    (root / "README.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--case", action="append")
    parser.add_argument("--recover-validated", action="store_true",
                        help="Finish verification for a saved GPU decision after the study worker exited")
    parser.add_argument("--worker")
    parser.add_argument("--phase", choices=("A", "B"))
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--spawn-ns", type=int)
    args = parser.parse_args()
    args.published, args.output = args.published.resolve(), args.output.resolve()
    if (subprocess.check_output(["git", "-C", args.published, "rev-parse", "HEAD"], text=True).strip() != REV
            or subprocess.check_output(["git", "-C", args.published, "status", "--porcelain", "--", "src"])):
        raise RuntimeError("Expected clean published workload sources at 81ea1ee")
    if args.worker:
        worker(args)
        return

    known = set(key(row) for row in winners())
    if args.case and set(args.case) - known:
        parser.error("Unknown case")
    args.output.mkdir(parents=True, exist_ok=True)
    render(args.output)
    for row in winners():
        case = key(row)
        if args.case and case not in args.case:
            continue
        base = args.output / case
        attempts = sorted(base.glob("attempt-*"))
        last = attempts[-1] if attempts else None
        prior = last / "summary.json" if last else None
        if prior and prior.exists() and not (
            args.recover_validated and read_json(prior)["status"] == "incomplete"
            and (last / "A.json").exists() and read_json(last / "A.json")["status"] == "validated"
        ):
            continue
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
        resume = last and (last / "A.json").exists() and read_json(last / "A.json")["gpu_uuid"] == gpu
        if args.recover_validated and not resume:
            raise RuntimeError("Recovery requires the saved decision on its original physical GPU")
        directory = last if resume else base / f"attempt-{len(attempts)+1:03}"
        directory.mkdir(parents=True, exist_ok=bool(resume))
        print(f"Starting {case} in {directory}", flush=True)

        def launch(phase):
            path = directory / f"{phase}.json"
            if not path.exists():
                compiler = directory / "compiler-cache"
                env = {**os.environ, "TORCHINDUCTOR_CACHE_DIR": str(compiler),
                       "TRITON_CACHE_DIR": str(compiler / "triton"), "TORCHINDUCTOR_FX_GRAPH_CACHE": "1"}
                command = [sys.executable, "-u", str(Path(__file__).resolve()), "--published", str(args.published),
                           "--output", str(args.output), "--worker", case, "--phase", phase,
                           "--directory", str(directory), "--spawn-ns"]
                with path.with_suffix(".log").open("a") as log:
                    subprocess.run(command + [str(perf_counter_ns())], stdout=log, stderr=subprocess.STDOUT,
                                   env=env, check=True)
            return read_json(path)

        summary = {}
        try:
            a = summary["A"] = launch("A")
            if case == "vit_layer/b1":
                preview(directory, a.get("calibration") or {})
            summary["status"] = a["status"]
            summary["reason"] = a.get("reason")
            if a["status"] == "validated":
                b = summary["B"] = launch("B")
                if (a["pid"] == b["pid"] or a["decision_key"] != b["decision_key"]
                        or a["cache_status"] != "miss" or b.get("cache_status") != "hit"):
                    raise RuntimeError("Process B did not reuse Process A's decision")
        except (subprocess.CalledProcessError, RuntimeError, OSError) as error:
            summary.update(status="incomplete", reason=str(error))
        if args.recover_validated and prior.exists():
            write_json_atomic(directory / "pre-recovery-summary.json", read_json(prior))
        write_json_atomic(directory / "summary.json", summary)
        render(args.output)
        print(f"{case}: {summary['status']}", flush=True)


if __name__ == "__main__":
    main()
