"""Apply the public prepare API to the published stock-comparison winners."""
import argparse
from collections import Counter
import csv
import importlib.util
from dataclasses import replace
import json
import os
from pathlib import Path
from random import Random
from statistics import median
import subprocess
import sys
from time import perf_counter, perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from compare_published_a40 import REV, ROOT, PINS, checkpoint_loaders, tensor_hash
from compare_torch_compile import read_json, write_csv
from test_triton_policy_a40 import paired

BUNDLE = ROOT / "results/planner_vs_torch_compile_winners/winners.csv"
ORIGINAL = ROOT / "results/experiments/published-vs-stock-81ea1ee-a40"
BACKEND_LISTS = {"max_autotune_gemm_backends", "max_autotune_conv_backends"}
ROUNDS = 3  # The planner requires at least three GPU windows per pass.
DEVICE = "cuda:0"


def winners():
    with BUNDLE.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 13 or len({key(r) for r in rows}) != 13:
        raise ValueError("Expected the 13 distinct cases in the results bundle")
    return sorted(rows, key=lambda r: key(r) != "vit_layer/b1")


def key(row):
    return f'{row["workload"]}/{row["case"]}'


def save(path, data):
    from efficientfuse.planner.cache import write_json_atomic
    write_json_atomic(path, data)


def options(compilation):
    return [g.get("options", compilation["options"]) for g in compilation["groups"]]


def current_policy_options(archived_options, policy):
    """Translate old fuse_epilogue lists for comparison with fresh compiler options."""
    if policy != "fuse_epilogue":
        return archived_options
    return [
        {key: "ATEN,TRITON" if key in BACKEND_LISTS and value == "TRITON" else value
         for key, value in group.items()}
        for group in archived_options
    ]


def preflight(context, row, historical, directory):
    import torch
    from efficientfuse.compiler.inductor import CompilerConfig
    from efficientfuse.partition.build import build_partition

    saved = historical["metadata"]
    graph = context.captured.description
    stages = [stage.to_dict() for stage in graph.stages]
    expected_graph = saved["planner_identity"]["graph"]
    if (graph.fingerprint != saved["graph_fingerprint"] or stages != expected_graph["stages"]
            or context.spec.to_dict() != saved["workload"]):
        raise RuntimeError("Public API graph, published stage bindings, or input signature differs")
    expected = {p["id"]: p for p in saved["partitions"]}
    actual = {c.partition.id: c.partition.to_dict() for c in context.candidates}
    if actual != expected or {c.id for c in context.candidates} != {
        cid for cid in historical["candidates"] if cid != "eager_launch"
    }:
        raise RuntimeError("Public API candidate set differs from published candidate set")

    policy = context.config.gemm_backend
    config = CompilerConfig(gemm_backend=policy)
    base = config.options(torch._inductor.list_options())
    groups = {}
    for candidate in context.candidates:
        part = candidate.partition
        if part.id in groups:
            continue
        built = build_partition(context.captured, part)
        effective = [config.group_options(base, group.module) for group in built.groups]
        history = [prep["compilation"] for mode in ("launch", "graph")
                   for prep in historical["candidates"][f"{part.id}_{mode}"]["preparations"]
                   if prep.get("compilation") and all(g["status"] == "compiled" for g in prep["compilation"]["groups"])]
        original = options(history[0]) if history else None
        wanted = current_policy_options(original, policy) if original is not None else None
        groups[part.id] = {"nodes": part.groups, "published_options": original,
                           "expected_options": wanted, "actual_options": effective}
    result = {"case": key(row), "compiler_policy": policy,
              "input_spec": context.spec.to_dict(), "stages": stages,
              "candidate_ids": [c.id for c in context.candidates],
              "calibration_rounds_per_pass": context.config.rounds, "partitions": groups}
    save(directory / "preflight.json", result)
    if any(g["expected_options"] != g["actual_options"] for g in groups.values()):
        raise RuntimeError("Expected group compiler options differ or are unavailable; see preflight.json")
    headline = read_json(ROOT / row["source_run"] / "candidates.json")
    historical_pick = expected[row["published_candidate_id"].rsplit("_", 1)[0]]
    headline_options = options(headline[row["planner_candidate_id"]]["compilation"])
    if groups[historical_pick["id"]]["actual_options"] != current_policy_options(headline_options, policy):
        raise RuntimeError("Fresh group options differ from the published pick under the current policy")
    print(f"Verified published graph, stages, {len(context.candidates)} candidates and group options for {key(row)}",
          flush=True)


def load_case(row, published):
    from efficientfuse.workloads.inputs import make_inputs
    from efficientfuse.workloads.registry import get_workload, get_workload_spec

    raw = published / "results" / key(row) / "raw" / "initial.json"
    historical = read_json(raw)
    manifest = read_json(ORIGINAL / key(row) / "attempt-001/manifest.json")
    checkpoint = manifest["checkpoint"]
    if checkpoint.get("revision"):
        PINS[checkpoint["model_id"]] = checkpoint["revision"]
    loaded = checkpoint_loaders()
    spec_saved = historical["metadata"]["workload"]
    spec = replace(get_workload_spec(row["workload"], row["case"], seed=spec_saved["seed"]),
                   rtol=spec_saved["rtol"], atol=spec_saved["atol"])
    if spec.to_dict() != spec_saved:
        raise RuntimeError("Published input specification differs")
    model = get_workload(row["workload"], row["case"], device=DEVICE).eval()
    inputs = make_inputs(spec, device=DEVICE)
    if (loaded != checkpoint or tensor_hash(model.state_dict()) != manifest["weights_sha256"]
            or tensor_hash(inputs) != manifest["inputs_sha256"]):
        raise RuntimeError("Checkpoint, weight bytes or example input differs from published comparison")
    return model, inputs, spec, historical, manifest


def check(executor, model, inputs, spec):
    import torch
    from efficientfuse.measurement.correctness import check_correctness

    result = check_correctness(executor, model, inputs, rtol=spec.rtol, atol=spec.atol)
    other = {name: value.neg().add(.25) if value.is_floating_point() else value.add(1)
             for name, value in inputs.items()}
    batches = (inputs, other)
    with torch.inference_mode():
        eager = [model(**batch).clone() for batch in batches]
        freshness = []
        for i, batch in enumerate(batches):
            output = executor.run(batch)
            matching = (output.float() - eager[i].float()).norm().item()
            wrong = (output.float() - eager[1-i].float()).norm().item()
            if matching >= wrong:
                raise RuntimeError(f"Output did not follow changed inputs: matching={matching}, other={wrong}")
            freshness.append({"matching_l2": matching, "other_l2": wrong})
    return {**result, "freshness": freshness}


def worker(row, published, directory, phase, implementation, result_path, spawn_ns):
    from contextlib import ExitStack

    import torch
    import efficientfuse.api as api
    from efficientfuse import PreparationError, prepare
    from efficientfuse.execution.buffers import synchronize
    from efficientfuse.measurement.baseline import EagerExecutor
    from efficientfuse.measurement.energy import NvmlEnergyMeter, measure_energy
    from efficientfuse.measurement.runner import MeasurementConfig
    from efficientfuse.measurement.timing import calibrate_iterations, measure_timing
    from efficientfuse import workloads
    from efficientfuse.workloads import catalog, registry

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA A40":
        raise RuntimeError("Expected one visible NVIDIA A40")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    catalog_path = published / "src/efficientfuse/workloads/catalog"
    with ExitStack() as close:
        close.enter_context(patch.object(registry, "CATALOG", catalog_path))
        close.enter_context(patch.object(catalog, "__path__", [str(catalog_path)]))
        module_name = "efficientfuse.workloads.models"
        module_spec = importlib.util.spec_from_file_location(module_name, catalog_path.parent / "models.py")
        published_models = importlib.util.module_from_spec(module_spec)
        close.enter_context(patch.dict(sys.modules, {module_name: published_models}))
        close.enter_context(patch.object(workloads, "models", published_models, create=True))
        module_spec.loader.exec_module(published_models)
        meter = NvmlEnergyMeter.open(torch.device(DEVICE), exclusive_gpu=True)
        close.callback(meter.close)
        reason = meter.qualification_reason(meter.snapshot()) if meter.available else meter.reason
        if not meter.available or reason:
            raise RuntimeError(f"GPU preflight failed: {reason}")
        uuid = meter.identity["nvml_uuid"]
        if phase != "A" and uuid != read_json(directory / "A.json")["gpu_uuid"]:
            raise RuntimeError("Physical GPU differs from calibration")
        model, inputs, spec, historical, manifest = load_case(row, published)
        builds = []
        benchmark_calls = 0
        if implementation == "planner":
            old_context = api._context
            original_benchmark = api.calibrate_context

            def observe(*args, **kwargs):
                context = old_context(*args, **kwargs)
                if phase == "A":
                    preflight(context, row, historical, directory)
                original_prepare = context.prepare_candidate

                def count(cid, *args, **kwargs):
                    builds.append(cid)
                    return original_prepare(cid, *args, **kwargs)

                context.prepare_candidate = count
                return context

            def calibrate(*args, **kwargs):
                nonlocal benchmark_calls, calibration
                benchmark_calls += 1
                synchronize(torch.device(DEVICE))
                start, energy = perf_counter(), meter.read_mj()
                try:
                    return original_benchmark(*args, **kwargs)
                finally:
                    synchronize(torch.device(DEVICE))
                    calibration = {"seconds": perf_counter() - start,
                                   "gpu_energy_j": (meter.read_mj() - energy) / 1000}

            calibration = None
            try:
                with patch.object(api, "_context", observe), patch.object(api, "calibrate_context", calibrate):
                    deployed = prepare(
                        model, inputs, cache_dir=directory / "decisions", workload=row["workload"],
                        exclusive_gpu=True, search_budget=len(historical["metadata"]["partitions"]),
                        rounds=ROUNDS, seed=spec.seed, rtol=spec.rtol, atol=spec.atol,
                        gemm_backend=row["configured_policy"],
                        replay_input_refresh=manifest["input_refresh"],
                        calibrate_on_miss=phase == "A", progress=lambda line: print(line, flush=True),
                    )
            except PreparationError as error:
                save(result_path, {"status": error.status, "reason": error.reason, "pid": os.getpid(),
                                   "gpu_uuid": uuid, "calibration_cost": calibration,
                                   "evidence": error.evidence})
                print(f"{phase} {key(row)} {error}", flush=True)
                return
            close.enter_context(deployed)
            executor = SimpleNamespace(run=deployed.run, device=torch.device(DEVICE))
            cache = deployed.cache_status
            if phase != "A" and (cache != "hit" or builds != [deployed.selected_id] or benchmark_calls):
                raise RuntimeError("Fresh-process dispatch failed the one-build cache-hit contract")
            info = {"cache_status": cache, "decision_key": deployed.decision_key,
                    "selected_id": deployed.selected_id, "groups": deployed.selected_groups,
                    "execution_mode": deployed.execution_mode, "candidates_rebuilt": deployed.candidates_prepared,
                    "benchmark_calls": benchmark_calls, "candidate_preparation_calls": len(builds),
                    "calibration_cost": calibration, "calibration": deployed.calibration,
                    "compilation": deployed._acquired.prepared.record.compilation}
        else:
            class Stock(EagerExecutor):
                def run(self, inputs):
                    if implementation in ("reduce-overhead", "max-autotune"):
                        torch.compiler.cudagraph_mark_step_begin()
                    return super().run(inputs)

            executor = Stock(torch.compile(model, backend="inductor", mode=implementation), inputs)
            close.callback(executor.close)
            info = {"stock_mode": implementation, "compiler_options": torch._inductor.list_mode_options(mode=implementation)}

        executor.run(inputs)
        synchronize(executor.device)
        first_output = (perf_counter_ns() - spawn_ns) / 1e9
        correctness = check(executor, model, inputs, spec)
        result = {"status": "ok", "pid": os.getpid(), "gpu_uuid": uuid, "phase": phase,
                  "implementation": implementation, "first_output_seconds": first_output,
                  "correctness": correctness, **info}
        if phase == "measure":
            config = MeasurementConfig(rtol=spec.rtol, atol=spec.atol)
            for _ in range(config.warmup_iterations):
                executor.run(inputs)
            synchronize(executor.device)
            pilot = calibrate_iterations(executor, inputs, config.window_seconds,
                                         max_iterations=config.max_iterations)
            iterations = pilot["iterations"]
            if pilot["status"] != "ready":
                raise RuntimeError(f"Measurement pilot failed: {pilot['reason']}")
            count = torch._dynamo.utils.counters["stats"]["unique_graphs"]
            trials = {}
            for kind in ("timing", "energy"):
                trials[kind] = []
                for _ in range(3):
                    trial = (measure_timing(executor, inputs, iterations) if kind == "timing"
                             else measure_energy(executor, inputs, iterations, meter))
                    trials[kind].append(trial.to_dict())
                    if trial.status != "ok":
                        raise RuntimeError(f"{kind}: {trial.status} {trial.reason}")
                    if trial.elapsed_seconds >= config.window_seconds:
                        break
                    iterations = min(config.max_iterations, 2 * iterations)
                if trial.elapsed_seconds < config.window_seconds:
                    raise RuntimeError(f"{kind}: minimum window duration was not reached")
            if count != torch._dynamo.utils.counters["stats"]["unique_graphs"]:
                raise RuntimeError("Recompilation occurred during measurement")
            result.update(pilot=pilot, trials=trials,
                          compiler_cache_counters=dict(torch._dynamo.utils.counters["inductor"]))
        save(result_path, result)
        print(f"{phase} {key(row)} {implementation} PID {os.getpid()} complete", flush=True)


def run_case(row, published, root, directory):
    def launch(phase, implementation, label):
        file = directory / f"{label}.json"
        if file.exists():
            return read_json(file)
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--published", str(published),
                   "--output", str(root), "--worker", key(row), "--directory", str(directory),
                   "--phase", phase, "--implementation", implementation, "--label", label, "--spawn-ns"]
        with file.with_suffix(".log").open("a") as log:
            subprocess.run(command + [str(perf_counter_ns())], stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        return read_json(file)

    a = launch("A", "planner", "A")
    summary = {"case": key(row), "historical_pick": row["published_candidate_id"],
               "historical_grouping": row["grouping"], "A": a, "status": a["status"]}
    if a["status"] != "ok":
        return summary
    b = launch("B", "planner", "B")
    summary["B"] = b
    if b["status"] != "ok":
        return {**summary, "status": b["status"]}
    if (a["pid"] == b["pid"] or a["decision_key"] != b["decision_key"]
            or a["cache_status"] != "miss" or b["cache_status"] != "hit"):
        raise RuntimeError("Invalid two-process evidence")
    speed, energy = row["fastest_stock_mode"], row["best_eligible_stock_mode"]
    modes = list(dict.fromkeys((speed, energy)))
    for stock in modes:
        launch("warm", stock, f"warm-{stock}")

    rng = Random(173)
    planner_first = set(rng.sample(range(10), 5))
    schedule = []
    for rnd in range(10):
        order = [*modes, "planner"]
        rng.shuffle(order)
        order.remove("planner")
        order.insert(0 if rnd in planner_first else len(order), "planner")
        schedule.append(order)
    save(directory / "schedule.json", schedule)
    data = {mode: [] for mode in (*modes, "planner")}
    for rnd, order in enumerate(schedule, 1):
        for mode in order:
            trial = launch("measure", mode, f"round-{rnd:02}-{mode}")
            data[mode].append((
                trial["first_output_seconds"], trial["trials"]["timing"][-1]["seconds_per_execution"],
                trial["trials"]["energy"][-1]["energy_joules_per_execution"],
            ))
        print(f"{key(row)} comparison round {rnd}/10 saved", flush=True)
    medians = {mode: {"first_output_seconds": median(x[0] for x in values),
                      "runtime_us": 1e6 * median(x[1] for x in values),
                      "energy_mj": 1e3 * median(x[2] for x in values)} for mode, values in data.items()}
    savings = paired(100 * (1 - p[2] / s[2]) for p, s in zip(data["planner"], data[energy]))
    gap = 100 * (medians["planner"]["runtime_us"] / medians[speed]["runtime_us"] - 1)
    interval = savings["interval_pct"]
    verdict = "won" if gap <= 5 and interval[0] > 0 else "lost" if gap > 5 or interval[1] < 0 else "inconclusive"
    return {**summary, "status": "complete", "medians": medians, "stock_energy": energy, "stock_fastest": speed,
            "paired_saving": savings, "runtime_gap_pct": gap, "within_5_pct": gap <= 5, "verdict": verdict,
            "input_refresh": "Repeated calls use the same resident logits or activations within each window"}


def render(root, cases):
    rows = []
    for case in cases:
        base = root / key(case)
        summaries = sorted(base.glob("attempt-*/summary.json"))
        summary = read_json(summaries[-1]) if summaries else {}
        status = summary.get("status", "pending")
        a, b = summary.get("A", {}), summary.get("B", {})
        if not summaries:
            attempts = sorted(base.glob("attempt-*"))
            if attempts:
                attempt = attempts[-1]
                status = "in progress"
                a = read_json(attempt / "A.json") if (attempt / "A.json").exists() else {}
                b = read_json(attempt / "B.json") if (attempt / "B.json").exists() else {}
        m = summary.get("medians", {})
        stock = m.get(case["best_eligible_stock_mode"], {})
        plan = m.get("planner", {})
        pair = summary.get("paired_saving", {})
        rows.append({
            "case": key(case), "source": case["workload_source"], "shape": case["input_shape"],
            "dtype": case["dtype"], "historical_pick": case["published_candidate_id"],
            "fresh_pick": a.get("selected_id"), "fresh_groups": json.dumps(a["groups"]) if "groups" in a else None,
            "decision_validated": bool(a.get("selected_id")), "cache_hit": b.get("cache_status") == "hit",
            "candidates_rebuilt": b.get("candidates_rebuilt"), "A_pid": a.get("pid"), "B_pid": b.get("pid"),
            "calibration_seconds": (a.get("calibration_cost") or {}).get("seconds"),
            "calibration_gpu_energy_j": (a.get("calibration_cost") or {}).get("gpu_energy_j"),
            "planner_first_output_s": plan.get("first_output_seconds"),
            "stock_first_output_s": stock.get("first_output_seconds"),
            "planner_runtime_us": plan.get("runtime_us"), "stock_runtime_us": stock.get("runtime_us"),
            "planner_energy_mj": plan.get("energy_mj"), "stock_energy_mj": stock.get("energy_mj"),
            "stock_energy_mode": case["best_eligible_stock_mode"], "stock_fastest_mode": case["fastest_stock_mode"],
            "within_5_pct": summary.get("within_5_pct"), "paired_saving_pct": pair.get("median_pct"),
            "paired_interval_pct": pair.get("interval_pct"), "lower_energy_rounds": pair.get("positive_rounds"),
            "verdict": summary.get("verdict", status), "status": status,
        })
    write_csv(root / "summary.csv", rows)
    save(root / "counts.json", {
        "cases": len(rows), "validated": sum(r["decision_validated"] for r in rows),
        "reused": sum(r["cache_hit"] for r in rows), "beat_stock": sum(r["verdict"] == "won" for r in rows),
        "statuses": dict(Counter(r["status"] for r in rows)),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--retry-errors", action="store_true",
                        help="Resume cases with execution errors, preserving earlier attempts")
    parser.add_argument("--worker")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--phase")
    parser.add_argument("--implementation")
    parser.add_argument("--label")
    parser.add_argument("--spawn-ns", type=int)
    args = parser.parse_args()
    root, published = args.output.resolve(), args.published.resolve()
    head = subprocess.check_output(["git", "-C", published, "rev-parse", "HEAD"], text=True).strip()
    if head != REV or subprocess.check_output(["git", "-C", published, "status", "--porcelain", "--", "src"]):
        raise RuntimeError("Expected clean published sources at 81ea1ee")
    cases = winners()
    known = {key(r): r for r in cases}
    if args.worker:
        directory = args.directory.resolve()
        compiler_cache = directory / "compiler-caches" / args.implementation
        os.environ.update(TORCHINDUCTOR_CACHE_DIR=str(compiler_cache),
                          TRITON_CACHE_DIR=str(compiler_cache / "triton"),
                          TORCHINDUCTOR_FX_GRAPH_CACHE="1")
        worker(known[args.worker], published, directory, args.phase, args.implementation,
               directory / f"{args.label}.json", args.spawn_ns)
        return
    root.mkdir(parents=True, exist_ok=True)
    if args.case and set(args.case) - known.keys():
        parser.error("Unknown case filter")
    render(root, cases)
    if args.render_only:
        return
    for row in cases:
        k = key(row)
        if args.case and k not in args.case:
            continue
        base = root / k
        base.mkdir(parents=True, exist_ok=True)
        attempts = sorted(base.glob("attempt-*"))
        previous = attempts[-1] / "summary.json" if attempts else None
        if previous and previous.exists():
            if not args.retry_errors or read_json(previous)["status"] != "error":
                continue
        # Resume partial comparison only when its saved calibration GPU still matches.
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                                      text=True).strip()
        resume = bool(attempts and not previous.exists() and (attempts[-1] / "A.json").exists()
                      and read_json(attempts[-1] / "A.json")["gpu_uuid"] == gpu)
        directory = attempts[-1] if resume else base / f"attempt-{len(attempts)+1:03}"
        directory.mkdir(exist_ok=resume)
        print(f"Starting {k} at {directory}", flush=True)
        try:
            summary = run_case(row, published, root, directory)
        except (RuntimeError, subprocess.CalledProcessError) as error:
            summary = {"case": k, "historical_pick": row["published_candidate_id"], "status": "error",
                       "reason": str(error)}
            for phase in ("A", "B"):
                if (directory / f"{phase}.json").exists():
                    summary[phase] = read_json(directory / f"{phase}.json")
        save(directory / "summary.json", summary)
        render(root, cases)
        print(f"Saved {k}: {summary['status']} ({summary.get('verdict', summary.get('reason', ''))})",
              flush=True)


if __name__ == "__main__":
    main()
