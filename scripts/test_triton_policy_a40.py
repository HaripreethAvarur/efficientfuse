"""Measure the saved cut with the original and relaxed backend lists."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import inspect
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from audit_triton_policy import KEYS, effective, read, restrictions
from compare_published_a40 import REV, ROOT, checkpoint_loaders, tensor_hash
from compare_torch_compile import MODES, prepare_stock, stock_id, write_csv


def paired(values):
    values = sorted(values)
    return {
        "median_pct": median(values) if values else None,
        "interval_pct": [values[1], values[-2]] if len(values) == 10 else None,
        "positive_rounds": sum(v > 0 for v in values),
        "pairs": len(values),
    }


def run_case(item, published, output):
    import torch

    sys.path.insert(0, str(ROOT / "experiments"))
    from qwen25_mlp_screen import measure, medians, values, write_json
    from efficientfuse.compiler.inductor import CompilerConfig, compile_partition
    from efficientfuse.execution.prepare import prepare_execution
    from efficientfuse.graph.capture import capture_graph
    from efficientfuse.measurement.correctness import check_correctness
    from efficientfuse.measurement.energy import NvmlEnergyMeter
    from efficientfuse.measurement.environment import environment_report
    from efficientfuse.measurement.runner import MeasurementConfig
    from efficientfuse.partition.build import build_partition
    from efficientfuse.partition.enumerate import PartitionSpec
    from efficientfuse.workloads.inputs import make_inputs
    from efficientfuse.workloads.registry import get_definition, get_workload, get_workload_spec

    sources = [Path(inspect.getfile(fn)).resolve() for fn in (get_workload, compile_partition)]
    if not all(p.is_relative_to(published / "src") for p in sources):
        raise RuntimeError(f"Unexpected Python sources: {sources}")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA A40":
        raise RuntimeError("Expected one visible NVIDIA A40")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    device = "cuda:0"
    env = environment_report(device, exclusive_gpu=True)
    write_json(output / "environment.json", env)
    previous = read(Path(item["attempt"]) / "manifest.json")
    raw = read(published / "results" / item["case"] / "raw" / "initial.json")
    spec_saved = raw["metadata"]["workload"]
    name, case = item["case"].split("/")
    spec = replace(get_workload_spec(name, case, seed=spec_saved["seed"]),
                   rtol=spec_saved["rtol"], atol=spec_saved["atol"])
    if spec.to_dict() != spec_saved:
        raise RuntimeError("Saved input specification does not match")
    checkpoint = checkpoint_loaders()
    workload = get_workload(name, case, device=device)
    inputs = make_inputs(spec, device=device)
    if checkpoint != previous["checkpoint"] or tensor_hash(workload.state_dict()) != previous["weights_sha256"]:
        raise RuntimeError("Checkpoint identity or weight bytes differ from stock benchmark")
    if tensor_hash(inputs) != previous["inputs_sha256"]:
        raise RuntimeError("Input bytes differ from stock benchmark")
    graph = capture_graph(workload, inputs, stages=get_definition(name).stages)
    config = replace(MeasurementConfig(**raw["config"]), rounds=10, seed=71)
    write_json(output / "manifest.json", {"case": item, "sources": [str(p) for p in sources],
                                          "checkpoint": checkpoint, "input_spec": spec_saved,
                                          "weights_sha256": previous["weights_sha256"],
                                          "inputs_sha256": previous["inputs_sha256"]})
    records, executors, differences = {}, {}, {}
    original = CompilerConfig(gemm_backend=item["policy"])

    class Relaxed(CompilerConfig):
        def group_options(self, base, module):
            options = super().group_options(base, module)
            return {k: "ATEN,TRITON" if k in KEYS and v == "TRITON" else v
                    for k, v in options.items()}

    relaxed = Relaxed(gemm_backend=item["policy"])
    compiler_mode_options = set(torch._inductor.list_options())
    with ExitStack() as cleanup:
        meter = NvmlEnergyMeter.open(torch.device(device), exclusive_gpu=True)
        cleanup.callback(meter.close)
        reason = meter.qualification_reason(meter.snapshot()) if meter.available else meter.reason
        if not meter.available or reason:
            raise RuntimeError(f"GPU energy preflight: {reason}")
        for plan_name, original_id, relaxed_id in (("whole", "A", "C"), ("split", "B", "D")):
            plan = item[plan_name]
            p = plan["partition"]
            if graph.description.fingerprint != p["graph_fingerprint"]:
                raise RuntimeError("Graph fingerprint differs from the published plan")
            built = build_partition(graph, PartitionSpec(p["graph_fingerprint"], tuple(p["cuts"]),
                                                         tuple(tuple(g) for g in p["groups"])))
            base = original.options(compiler_mode_options)
            before = [original.group_options(base, g.module) for g in built.groups]
            after = [relaxed.group_options(base, g.module) for g in built.groups]
            if before != plan["options"]:
                raise RuntimeError(f"Original options differ from saved records for {plan_name}: {before}")
            missing = set().union(*(set(options) for options in after)) - compiler_mode_options
            if missing:
                raise RuntimeError(f"Installed compiler lacks exact options: {sorted(missing)}")
            differences[plan_name] = [
                {"group": g, "changes": {k: [a[k], b[k]] for k in a if a[k] != b[k]}}
                for g, a, b in zip(plan["groups"], before, after)
            ]
            print(f"{plan_name} effective option differences: {differences[plan_name]}", flush=True)
            write_json(output / "option_differences.json", differences)
            for cid, policy, expected in ((original_id, original, before), (relaxed_id, relaxed, after)):
                if cid == relaxed_id and before == after:
                    # ResNet split has no forced settings. It is exactly the B implementation.
                    records[cid] = {**records[original_id], "identical_to": original_id}
                    continue
                prep = prepare_execution(
                    built, inputs, mode=item["mode"], reference=workload, config=policy,
                    warmup_iterations=config.warmup_iterations, rtol=spec.rtol, atol=spec.atol,
                    trace_path=output / f"{cid}_trace.json", input_refresh=previous["input_refresh"],
                )
                cleanup.callback(prep.close)
                records[cid] = prep.record.to_dict()
                if prep.executor is not None:
                    if effective(records[cid]["compilation"]) != expected:
                        raise RuntimeError(f"{cid} actual passed options differ from expected")
                    executors[cid] = prep.executor
                write_json(output / "candidates.json", records)
                print(f"{cid}: {records[cid]['status']} {records[cid].get('reason') or ''}", flush=True)

        for mode in MODES:
            cid = stock_id(mode)
            if cid not in {item["fastest_stock"], item["energy_stock"]}:
                continue
            trace = output / cid
            trace.mkdir()
            prep = prepare_stock(workload, inputs, mode, graph.description.fingerprint, trace,
                                 config.warmup_iterations, stock_api=True, reset_compiler=False)
            cleanup.callback(prep.close)
            record = records[cid] = prep.record.to_dict()
            if prep.executor is not None:
                record["correctness"] = check_correctness(prep.executor, workload, inputs,
                                                         rtol=spec.rtol, atol=spec.atol)
                if record["correctness"]["status"] == "passed":
                    executors[cid] = prep.executor
                else:
                    record.update(status="failed", reason=str(record["correctness"]))
            write_json(output / "candidates.json", records)
        labels = {k: k for k, r in records.items() if "identical_to" not in r}
        graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        report = measure(output / "paired.json", labels, executors, records, inputs, meter, config)
        late_graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"] - graphs
        d = records["D"].get("identical_to", "D")
        fastest, stock = item["fastest_stock"], item["energy_stock"]
        energy = {k: values(report, k, "energy") for k in labels}
        metrics = medians(report)

        def savings(target, ref):
            return {i: 100 * (1 - energy[target][i] / energy[ref][i])
                    for i in energy[target].keys() & energy[ref].keys()}

        def contrast(target, ref, speed, *, runtime_limit=None):
            result = paired(savings(target, ref).values())
            a, b = metrics[target], metrics[speed]
            gap = (100 * (a["runtime_us"] / b["runtime_us"] - 1)
                   if a["timing_rounds"] == b["timing_rounds"] == 10 else None)
            interval = result["interval_pct"]
            outcome = ("incomplete" if gap is None or interval is None or late_graphs
                       else "no" if (runtime_limit is not None and gap > runtime_limit) or interval[1] < 0
                       else "yes" if interval[0] > 0 else "inconclusive")
            return {**result, "runtime_gap_pct": gap, "outcome": outcome}

        original_saving, relaxed_saving = savings("B", "A"), savings(d, "C")
        delta = paired(relaxed_saving[i] - original_saving[i]
                       for i in original_saving.keys() & relaxed_saving.keys())
        comparisons = {"B_vs_stock": contrast("B", stock, fastest, runtime_limit=5),
                       "D_vs_stock": contrast(d, stock, fastest, runtime_limit=5),
                       "B_vs_A": contrast("B", "A", "A"), "D_vs_C": contrast(d, "C", "C"),
                       "relaxed_minus_original_pp": delta}
        write_json(output / "summary.json", {
            "comparisons": comparisons, "medians": metrics, "late_dynamo_graphs": late_graphs,
            "complete": not late_graphs and all(m["timing_rounds"] == m["energy_rounds"] == 10
                                                for m in metrics.values()),
            "interval_method": "Paired median sign interval, 97.85% exact coverage for ten pairs",
        })
        print(comparisons, flush=True)


def render(output, rows):
    verdicts = []
    for row in rows:
        key = row["case"]
        summaries = sorted((output / key).glob("attempt-*/summary.json"))
        affected = any(restrictions(row[p]) not in ("none", "unknown") for p in ("whole", "split"))
        summary = read(summaries[-1]) if summaries else {}
        contrasts = summary.get("comparisons", {})
        result = {"case": key, "status": ("complete" if summary.get("complete") else "pending/incomplete")
                  if affected else "Triton-only policy did not explain this win"}
        for name in ("B_vs_stock", "D_vs_stock", "B_vs_A", "D_vs_C", "relaxed_minus_original_pp"):
            c = contrasts.get(name, {})
            for field in ("outcome", "runtime_gap_pct", "median_pct", "interval_pct", "positive_rounds"):
                result[f"{name}_{field}"] = c.get(field)
        verdicts.append(result)
    write_csv(output / "verdicts.csv", verdicts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--worker")
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    published, output = args.published.resolve(), args.output.resolve()
    if subprocess.check_output(["git", "-C", published, "rev-parse", "HEAD"], text=True).strip() != REV:
        raise RuntimeError("Expected published checkout at 81ea1ee")
    sys.path.insert(0, str(published / "src"))
    rows = read(output / "audit.json")
    if args.worker:
        run_case(next(r for r in rows if r["case"] == args.worker), published, Path.cwd())
        return
    render(output, rows)
    if args.render_only:
        return
    # Start with the smallest relevant workload to get one complete result before allocation expiry.
    rows.sort(key=lambda r: r["case"] != "gpt2_mlp/decode_b32")
    for row in rows:
        key = row["case"]
        if args.case and key not in args.case:
            continue
        if not any(restrictions(row[p]) not in ("none", "unknown") for p in ("whole", "split")):
            continue
        base = output / key
        base.mkdir(parents=True, exist_ok=True)
        attempts = sorted(base.glob("attempt-*"))
        if any((a / "summary.json").exists() and read(a / "summary.json")["complete"] for a in attempts):
            continue
        directory = base / f"attempt-{len(attempts) + 1:03}"
        directory.mkdir()
        print(f"Starting {key} in {directory}", flush=True)
        # Keep stdout visible and save it in the per-attempt log.
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--published", str(published),
                   "--output", str(output), "--worker", key]
        with subprocess.Popen(command, cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True) as worker, (directory / "worker.log").open("w") as log:
            for line in worker.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if worker.wait():
                print(f"{key} incomplete; see {directory / 'worker.log'}", flush=True)
        render(output, read(output / "audit.json"))


if __name__ == "__main__":
    main()
