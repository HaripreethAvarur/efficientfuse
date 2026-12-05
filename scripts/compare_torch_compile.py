#!/usr/bin/env python3
"""Post-process completed planner runs and measure ONLY missing stock compiler baselines.

Examples (run from the repository root, after the planner has finished):
  python scripts/compare_torch_compile.py bert_layer --cases b8_s128 --exclusive-gpu
  python scripts/compare_torch_compile.py smollm2_mlp --exclusive-gpu
  python scripts/compare_torch_compile.py bert_layer --cases b8_s128 --analyze-only
  python scripts/compare_torch_compile.py bert_layer --cases b8_s128 --table-only

No existing planner files are overwritten. Each invocation gets its own directory beneath
results/<workload>/<case>/torch_compile_comparison/. Analysis-only needs no GPU or model downloads.
Outputs: comparison.csv/txt, all_variants.csv, energy_trends.csv, window_comparisons.csv,
stock_initial.json, stock_validation.json, selection_analysis.json, and a provenance manifest.
Historical planner windows and new stock windows are different sessions, NOT paired samples.
Within saved planner passes we report descriptive, round-blocked comparisons, not p-values.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter
import uuid

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))

MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")
PASSES = ("initial", "validation")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    from efficientfuse.planner.cache import write_json_atomic

    write_json_atomic(path, value)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stock_id(mode):
    if mode not in MODES:
        raise ValueError(f"Unsupported compilation mode: {mode}")
    return "stock_" + mode.replace("-", "_")


def load_planner(raw):
    from efficientfuse.records import load_report

    reports = {name: load_report(raw / f"{name}.json") for name in PASSES
               if (raw / f"{name}.json").exists()}
    if "initial" not in reports:
        raise ValueError("No saved initial planner measurement")
    for name, report in reports.items():
        if report["scope"] != "gpu" or not report["complete"]:
            raise ValueError(f"{name}: planner pass has not completed GPU measurement")
    # Reject mixed cases/runs instead of accidentally combining unrelated measurements.
    if "validation" in reports and reports["initial"]["metadata"] != reports["validation"]["metadata"]:
        raise ValueError("Planner passes have different metadata")
    if "validation" in reports and reports["initial"]["requested_ids"] != reports["validation"]["requested_ids"]:
        raise ValueError("Planner passes have different requested implementations")
    decision = read_json(raw / "decision.json")
    return reports, decision


def selection_info(reports, decision):
    from efficientfuse.planner.select import select_report, validate_repeat

    choices = {name: select_report(report) for name, report in reports.items()}
    repeat = (validate_repeat(reports["initial"], reports["validation"]) if "validation" in reports
              else {"status": "inconclusive", "reason": "No saved planner validation pass"})
    initial = choices["initial"].get("selected_id")
    fresh = choices.get("validation", {}).get("selected_id")
    return {
        "recorded_status": decision.get("status"),
        "rechecked_status": repeat["status"],
        "reason": repeat.get("reason"),
        "initial_selected_id": initial,
        "validation_selected_id": fresh,
        "initial_fastest_id": choices["initial"].get("fastest_id"),
        "validation_fastest_id": choices.get("validation", {}).get("fastest_id"),
        "same_winner": bool(initial and initial == fresh),
        "validated_selected_id": initial if repeat["status"] == "validated" else None,
        "selection_checks": choices,
        "inference": "descriptive measurements; no statistical significance or net tuning-energy claim",
    }


def observations(entry, kind):
    metric = "seconds_per_execution" if kind == "timing" else "energy_joules_per_execution"
    result = {}
    for trial in entry.get("trials", []):
        if trial.get("kind") != kind or trial.get("status") != "ok":
            continue
        value = trial.get(metric)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            continue
        result[trial["round_index"]] = trial
    return result


def metric_summary(entry, kind, rounds):
    trials = list(observations(entry, kind).values())
    metric = "seconds_per_execution" if kind == "timing" else "energy_joules_per_execution"
    values = [t[metric] for t in trials]
    scale = 1e6 if kind == "timing" else 1e3
    total_calls = sum(t["completed_iterations"] for t in trials)
    total = sum(t["elapsed_seconds"] if kind == "timing" else
                (t["energy_end_mj"] - t["energy_start_mj"]) / 1000 for t in trials)
    return {
        "windows": len(values),
        "complete": len(values) == rounds and set(observations(entry, kind)) == set(range(rounds)),
        "mean": statistics.mean(values) * scale if values else None,
        "median": statistics.median(values) * scale if values else None,
        "minimum": min(values) * scale if values else None,
        "maximum": max(values) * scale if values else None,
        "stdev": statistics.stdev(values) * scale if len(values) > 1 else None,
        "pooled_per_call": total / total_calls * scale if total_calls else None,
        "completed_calls": total_calls,
    }


def labels(report):
    from efficientfuse.report import describe

    return describe(report)


def variant_rows(planner, stock, selection):
    info = labels(planner["initial"])
    rows = []
    selected = {selection["initial_selected_id"], selection["validation_selected_id"]}
    for pass_name in PASSES:
        for source, report in (("saved_planner", planner.get(pass_name)), ("new_stock", stock.get(pass_name))):
            if report is None:
                continue
            for cid, entry in report["candidates"].items():
                d = info.get(cid, {})
                runtime = metric_summary(entry, "timing", report["config"]["rounds"])
                energy = metric_summary(entry, "energy", report["config"]["rounds"])
                observed = {(p.get("compilation") or {}).get("observed_execution")
                            for p in entry.get("preparations", [])} - {None}
                counts = {(p.get("profiling") or {}).get("kernel_launches_per_invocation")
                          for p in entry.get("preparations", [])} - {None}
                good = runtime["complete"] and energy["complete"]
                failures = sorted({t.get("reason") for t in entry.get("trials", [])
                                   if t.get("status") != "ok" and t.get("reason")})
                rows.append({
                    "pass": pass_name, "source": source, "id": cid,
                    "implementation": d.get("candidate", "torch.compile:" + cid.removeprefix("stock_").replace("_", "-")),
                    "category": d.get("category", "stock"),
                    "major": bool(source == "new_stock" or cid in selected
                                  or cid in (selection["initial_fastest_id"], selection["validation_fastest_id"])
                                  or d.get("category") in ("eager", "full", "separate")),
                    "initial_selected": cid == selection["initial_selected_id"],
                    "validation_selected": cid == selection["validation_selected_id"],
                    "validated_selected": cid == selection["validated_selected_id"],
                    "status": "complete" if good else "incomplete_or_failed",
                    "reason": "; ".join(failures),
                    "timing_windows": runtime["windows"], "energy_windows": energy["windows"],
                    "runtime_median_us": runtime["median"], "runtime_mean_us": runtime["mean"],
                    "runtime_min_us": runtime["minimum"], "runtime_max_us": runtime["maximum"],
                    "runtime_stdev_us": runtime["stdev"], "runtime_pooled_us": runtime["pooled_per_call"],
                    "energy_median_mJ": energy["median"], "energy_mean_mJ": energy["mean"],
                    "energy_min_mJ": energy["minimum"], "energy_max_mJ": energy["maximum"],
                    "energy_stdev_mJ": energy["stdev"], "energy_pooled_mJ": energy["pooled_per_call"],
                    "energy_completed_calls": energy["completed_calls"],
                    "reported_kernel_counts": ";".join(map(str, sorted(counts))),
                    "stock_observed_execution": ";".join(sorted(observed)),
                })
    return rows


def savings(target, reference):
    return 100 * (1 - target / reference) if target is not None and reference else None


def trend_rows(planner, stock, selection):
    """Freeze the initial selection; also show pass-selected plans as explicitly exploratory."""
    info = labels(planner["initial"])
    full = [cid for cid, d in info.items() if d["category"] == "full"]
    whole_reference = next((cid for cid in full if cid.endswith("_graph")), next(iter(full), None))
    trends, windows = [], []
    for pass_name in PASSES:
        if pass_name not in planner:
            continue
        report = planner[pass_name]
        targets = [("initial_selection", selection["initial_selected_id"])]
        pass_winner = selection[pass_name + "_selected_id"]
        if pass_winner != selection["initial_selected_id"]:
            targets.append(("pass_selection_exploratory", pass_winner))
        refs = [("saved_eager", "eager_launch", report),
                ("whole_region_reference", whole_reference, report),
                ("initial_fastest", selection["initial_fastest_id"], report)]
        for mode in MODES:
            refs.append(("stock:" + mode, stock_id(mode), stock.get(pass_name)))
        for basis, target_id in targets:
            target = report["candidates"].get(target_id)
            for reference_name, ref_id, ref_report in refs:
                ref = ref_report["candidates"].get(ref_id) if ref_report else None
                row = {
                    "pass": pass_name, "plan_basis": basis, "plan_id": target_id,
                    "reference": reference_name, "reference_id": ref_id,
                    "planner_status": selection["rechecked_status"],
                    "comparison": "same_pass_round_blocks" if ref_report is report else "cross_session_unpaired",
                    "status": "unavailable", "energy_saving_from_means_pct": None,
                    "energy_saving_from_medians_pct": None, "energy_saving_from_pooled_pct": None,
                    "runtime_change_median_pct": None, "within_5pct_of_reference": None,
                    "compared_rounds": None, "lower_energy_rounds": None,
                    "higher_energy_rounds": None, "equal_energy_rounds": None,
                    "round_saving_mean_pct": None, "round_saving_median_pct": None,
                    "consistent_lower_every_round": None,
                }
                if not target or not ref:
                    trends.append(row)
                    continue
                n, m = report["config"]["rounds"], ref_report["config"]["rounds"]
                a, b = metric_summary(target, "energy", n), metric_summary(ref, "energy", m)
                ta, tb = metric_summary(target, "timing", n), metric_summary(ref, "timing", m)
                complete = all(s["complete"] for s in (a, b, ta, tb))
                row["status"] = "measured" if complete else "incomplete"
                if complete:
                    row.update(
                        energy_saving_from_means_pct=savings(a["mean"], b["mean"]),
                        energy_saving_from_medians_pct=savings(a["median"], b["median"]),
                        energy_saving_from_pooled_pct=savings(a["pooled_per_call"], b["pooled_per_call"]),
                        runtime_change_median_pct=100 * (ta["median"] / tb["median"] - 1),
                        within_5pct_of_reference=ta["median"] <= 1.05 * tb["median"],
                    )
                if ref_report is report:
                    at, bt = observations(target, "energy"), observations(ref, "energy")
                    changes = []
                    for index in sorted(at.keys() & bt.keys()):
                        x, y = at[index], bt[index]
                        change = savings(x["energy_joules_per_execution"], y["energy_joules_per_execution"])
                        changes.append(change)
                        windows.append({
                            "pass": pass_name, "plan_basis": basis, "plan_id": target_id,
                            "reference_id": ref_id, "round": index + 1,
                            "plan_energy_mJ": x["energy_joules_per_execution"] * 1000,
                            "reference_energy_mJ": y["energy_joules_per_execution"] * 1000,
                            "energy_saved_pct": change,
                            "plan_order_index": x.get("order_index"),
                            "reference_order_index": y.get("order_index"),
                            "plan_start_temperature_c": x.get("environment_before", {}).get("temperature_c"),
                            "reference_start_temperature_c": y.get("environment_before", {}).get("temperature_c"),
                            "note": "different windows within the same randomized round; descriptive, not simultaneous",
                        })
                    if changes:
                        row.update(compared_rounds=len(changes), lower_energy_rounds=sum(v > 0 for v in changes),
                                   higher_energy_rounds=sum(v < 0 for v in changes), equal_energy_rounds=sum(v == 0 for v in changes),
                                   round_saving_mean_pct=statistics.mean(changes),
                                   round_saving_median_pct=statistics.median(changes),
                                   consistent_lower_every_round=bool(complete and all(v > 0 for v in changes)))
                trends.append(row)
    return trends, windows


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_readings(directory, rows, selection, manifest, *, phase="validation", statistic="median"):
    """One compact table; retain selection and cross-GPU context without extra columns."""
    available = {row["id"]: row for row in rows if row["pass"] == phase}
    ordered = [("eager_launch", "Eager PyTorch")]
    ordered.extend((row["id"], "Whole-region + replay" if row["id"].endswith("_graph")
                    else "Whole-region, ordinary")
                   for row in rows if row["pass"] == phase and row["category"] == "full")
    initial = selection["initial_selected_id"]
    fresh = selection["validation_selected_id"]
    if initial:
        row = available.get(initial, {})
        execution = "replay" if initial.endswith("_graph") else "ordinary"
        detail = str(row["category"]) + " + " + execution if row.get("category") else ""
        ordered.append((initial, "Planner initial choice" + (": " + detail if detail else "")))
    if fresh and fresh != initial:
        ordered.append((fresh, "Validation choice (exploratory)"))
    ordered.extend((stock_id(mode), "torch.compile: " + mode) for mode in MODES)
    seen, table = set(), []
    for cid, label in ordered:
        if cid in seen:
            continue
        seen.add(cid)
        row = available.get(cid)
        if cid == initial and not label.startswith("Planner initial choice"):
            label += " [planner initial choice]"
        good = bool(row and row["status"] == "complete")
        runtime = row.get(f"runtime_{statistic}_us") if good else None
        energy = row.get(f"energy_{statistic}_mJ") if good else None
        table.append([label, f"{runtime:.3f}" if runtime is not None else "unavailable",
                      f"{energy:.4f}" if energy is not None else "unavailable"])
    headers = ["Implementation", "Runtime (us/call)", "Energy (mJ/call)"]
    widths = [max(len(row[i]) for row in [headers, *table]) for i in range(3)]
    lines = [f"{manifest['workload']} / {manifest['case']} — {phase} {statistic}s; "
             f"planner: {selection['rechecked_status']}"]
    if manifest.get("direct_comparison_compatible") is False:
        lines.append("Cross-GPU/environment comparison: exploratory.")
    lines += ["", " | ".join(v.ljust(widths[i]) for i, v in enumerate(headers)),
              "-+-".join("-" * width for width in widths)]
    lines.extend(" | ".join(v.ljust(widths[i]) for i, v in enumerate(row)) for row in table)
    text = "\n".join(lines) + "\n"
    (directory / "readings.txt").write_text(text)
    return text


def render_tables(directory, planner, stock, decision, *, table_pass="validation", table_stat="median"):
    selection = selection_info(planner, decision)
    rows = variant_rows(planner, stock, selection)
    trends, windows = trend_rows(planner, stock, selection)
    manifest = read_json(directory / "manifest.json")
    rows = [{"workload": manifest["workload"], "case": manifest["case"], **r} for r in rows]
    trends = [{"workload": manifest["workload"], "case": manifest["case"], **r} for r in trends]
    windows = [{"workload": manifest["workload"], "case": manifest["case"], **r} for r in windows]
    compatibility = manifest.get("direct_comparison_compatible")
    for row in rows:
        row["stock_environment_matches_saved"] = compatibility if row["source"] == "new_stock" else None
    for row in trends:
        row["stock_environment_matches_saved"] = compatibility if row["reference"].startswith("stock:") else None
        if row["reference"].startswith("stock:") and compatibility is False and row["status"] == "measured":
            row["status"] = "cross_environment_exploratory"
    for filename, values in (("all_variants.csv", rows), ("comparison.csv", [r for r in rows if r["major"]]),
                             ("energy_trends.csv", trends), ("window_comparisons.csv", windows)):
        write_csv(directory / filename, values)
    write_json(directory / "selection_analysis.json", selection)
    def f(value):
        return "unavailable" if value is None else f"{value:.4f}"
    lines = [f"Workload: {manifest['workload']}  Case: {manifest['case']}",
             f"Planner: {selection['rechecked_status']}; {selection['reason']}",
             f"Initial selection: {selection['initial_selected_id']}",
             f"Validation selection: {selection['validation_selected_id']}",
             "", "Implementation | median time us | mean time us | median energy mJ | mean energy mJ | status"]
    if compatibility is False:
        lines.insert(0, "WARNING: stock and historical planner environments differ; stock comparisons are exploratory.")
    for phase in PASSES:
        lines.append("\n" + phase.upper())
        for row in rows:
            if row["major"] and row["pass"] == phase:
                lines.append(f"{row['implementation']} | {f(row['runtime_median_us'])} | "
                             f"{f(row['runtime_mean_us'])} | {f(row['energy_median_mJ'])} | "
                             f"{f(row['energy_mean_mJ'])} | {row['status']}")
    lines += ["", "Frozen initial selection: energy trend versus each reference"]
    for row in trends:
        if row["plan_basis"] != "initial_selection":
            continue
        wins = (f"{row['lower_energy_rounds']}/{row['compared_rounds']} rounds lower"
                if row["compared_rounds"] is not None else "different sessions; no paired-round count")
        lines.append(f"{row['pass']} vs {row['reference']}: median saving "
                     f"{f(row['energy_saving_from_medians_pct'])}%, mean saving "
                     f"{f(row['energy_saving_from_means_pct'])}%; {wins}; {row['status']}")
    lines += ["", "Positive energy saving = less energy. Negative = more energy.",
              "Mean/median aggregate savings differ from the mean/median of round-level percentages.",
              "Initial and validation passes stay separate. A changed pass winner is exploratory.",
              "Stock baselines are later sessions, not paired with historical planner windows.",
              "These trends do not establish statistical significance or account for tuning energy.",
              "See manifest.json for environment compatibility and historical checkpoint limitations."]
    text = "\n".join(lines) + "\n"
    (directory / "comparison.txt").write_text(text)
    print(text)
    print(f"Saved: {directory}", flush=True)
    return write_readings(directory, rows, selection, manifest,
                          phase=table_pass, statistic=table_stat)


def mode_evidence(executor, inputs, path):
    """Observe automatic replay, then let the unchanged shared profiler verify that mode."""
    from efficientfuse.compiler.inspect import profile_executor, summarize_kernel_trace

    executor.mode = "launch"
    evidence = profile_executor(executor, inputs, path)
    if evidence.graph_launch_api_events:
        executor.mode = "graph"
        evidence = summarize_kernel_trace(read_json(path), mode="graph", device_index=executor.device.index)
        evidence.trace_path = str(Path(path).resolve())
    return evidence


def prepare_stock(workload, inputs, mode, graph_fingerprint, path, warmup_iterations, *, allow_cpu=False, stock_api=False, reset_compiler=True):
    import torch
    import torch._inductor
    from efficientfuse.execution.buffers import synchronize
    from efficientfuse.execution.prepare import ExecutionRecord, PreparedExecution
    from efficientfuse.measurement.baseline import EagerExecutor

    class Executor(EagerExecutor):
        def run(self, values):
            if self.closed:
                raise RuntimeError("Executor is closed")
            if self.device.type == "cuda" and mode in ("reduce-overhead", "max-autotune"):
                torch.compiler.cudagraph_mark_step_begin()
            return super().run(values)

        def close(self):
            super().close()
            self.workload = None

    record = ExecutionRecord(stock_id(mode), graph_fingerprint, "automatic", 1)
    executor = None
    started = perf_counter()
    try:
        # The shared runner closes the previous executor before preparing the next one.
        # Reset only process-local compiler state here, never inside a measured call.
        # Different modes/models share Python code objects and otherwise exhaust Dynamo's
        # recompile limit. Keep filesystem caches and all stock mode settings unchanged.
        record.failure_stage = "compiler_reset"
        reset_started = perf_counter()
        if reset_compiler:
            torch.compiler.reset()
        record.setup_seconds["compiler_reset"] = perf_counter() - reset_started
        record.failure_stage = "compilation"
        if torch._dynamo.config.suppress_errors:
            raise RuntimeError("Disable torch._dynamo.config.suppress_errors")
        record.compilation = {
            "backend": "inductor", "mode": mode, "fullgraph": not stock_api, "dynamic": None if stock_api else False,
            "options": torch._inductor.list_mode_options(mode=mode),
            "torch_version": str(torch.__version__), "cuda_build": torch.version.cuda,
            "source": "original unsplit callable; no manual CUDA Graph capture or forced GEMM backend",
            "process_cache_reset_before_preparation": reset_compiler,
            "filesystem_compiler_cache": "preserved",
        }
        kwargs = {} if stock_api else {"fullgraph": True, "dynamic": False}
        fn = torch.compile(workload, backend="inductor", mode=mode, **kwargs)
        executor = Executor(fn, inputs, allow_cpu=allow_cpu)
        record.device = str(executor.device)
        for _ in range(warmup_iterations):
            executor.run(inputs)
        synchronize(executor.device)
        record.failure_stage = "profiling"
        if executor.device.type == "cuda":
            evidence = mode_evidence(executor, inputs, Path(path) / "stock_mode_probe.json")
            if evidence.replay_check != "passed":
                raise RuntimeError(evidence.reason or "Cannot observe stock execution policy")
            record.compilation.update(observed_execution="graph_or_mixed" if executor.mode == "graph" else "ordinary",
                                      initial_mode_probe=evidence.to_dict())
        else:
            record.compilation["observed_execution"] = "cpu_development"
        record.mode = executor.mode
        record.buffers = {**executor.contract.to_dict(),
                          "input_update": "resident caller tensors; compiler owns any internal copies",
                          "output": "borrowed until next call"}
        record.status, record.failure_stage = "prepared", None
        record.setup_seconds["compilation_warmup_and_probe"] = perf_counter() - started
        return PreparedExecution(record, executor)
    except Exception as error:
        record.status, record.reason = "failed", f"{type(error).__name__}: {error}"
        record.setup_seconds["total"] = perf_counter() - started
        if executor is not None:
            executor.close()
        return PreparedExecution(record)


def environment_differences(saved, current):
    from efficientfuse.planner.identity import stable_environment

    a, b = stable_environment(saved), stable_environment(current)
    return {key: {"planner": a.get(key), "stock": b.get(key)}
            for key in a.keys() | b.keys() if a.get(key) != b.get(key)}


def measure_stock(name, case, planner, directory, *, exclusive_gpu, allow_environment_mismatch):
    from dataclasses import replace
    import torch
    from efficientfuse.graph.capture import capture_graph
    from efficientfuse.measurement.energy import NvmlEnergyMeter
    from efficientfuse.measurement.environment import environment_report
    from efficientfuse.measurement.runner import MeasurementCandidate, MeasurementConfig, run_measurements
    from efficientfuse.planner.identity import implementation_fingerprint
    from efficientfuse.workloads.inputs import make_inputs
    from efficientfuse.workloads.registry import get_definition, get_workload, get_workload_spec

    original = planner["initial"]
    experiment = original["metadata"]["planner_identity"]["experiment"]
    device = experiment["device"]
    current = environment_report(device, exclusive_gpu=exclusive_gpu)
    if current.get("status") != "cuda_available" or current.get("energy", {}).get("reason"):
        raise RuntimeError(f"GPU energy environment is not qualified: {current}")
    differences = {phase: environment_differences(report["environment"], current)
                   for phase, report in planner.items()}
    manifest = read_json(directory / "manifest.json")
    manifest.update(current_environment=current, environment_differences=differences,
                    environment_override=allow_environment_mismatch,
                    direct_comparison_compatible=not any(differences.values()))
    write_json(directory / "manifest.json", manifest)
    if any(differences.values()) and not allow_environment_mismatch:
        raise RuntimeError("Environment differs from saved planner measurements; see manifest.json. "
                           "Use matching conditions, or --allow-environment-mismatch for a clearly flagged exploratory comparison.")
    expected_implementation = original["metadata"]["planner_identity"]["implementation"]
    if implementation_fingerprint() != expected_implementation:
        raise RuntimeError("Installed pipeline source differs from the saved run. Use the matching source revision; adding this script does not change src/.")
    source_spec = original["metadata"]["workload"]
    definition = get_definition(name)
    spec = replace(get_workload_spec(name, case, seed=source_spec["seed"]),
                   rtol=source_spec["rtol"], atol=source_spec["atol"])
    if spec.to_dict() != source_spec:
        raise RuntimeError("Current catalog input specification differs from the saved case")
    inputs = make_inputs(spec, device=device)
    workload = get_workload(name, case, device=device)
    captured = capture_graph(workload, inputs, stages=definition.stages)
    if captured.description.fingerprint != original["metadata"]["graph_fingerprint"]:
        raise RuntimeError("Exported graph or configured stages differ from the saved case")
    state_hash = hashlib.sha256()
    for key, value in sorted(workload.state_dict().items()):
        state_hash.update(key.encode())
        state_hash.update(str((tuple(value.shape), value.dtype)).encode())
        state_hash.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    manifest.update(current_weights_sha256=state_hash.hexdigest(),
                    input_spec=spec.to_dict(), graph_fingerprint=captured.description.fingerprint)
    write_json(directory / "manifest.json", manifest)
    candidates = tuple(MeasurementCandidate(
        stock_id(mode),
        lambda path, mode=mode: prepare_stock(workload, inputs, mode,
            captured.description.fingerprint, path, experiment["warmup_iterations"]),
        role="external_baseline", metadata={"compile_mode": mode},
    ) for mode in MODES)
    meter = NvmlEnergyMeter.open(torch.device(device), exclusive_gpu=exclusive_gpu)
    reports = {}
    try:
        if not meter.available:
            raise RuntimeError(meter.reason)
        for phase in PASSES:
            now = environment_report(device, exclusive_gpu=exclusive_gpu)
            if environment_differences(current, now):
                raise RuntimeError("Environment changed during stock measurement")
            config = MeasurementConfig(**original["config"])
            config = replace(config, seed=planner.get(phase, {}).get("config", {}).get(
                "seed", original["config"]["seed"] + int(phase == "validation")))
            print(f"Measuring ONLY stock modes: {name} {case} {phase}", flush=True)
            reports[phase] = run_measurements(
                candidates, inputs, workload, config=config,
                metadata={"workload": spec.to_dict(), "source": "follow-up stock compiler baselines",
                          "graph_fingerprint": captured.description.fingerprint,
                          "planner_source_sha256": manifest["planner_source_sha256"],
                          "current_weights_sha256": state_hash.hexdigest(), "modes": MODES},
                environment=now, energy_meter=meter,
                output_path=directory / f"stock_{phase}.json", progress=print,
            )
    finally:
        meter.close()
    return reports


def process_case(name, case, args):
    from efficientfuse.records import load_report

    case_dir = args.results_dir / name / case
    parent = case_dir / "torch_compile_comparison"
    existing = args.comparison_dir
    if args.table_only and existing is None:
        pointer = parent / "latest.txt"
        if not pointer.exists():
            raise ValueError("No existing comparison found; run the baseline measurement first")
        existing = Path(pointer.read_text().strip())
    if args.analyze_only and existing:
        directory = existing.resolve()
        parent = directory.parent
        manifest = read_json(directory / "manifest.json")
        if manifest["workload"] != name or manifest["case"] != case:
            raise ValueError("Comparison directory belongs to a different workload/case")
        planner, decision = load_planner(directory / "planner_snapshot")
    else:
        planner, decision = load_planner(case_dir / "raw")
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        directory = parent / run_id
        snapshot = directory / "planner_snapshot"
        snapshot.mkdir(parents=True)
        hashes = {}
        for filename in ("initial.json", "validation.json", "decision.json"):
            source = case_dir / "raw" / filename
            if not source.exists() and filename == "validation.json":
                continue
            content = source.read_bytes()
            (snapshot / filename).write_bytes(content)
            hashes[filename] = hashlib.sha256(content).hexdigest()
        # Analyze the frozen snapshots, ensuring the planner did not publish new files mid-read.
        frozen, frozen_decision = load_planner(snapshot)
        if frozen != planner or frozen_decision != decision:
            raise RuntimeError("Planner files changed while being read; wait until its run finishes")
        manifest = {
            "workload": name, "case": case, "created_utc": datetime.now(timezone.utc).isoformat(),
            "script_sha256": digest(__file__), "planner_source_sha256": hashes,
            "analyze_only": args.analyze_only,
            "sessions": "historical planner and later stock measurements; not interleaved",
            "historical_checkpoint_limitation": "Planner v10 does not store checkpoint revision or weight bytes hash. Graph/spec/source checks cannot prove identical historical weight values. Current stock weights are hashed.",
            "statistical_limit": "Round trends are descriptive; no independence, confidence interval, or significance claim.",
            "compiler_isolation": "fresh Python worker per workload/case; process compiler cache reset before each preparation, outside measurement windows; filesystem caches preserved",
        }
        write_json(directory / "manifest.json", manifest)
    if args.table_only:
        stock = {phase: load_report(directory / f"stock_{phase}.json") for phase in PASSES
                 if (directory / f"stock_{phase}.json").exists()}
        selected = selection_info(planner, decision)
        text = write_readings(directory, variant_rows(planner, stock, selected), selected,
                              read_json(directory / "manifest.json"),
                              phase=args.table_pass, statistic=args.table_stat)
        (case_dir / "readings.txt").write_text(text)
        print(text)
        print(f"Table: {case_dir / 'readings.txt'}")
        return
    stock = {}
    try:
        if args.analyze_only:
            for phase in PASSES:
                path = directory / f"stock_{phase}.json"
                if path.exists():
                    stock[phase] = load_report(path)
        else:
            stock = measure_stock(name, case, planner, directory, exclusive_gpu=args.exclusive_gpu,
                                  allow_environment_mismatch=args.allow_environment_mismatch)
    finally:
        # Preserve tables even when a mode/preflight/session fails; never imply missing readings exist.
        for phase in PASSES:
            path = directory / f"stock_{phase}.json"
            if path.exists():
                stock[phase] = load_report(path)
        text = render_tables(directory, planner, stock, decision,
                             table_pass=args.table_pass, table_stat=args.table_stat)
        (case_dir / "readings.txt").write_text(text)
    (parent / "latest.txt").write_text(str(directory.resolve()) + "\n")
    if not args.analyze_only:
        incomplete = any(not all(metric_summary(e, kind, r["config"]["rounds"])["complete"]
                                    for e in r["candidates"].values() for kind in ("timing", "energy"))
                         for r in stock.values()) or len(stock) != 2
        if incomplete:
            for phase, report in stock.items():
                for cid, entry in report["candidates"].items():
                    bad = next((t for t in entry["trials"] if t["status"] != "ok"), None)
                    if bad:
                        print(f"{phase} {cid}: {bad.get('reason', 'incomplete')}"[:1000], file=sys.stderr)
            raise RuntimeError(f"Some stock modes failed or are incomplete; retained evidence in {directory}")


def worker_command(name, case, args):
    """Explicit arguments: workers cannot recursively dispatch more workers."""
    command = [sys.executable, str(Path(__file__).resolve()), name, "--cases", case,
               "--results-dir", str(args.results_dir), "--table-pass", args.table_pass,
               "--table-stat", args.table_stat, "--_worker", "--exclusive-gpu"]
    if args.allow_environment_mismatch:
        command.append("--allow-environment-mismatch")
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("workloads", nargs="+", help="specific workload names, e.g. bert_layer")
    parser.add_argument("--cases", nargs="+", help="specific cases; default: existing case directories")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--exclusive-gpu", action="store_true", help="assert a whole physical GPU reservation")
    parser.add_argument("--analyze-only", action="store_true", help="read raw evidence without GPU work")
    parser.add_argument("--table-only", action="store_true",
                        help="write just readings.txt from the latest saved comparison; no GPU work")
    parser.add_argument("--table-pass", choices=PASSES, default="validation",
                        help="pass used for readings.txt (default: validation)")
    parser.add_argument("--table-stat", choices=("median", "mean"), default="median",
                        help="statistic used for readings.txt (default: median)")
    parser.add_argument("--comparison-dir", type=Path, help="analyze an existing follow-up run; requires one workload/case")
    parser.add_argument("--allow-environment-mismatch", action="store_true", help="allow a flagged cross-environment comparison; never overrides graph/spec/source checks")
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.table_only:
        args.analyze_only = True
    args.results_dir = args.results_dir.resolve()
    if not args.analyze_only and not args.exclusive_gpu:
        parser.error("GPU measurement requires --exclusive-gpu; finish other GPU experiments first")
    if args.comparison_dir and (not args.analyze_only or len(args.workloads) != 1 or not args.cases or len(args.cases) != 1):
        parser.error("--comparison-dir requires --analyze-only with exactly one workload and case")
    failures = []
    for name in args.workloads:
        if Path(name).name != name or name in (".", ".."):
            parser.error("Workload names must be simple names")
        cases = args.cases or sorted(p.name for p in (args.results_dir / name).glob("*")
                                    if p.is_dir() and (p / "raw" / "decision.json").exists())
        if not cases:
            failures.append(f"{name}: no saved planner cases")
        for case in cases:
            if Path(case).name != case or case in (".", ".."):
                parser.error("Case names must be simple names")
            try:
                if not args.analyze_only and not args._worker:
                    print(f"Starting isolated compiler worker: {name} {case}", flush=True)
                    completed = subprocess.run(worker_command(name, case, args), cwd=ROOT)
                    if completed.returncode:
                        raise RuntimeError(f"Isolated worker exited with status {completed.returncode}; see its failure details above")
                else:
                    process_case(name, case, args)
            except Exception as error:
                message = f"{name} {case}: {type(error).__name__}: {error}"
                failures.append(message)
                print(message, file=sys.stderr, flush=True)
    if failures:
        print("\nFailed/incomplete cases:\n" + "\n".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
