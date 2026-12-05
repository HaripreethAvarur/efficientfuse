"""Fresh same-GPU comparison of published 5% split picks with stock Inductor."""
import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from compare_torch_compile import MODES, digest, read_json, prepare_stock, stock_id, write_csv

REV = "81ea1ee5d66cf49a74d754d4f8ccf72d98277958"
ROOT = Path(__file__).resolve().parents[1]
SMOKE = [("ddpm_attention", "b16"), ("gemma2_sampling", "b8")]
DEPTHWISE = {"convnext_block", "efficientnet_mbconv", "mobilenetv2_block"}
PINS = {
    "google/ddpm-cifar10-32": "267b167dc01f0e4e61923ea244e8b988f84deb80",
    "openai-community/gpt2": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
}


def cases(published):
    import csv
    from efficientfuse.report import describe

    results = published / "results"
    selected = []
    with (results / "selections.csv").open() as table:
        for row in csv.DictReader(table):
            if row["allowance"] != "5%" or row["category"] not in {"partial", "separate"}:
                continue
            if not row["split_ci_high_pct"] or float(row["split_ci_high_pct"]) >= 0:
                continue
            if float(row["split_vs_full_pct"]) >= 0 or row["chosen"] != row["best_split"]:
                continue
            raw = results / row["workload"] / row["case"] / "raw"
            initial = read_json(raw / "initial.json")
            decision = read_json(raw / "decision.json")
            candidates = describe(initial)
            matches = [key for key, item in candidates.items() if item["candidate"] == row["chosen"]]
            if len(matches) != 1:
                raise ValueError(f"Published grouping does not resolve uniquely: {row}")
            meta = initial["metadata"]
            experiment = meta["planner_identity"]["experiment"]
            pid, mode = matches[0].rsplit("_", 1)
            selected.append({
                "workload": row["workload"], "case": row["case"], "pick": row["chosen"],
                "candidate_id": matches[0], "mode": mode,
                "policy": experiment.get("gemm_backend", "default"),
                "input_refresh": experiment.get("replay_input_refresh", "always"),
                "shape_dtype": meta["workload"]["inputs"], "decision_status": decision["status"],
                "raw_decision_pick": decision.get("selected_id"),
                "depthwise": row["workload"] in DEPTHWISE, "historical": row,
                "partition": next(p for p in meta["partitions"] if p["id"] == pid),
                "published_files": {n: digest(raw / n) for n in ("initial.json", "decision.json", "validation.json")},
            })
    return sorted(selected, key=lambda r: (
        SMOKE.index((r["workload"], r["case"])) if (r["workload"], r["case"]) in SMOKE else len(SMOKE),
        r["depthwise"],
    ))


def checkpoint_loaders():
    from functools import lru_cache

    from huggingface_hub import hf_hub_download
    import torch
    from efficientfuse.workloads import models

    evidence = {}

    def snapshot(model_id):
        cached = Path(hf_hub_download(model_id, "config.json", revision=PINS.get(model_id)))
        revision = cached.parent.name
        evidence.update(model_id=model_id, revision=revision)
        return revision

    @lru_cache(maxsize=None)
    def transformers_model(model_id, auto_class):
        import transformers

        loader = getattr(transformers, auto_class)
        return loader.from_pretrained(model_id, revision=snapshot(model_id), dtype=torch.float32).eval()

    @lru_cache(maxsize=None)
    def diffusers_model(class_name, model_id, subfolder):
        import diffusers

        loader = getattr(diffusers, class_name)
        return loader.from_pretrained(model_id, revision=snapshot(model_id), subfolder=subfolder,
                                      torch_dtype=torch.float32).eval()

    original_vision = models._torchvision_model

    def torchvision_model(name):
        import torchvision

        weights = torchvision.models.get_model_weights(name).DEFAULT
        evidence.update(model_id=name, weights=weights.name, url=weights.url)
        return original_vision(name)

    models._transformers_model = transformers_model
    models._diffusers_model = diffusers_model
    models._torchvision_model = torchvision_model
    return evidence


def tensor_hash(values):
    import torch

    checksum = hashlib.sha256()
    for key, tensor in sorted(values.items()):
        checksum.update(str((key, tuple(tensor.shape), tensor.dtype)).encode())
        checksum.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return checksum.hexdigest()


def run_case(item, published, directory):
    import inspect
    from time import perf_counter
    import torch

    sys.path.insert(0, str(ROOT / "experiments"))
    from qwen25_mlp_screen import comparison, measure, medians, write_json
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
        raise RuntimeError(f"Wrong Python sources: {sources}")
    print(f"Published Python sources: {sources}; stock helper: {inspect.getfile(prepare_stock)}", flush=True)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA A40":
        raise RuntimeError("Expected one visible NVIDIA A40")
    device = "cuda:0"
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    torch._logging.set_logs(graph_breaks=True, recompiles=True, cudagraphs=True)
    env = environment_report(device, exclusive_gpu=True)
    write_json(directory / "environment.json", env)
    with ExitStack() as cleanup:
        meter = NvmlEnergyMeter.open(torch.device(device), exclusive_gpu=True)
        cleanup.callback(meter.close)
        reason = meter.qualification_reason(meter.snapshot()) if meter.available else meter.reason
        if not meter.available or reason:
            raise RuntimeError(f"GPU energy preflight: {reason}")
        name, case = item["workload"], item["case"]
        raw = published / "results" / name / case / "raw"
        old = read_json(raw / "initial.json")
        source = old["metadata"]["workload"]
        spec = replace(get_workload_spec(name, case, seed=source["seed"]), rtol=source["rtol"], atol=source["atol"])
        if spec.to_dict() != source:
            raise RuntimeError("Published input specification differs from current input")
        definition = get_definition(name)
        checkpoint = checkpoint_loaders()
        workload = get_workload(name, case, device=device)
        inputs = make_inputs(spec, device=device)
        captured = capture_graph(workload, inputs, stages=definition.stages)
        saved = item["partition"]
        if captured.description.fingerprint != saved["graph_fingerprint"]:
            raise RuntimeError(f"Published graph changed: {captured.description.fingerprint} vs {saved['graph_fingerprint']}")
        partition = PartitionSpec(saved["graph_fingerprint"], tuple(saved["cuts"]),
                                  tuple(tuple(g) for g in saved["groups"]))
        built = build_partition(captured, partition)
        historical = old["candidates"][item["candidate_id"]]["preparations"]
        historical_compilations = [p["compilation"] for p in historical if p.get("compilation")]
        weights = tensor_hash(workload.state_dict())
        input_hash = tensor_hash(inputs)
        write_json(directory / "manifest.json", {
            **item, "published_commit": REV, "workload_source": definition.source,
            "checkpoint": checkpoint, "weights_sha256": weights, "inputs_sha256": input_hash,
            "imported_sources": [str(p) for p in sources], "bindings": built.descriptor(),
            "historical_compiler_options": historical_compilations[0] if historical_compilations else None,
            "stock_temperature_and_precision": env, "historical_environment": old["environment"],
        })
        records, executors = {}, {}
        config = MeasurementConfig(**old["config"])
        artifacts = directory / "artifacts"
        artifacts.mkdir()
        prep = prepare_execution(
            built, inputs, mode=item["mode"], reference=workload,
            config=CompilerConfig(gemm_backend=item["policy"]),
            warmup_iterations=config.warmup_iterations, rtol=spec.rtol, atol=spec.atol,
            trace_path=artifacts / "planner_trace.json", input_refresh=item["input_refresh"],
        )
        cleanup.callback(prep.close)
        record = prep.record.to_dict()
        if record["compilation"]:
            current = record["compilation"]
            for group in current["groups"]:
                group.setdefault("options", current["options"])
            if historical_compilations and prep.executor is not None:
                old_compile = historical_compilations[0]
                old_options = [g.get("options", old_compile["options"]) for g in old_compile["groups"]]
                if [g["options"] for g in current["groups"]] != old_options:
                    raise RuntimeError("Compiled group options differ from saved planner options")
        records["planner"] = record
        if prep.executor is not None:
            executors["planner"] = prep.executor
        write_json(directory / "candidates.json", records)

        counters = torch._dynamo.utils.counters

        def breaks():
            return dict(counters.get("graph_break", {}))

        for mode in MODES:
            key = stock_id(mode)
            path = artifacts / key
            path.mkdir()
            before = Counter(breaks())
            skips_before = counters["inductor"]["cudagraph_skips"]
            prep = prepare_stock(workload, inputs, mode, saved["graph_fingerprint"], path,
                                 config.warmup_iterations, stock_api=True, reset_compiler=False)
            cleanup.callback(prep.close)
            record = prep.record.to_dict()
            records[key] = record
            if prep.executor is not None:
                start = perf_counter()
                try:
                    record["correctness"] = check_correctness(prep.executor, workload, inputs,
                                                             rtol=spec.rtol, atol=spec.atol)
                    if record["correctness"]["status"] == "passed":
                        executors[key] = prep.executor
                    else:
                        record.update(status="failed", reason=str(record["correctness"]))
                except Exception as error:
                    record.update(status="failed", reason=f"Correctness: {type(error).__name__}: {error}")
                record["setup_seconds"]["correctness"] = perf_counter() - start
            record["graph_breaks"] = dict(Counter(breaks()) - before)
            record["cudagraph_skips"] = counters["inductor"]["cudagraph_skips"] - skips_before
            compilation = record.get("compilation") or {}
            record["automatic_replay_fallback_observed"] = bool(
                compilation.get("options", {}).get("triton.cudagraphs")
                and compilation.get("observed_execution") == "ordinary"
            )
            write_json(directory / "candidates.json", records)
            print(f"{key} preparation: {record['status']} {record.get('reason') or ''}", flush=True)
        if tensor_hash(workload.state_dict()) != weights or tensor_hash(inputs) != input_hash:
            raise RuntimeError("Preparation changed the workload weights or resident input values")
        graphs_before_screen = counters["stats"]["unique_graphs"]
        screen = measure(directory / "screening.json", {k: k for k in records}, executors, records,
                         inputs, meter, config)
        graphs_after_screen = counters["stats"]["unique_graphs"]
        sm = medians(screen)
        timed_stock = [k for k, v in sm.items() if k != "planner"
                       and v["timing_rounds"] == config.rounds]
        complete_stock = [k for k in timed_stock if sm[k]["energy_rounds"] == config.rounds]
        fastest = min(timed_stock, key=lambda k: (sm[k]["runtime_us"], k), default=None)
        eligible = [k for k in complete_stock if sm[k]["runtime_us"] <= 1.05 * sm[fastest]["runtime_us"]]
        low = min(eligible, key=lambda k: (sm[k]["energy_mj"], sm[k]["runtime_us"], k), default=None)
        frozen = dict.fromkeys(k for k in ("planner", fastest, low) if k)
        write_json(directory / "selection.json", {"fastest": fastest, "energy": low, "screening": sm,
                                                  "frozen": list(frozen)})
        valid = measure(directory / "validation.json", {k: k for k in frozen}, executors, records,
                        inputs, meter, replace(config, rounds=10, seed=config.seed + 1))
        graphs_after_validation = counters["stats"]["unique_graphs"]
        late_compiles = {
            "screening": graphs_after_screen - graphs_before_screen,
            "validation": graphs_after_validation - graphs_after_screen,
        }
        vm = medians(valid)
        complete = len(complete_stock) == len(MODES) and all(
            v["timing_rounds"] == v["energy_rounds"] == 10 for v in vm.values()
        ) and fastest is not None
        gap = comparison(valid, "planner", fastest)["runtime_change_pct"] if fastest else None
        energy = comparison(valid, "planner", low) if low else {}
        interval = energy.get("paired_95_interval_pct")
        verdict = "incomplete"
        if complete and interval is not None and not any(late_compiles.values()):
            if gap > 5 or interval[1] < 0:
                verdict = "lost"
            elif interval[0] > 0:
                verdict = "won"
            else:
                verdict = "tied/inconclusive"
        default = stock_id("default")
        paired_default = default in vm
        default_result = comparison(valid if paired_default else screen, "planner", default)
        write_json(directory / "summary.json", {
            "screening": sm, "validation": vm, "fastest": fastest, "energy": low,
            "runtime_gap_pct": gap, "paired_energy": energy, "verdict": verdict,
            "late_dynamo_graphs": late_compiles,
            "default_comparison": default_result, "default_pass": "validation" if paired_default else "screening",
            "interval_method": "Paired median sign interval, 97.85% exact coverage for 10 pairs",
        })


def render(output, selected):
    rows, verdicts = [], []
    for item in selected:
        name, case = item["workload"], item["case"]
        base = output / name / case
        attempts = sorted(base.glob("attempt-*/summary.json"))
        if not attempts:
            verdicts.append({"workload": name, "case": case, "depthwise": item["depthwise"],
                             "planner": item["pick"], "policy": item["policy"],
                             "fastest_stock": None, "energy_stock": None, "runtime_gap_pct": None,
                             "paired_saving_pct": None, "interval_low_pct": None, "interval_high_pct": None,
                             "lower_energy_rounds": None, "default_pass": None, "default_runtime_gap_pct": None,
                             "default_saving_pct": None, "default_interval": None, "verdict": "incomplete",
                             "evidence": str(base)})
            continue
        path = attempts[-1]
        d = read_json(path)
        energy = d["paired_energy"]
        interval = energy.get("paired_95_interval_pct") or (None, None)
        verdicts.append({
            "workload": name, "case": case, "depthwise": item["depthwise"],
            "planner": item["pick"], "policy": item["policy"], "fastest_stock": d["fastest"],
            "energy_stock": d["energy"], "runtime_gap_pct": d["runtime_gap_pct"],
            "paired_saving_pct": energy.get("median_paired_saving_pct"), "interval_low_pct": interval[0],
            "interval_high_pct": interval[1], "lower_energy_rounds": energy.get("lower_energy_rounds"),
            "default_pass": d["default_pass"],
            "default_runtime_gap_pct": d["default_comparison"].get("runtime_change_pct"),
            "default_saving_pct": d["default_comparison"].get("median_paired_saving_pct"),
            "default_interval": d["default_comparison"].get("paired_95_interval_pct"),
            "verdict": d["verdict"], "evidence": str(path.parent),
        })
        for phase in ("screening", "validation"):
            rows.extend({"workload": name, "case": case, "depthwise": item["depthwise"],
                         "implementation": item["pick"] if key == "planner" else key,
                         "pass": phase, **m} for key, m in d[phase].items())
    write_csv(output / "all_implementations.csv", rows)
    write_csv(output / "verdicts.csv", verdicts)
    stock_names = {stock_id(mode): mode for mode in MODES}
    summary = Counter(r["verdict"] for r in verdicts)
    depthwise = Counter(r["verdict"] for r in verdicts if r["depthwise"])
    lines = [
        "# Published planner picks versus stock torch.compile",
        "",
        "Cases were selected because they previously beat the project's whole-plan baseline.",
        "The win rate applies only to this selected subset.",
        "",
        f"Overall: {dict(summary)}",
        f"Depthwise cases: {dict(depthwise)}",
        "",
        "Depthwise cases had unusually slow restricted whole-plan baselines in the published comparison.",
        "",
        "Positive paired savings favor the planner. Default-only screening comparisons are descriptive.",
        "",
        "## All implementations",
        "",
        "| Workload | Case | Implementation | Median µs/call | Median mJ/call | Pass | Timing / energy windows |",
        "|---|---|---|---:|---:|---|---:|",
    ]

    def fmt(value):
        return "—" if value is None else f"{value:.3f}"

    for r in rows:
        implementation = stock_names.get(r["implementation"], r["implementation"])
        lines.append(f"| {r['workload']} | {r['case']} | {implementation} | {fmt(r['runtime_us'])} "
                     f"| {fmt(r['energy_mj'])} | {r['pass']} | {r['timing_rounds']} / {r['energy_rounds']} |")
    lines.extend([
        "", "## Verdicts", "",
        "| Workload | Case | Planner pick | Fastest stock | Lowest-energy eligible stock | Runtime gap % "
        "| Paired saving % [95% interval] | Lower-energy rounds | Verdict |",
        "|---|---|---|---|---|---:|---|---:|---|",
    ])
    for r in verdicts:
        energy = fmt(r["paired_saving_pct"])
        if r["interval_low_pct"] is not None:
            energy += f" [{fmt(r['interval_low_pct'])}, {fmt(r['interval_high_pct'])}]"
        rounds = "—" if r["lower_energy_rounds"] is None else f"{r['lower_energy_rounds']}/10"
        fastest_name = stock_names.get(r["fastest_stock"], "—")
        energy_name = stock_names.get(r["energy_stock"], "—")
        lines.append(f"| {r['workload']} | {r['case']} | {r['planner']} | {fastest_name} "
                     f"| {energy_name} | {fmt(r['runtime_gap_pct'])} | {energy} "
                     f"| {rounds} | {r['verdict']} |")
    (output / "tables.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", help="Run only named workload/case pairs")
    parser.add_argument("--list", action="store_true", help="List cases and refresh saved tables without GPU work")
    parser.add_argument("--worker")
    args = parser.parse_args()
    published, output = args.published.resolve(), args.output.resolve()
    if subprocess.check_output(["git", "-C", published, "rev-parse", "HEAD"], text=True).strip() != REV:
        raise RuntimeError("Expected published checkout at 81ea1ee")
    sys.path.insert(0, str(published / "src"))
    selected = cases(published)
    known = {f"{r['workload']}/{r['case']}": r for r in selected}
    if args.worker:
        item = known[args.worker]
        run_case(item, published, output)
        return
    output.mkdir(parents=True, exist_ok=True)
    from efficientfuse.planner.cache import write_json_atomic
    index = output / "cases.json"
    if index.exists() and read_json(index) != selected:
        raise RuntimeError("Published case manifest changed")
    write_json_atomic(index, selected)
    print("\n".join(f"{key} {r['candidate_id']} {r['policy']} {r['shape_dtype']} "
                    f"{'(depthwise)' if r['depthwise'] else ''}" for key, r in known.items()), flush=True)
    render(output, selected)
    if args.list:
        return
    targets = set(args.case or known)
    if targets - known.keys():
        parser.error(f"Unknown cases: {targets - known.keys()}")
    for key, item in known.items():
        if key not in targets:
            continue
        base = output / key
        base.mkdir(parents=True, exist_ok=True)
        attempts = sorted(base.glob("attempt-*"))
        if attempts and (attempts[-1] / "summary.json").exists():
            if read_json(attempts[-1] / "summary.json")["verdict"] != "incomplete":
                continue
        directory = base / f"attempt-{len(attempts) + 1:03}"
        directory.mkdir()
        cmd = [sys.executable, str(Path(__file__).resolve()), "--published", str(published),
               "--output", str(directory), "--worker", key]
        print(f"Starting {key}: {directory}", flush=True)
        with (directory / "worker.log").open("w") as log:
            worker = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
        if worker.returncode:
            print(f"{key} worker exited {worker.returncode}; see {directory / 'worker.log'}", flush=True)
        render(output, selected)


if __name__ == "__main__":
    main()
