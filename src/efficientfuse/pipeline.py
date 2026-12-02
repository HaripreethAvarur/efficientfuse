"""Check a workload on CPU, measure it on the GPU, and rebuild results/.

Every run measures every grouping of the workload's stages in both execution modes (ordinary
launch and CUDA Graph replay) plus eager PyTorch, then repeats the whole comparison from scratch
to validate the winner. The full planner output (kernel traces, logs, decision cache) stays in
runs/, which git ignores; the evidence the tables are built from is copied to
results/<workload>/<case>/raw/.
"""

import shutil
import time
import traceback
from pathlib import Path

from efficientfuse import report
from efficientfuse.config import ExperimentConfig
from efficientfuse.records import load_report
from efficientfuse.workloads.registry import case_params, get_definition, get_workload_spec

EVIDENCE = ("initial.json", "validation.json", "decision.json")
# At most 32 groupings (6 stages) per workload: 65 candidates, about two hours per case.
MAX_GROUPINGS = 32


def experiment_config(name, cases=None):
    """Measurement policy for one workload: the shared rules plus its catalog settings."""
    definition = get_definition(name)
    cases = tuple(cases or definition.cases)
    for case in cases:
        case_params(name, case)  # fail early on an unknown case label
    return ExperimentConfig(
        workload=name,
        cases=cases,
        device="cuda:0",
        modes=("launch", "graph"),
        partitions=None,  # None = every grouping, always
        max_partitions=MAX_GROUPINGS,
        rtol=definition.rtol,
        atol=definition.atol,
        gemm_backend=definition.gemm_backend,
        replay_input_refresh="on_change",  # replay inputs stay on the GPU, as in real inference
        latency_tolerance=report.TOLERANCES[0],
        rounds=5,
        window_seconds=3.0,
        eager_baseline=True,
    )


def check(name, log=print):
    """CPU-only check: the workload exports, and every grouping matches the eager workload.

    Uses the workload's `check_case` (or its first case). Returns the number of groupings.
    """
    import torch

    from efficientfuse.graph.capture import capture_graph
    from efficientfuse.partition.build import build_partition
    from efficientfuse.partition.enumerate import enumerate_partitions
    from efficientfuse.workloads.inputs import make_inputs
    from efficientfuse.workloads.registry import get_workload

    definition = get_definition(name)
    config = experiment_config(name)
    case = next(iter(definition.cases))
    params = {**case_params(name, case), **definition.check_case}
    workload = get_workload(name, case, params=params)
    inputs = make_inputs(get_workload_spec(name, case, params=params))
    captured = capture_graph(workload, inputs, stages=definition.stages)
    partitions = enumerate_partitions(captured.description, max_partitions=config.max_partitions)
    with torch.no_grad():
        expected = workload(**inputs)
        for partition in partitions:
            actual = build_partition(captured, partition).run(inputs)
            torch.testing.assert_close(actual, expected, rtol=definition.rtol, atol=definition.atol)
    stages = [stage.name for stage in captured.description.stages]
    log(
        f"{name}: OK  {len(captured.description.operations)} ops in {len(stages)} stages "
        f"[{', '.join(stages)}]  ->  {len(partitions)} groupings x 2 modes + eager "
        f"= {2 * len(partitions) + 1} candidates per case"
    )
    return len(partitions)


def publish(run_dir, dest):
    """Replace results/<workload>/<case>/ with this run's evidence if the measurement completed."""
    initial = load_report(Path(run_dir) / "initial.json")
    if initial["scope"] != "gpu" or not initial["complete"]:
        raise RuntimeError(
            f"Measurement incomplete ({initial['scope']}); results/ left unchanged. "
            f"Details: {run_dir}"
        )
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "raw").mkdir(parents=True)
    for name in EVIDENCE:
        if (Path(run_dir) / name).exists():
            shutil.copy2(Path(run_dir) / name, dest / "raw" / name)


def run(name, root, cases=None):
    """Measure one workload at each case on cuda:0 and refresh its results.

    Returns True when every case was measured and published.
    """
    from efficientfuse.planner.calibrate import calibrate_context, create_context

    root = Path(root)
    config = experiment_config(name, cases)
    success = True
    for case in config.cases:
        work, dest = root / "runs" / name / case, root / "results" / name / case
        work.mkdir(parents=True, exist_ok=True)
        with open(work / "run.log", "a") as log_file:

            def say(message):
                line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {name} {case}  {message}"
                print(line, flush=True)
                log_file.write(line + "\n")
                log_file.flush()

            try:
                context = create_context(config, case, exclusive_gpu=True)
                if context.environment.get("status") != "cuda_available":
                    raise RuntimeError(
                        f"No usable GPU ({context.environment.get('reason')}). "
                        f"Run on a GPU node, e.g. sbatch run.sh {name}"
                    )
                stages = [stage.name for stage in context.captured.description.stages]
                say(
                    f"{len(context.candidates)} compiled candidates + eager over stages "
                    f"[{', '.join(stages)}]; measuring, then validating from scratch"
                )
                decision = calibrate_context(
                    context,
                    output_dir=work,
                    cache_dir=root / "runs" / "decisions",
                    exclusive_gpu=True,
                    progress=say,
                )
                say(
                    f"planner: {decision['status']} -> {decision.get('selected_id')} "
                    f"({decision.get('reason')})"
                )
                publish(Path(decision["decision_path"]).parent, dest)
                case_result = report.write_case(dest)
                for row in case_result["selection"]:
                    say(
                        f"@ {row['allowance']}: {row['verdict']} -> {row['chosen']}  "
                        f"(best split vs full fusion: {row['split_vs_full_pct']}%, 95% CI "
                        f"{row['split_ci_low_pct']}..{row['split_ci_high_pct']}%)"
                    )
                say(f"results: {dest}")
            except Exception as error:  # one failed case must not stop the others
                success = False
                say(f"FAILED: {type(error).__name__}: {error}")
                log_file.write(traceback.format_exc())
    return success


def summarize(root, log=print):
    """Rebuild every per-case table and plot, then the index, from saved evidence (no GPU)."""
    results = Path(root) / "results"
    for case_dir in report.case_dirs(results):
        case = report.write_case(case_dir)
        if case["problem"]:
            log(
                f"{case['workload']} {case['case']}: no grouping selected "
                f"({case['problem']}); rerun this workload"
            )
    return report.write_index(results)
