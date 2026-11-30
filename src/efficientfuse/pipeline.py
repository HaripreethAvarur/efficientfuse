"""Check a workload on CPU, measure it on the GPU, and rebuild results/.

Every run measures every grouping of the workload in both execution modes (ordinary launch and
CUDA Graph replay) plus eager PyTorch, then repeats the whole comparison from scratch to validate
the winner. The full planner output (kernel traces, logs, decision cache) stays in runs/, which git
ignores; the evidence the tables are built from is copied to results/<workload>/<shape>/raw/.
"""

import shutil
import time
import traceback
from pathlib import Path

from efficientfuse import report
from efficientfuse.config import ExperimentConfig
from efficientfuse.records import load_report
from efficientfuse.workloads.registry import get_definition, get_workload_spec

EVIDENCE = ("initial.json", "validation.json", "decision.json")


def shape_label(shape):
    return f"{shape[0]}x{shape[1]}"


def parse_shape(text):
    try:
        m, n = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise ValueError(f"Shape {text!r} must look like 4096x4096") from None
    return m, n


def experiment_config(name, shapes=None):
    """Measurement policy for one workload: the shared rules plus its catalog settings."""
    definition = get_definition(name)
    return ExperimentConfig(
        workload=name,
        shapes=tuple(tuple(s) for s in (shapes or definition.shapes)),
        device="cuda:0",
        modes=("launch", "graph"),
        partitions=None,  # None = every grouping, always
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
    """CPU-only check: the graph captures and every grouping matches eager PyTorch."""
    import torch
    from efficientfuse.graph.capture import capture_graph
    from efficientfuse.partition.build import build_partition
    from efficientfuse.partition.enumerate import enumerate_partitions
    from efficientfuse.workloads.inputs import make_inputs

    definition = get_definition(name)
    config = experiment_config(name)
    m, n = 8, 16
    function = definition.build(n)
    captured = capture_graph(function)
    kinds = [op.kind for op in captured.description.operations]
    partitions = enumerate_partitions(captured.description, max_partitions=config.max_partitions)
    inputs = make_inputs(get_workload_spec(name, m=m, n=n))
    expected = function(**inputs)
    for partition in partitions:
        torch.testing.assert_close(
            build_partition(captured, partition).run(inputs),
            expected,
            rtol=definition.rtol,
            atol=definition.atol,
        )
    candidates = len(partitions) * len(config.modes) + 1
    log(
        f"{name}: OK  {' -> '.join(kinds)}  |  {len(partitions)} groupings x 2 modes + eager"
        f" = {candidates} candidates "
        f"per shape  |  shapes {', '.join(shape_label(s) for s in config.shapes)}"
    )
    return len(partitions)


def publish(run_dir, dest):
    """Replace results/<workload>/<shape>/ with this run's evidence if the measurement completed."""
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


def run(name, root, shapes=None):
    """Measure one workload at each shape on cuda:0 and refresh its results.

    Returns True when every shape was measured and published.
    """
    from efficientfuse.planner.calibrate import calibrate_context, create_context

    root = Path(root)
    config = experiment_config(name, shapes)
    success = True
    for shape in config.shapes:
        label = shape_label(shape)
        work, dest = root / "runs" / name / label, root / "results" / name / label
        work.mkdir(parents=True, exist_ok=True)
        with open(work / "run.log", "a") as log_file:

            def say(message):
                line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {name} {label}  {message}"
                print(line, flush=True)
                log_file.write(line + "\n")
                log_file.flush()

            try:
                context = create_context(config, shape, exclusive_gpu=True)
                if context.environment.get("status") != "cuda_available":
                    raise RuntimeError(
                        f"No usable GPU ({context.environment.get('reason')}). "
                        f"Run on a GPU node, e.g. sbatch run.sh {name}"
                    )
                say(
                    f"{len(context.candidates)} compiled candidates + eager; "
                    "measuring, then validating from scratch"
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
                shape_result = report.write_shape(dest)
                for row in shape_result["selection"]:
                    say(
                        f"best @ {row['allowance']}: {row['best'] or '-'}  "
                        "energy vs best full fusion: "
                        f"{row['energy_vs_best_full_pct']}%"
                    )
                say(f"results: {dest}")
            except Exception as error:  # one failed shape must not stop the others
                success = False
                say(f"FAILED: {type(error).__name__}: {error}")
                log_file.write(traceback.format_exc())
    return success


def summarize(root, log=print):
    """Rebuild every per-shape table and plot, then the index, from saved evidence (no GPU)."""
    results = Path(root) / "results"
    for shape_dir in report.shape_dirs(results):
        shape = report.write_shape(shape_dir)
        if shape["problem"]:
            log(
                f"{shape['workload']} {shape['shape']}: no grouping selected "
                f"({shape['problem']}); rerun this workload"
            )
    return report.write_index(results)
