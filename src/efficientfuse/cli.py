"""EfficientFuse command-line interface.

    efficientfuse list                             workloads by group, their cases, what is measured
    efficientfuse prepare --workload NAME --case CASE --exclusive-gpu
    efficientfuse check [NAME ...]                 CPU check: every grouping matches the eager model
    efficientfuse run WORKLOAD [...] [--cases]     measure on the GPU and update results/
    efficientfuse summarize                        rebuild results/ tables and plots from saved data
    efficientfuse env [--output FILE]              record the GPU, driver, and software environment

`run` takes specific workload names (e.g. bert_layer). `check` also accepts a group (vision) or
"all", since it only runs on the CPU. `python main.py <command>` is the same program, and
`sbatch run.sh <workload>` wraps `run` for Slurm.
"""

import argparse
import json
import os
from pathlib import Path
import sys

USAGE_ERRORS = (ValueError, TypeError, RuntimeError, ImportError, AssertionError, OSError)


def _parser():
    parser = argparse.ArgumentParser(
        prog="efficientfuse",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    commands.add_parser("list", help="list catalog workloads and input cases")
    prepare = commands.add_parser("prepare", help="calibrate or load a deployment route and run inference")
    prepare.add_argument("--workload", required=True, metavar="NAME")
    prepare.add_argument("--case", required=True, metavar="CASE")
    prepare.add_argument("--exclusive-gpu", action="store_true", help="assert a dedicated physical CUDA GPU")
    prepare.add_argument("--cache-dir", type=Path, help="decision cache (default: XDG user cache)")
    prepare.add_argument("--cache-only", action="store_true", help="exit on a cache miss without calibrating")
    check = commands.add_parser("check", help="CPU check of workloads or groups (default: all)")
    check.add_argument("names", nargs="*", metavar="NAME")
    run = commands.add_parser("run", help="measure workloads on the GPU and update results/")
    run.add_argument("names", nargs="+", metavar="WORKLOAD", help="workload names, e.g. bert_layer")
    run.add_argument("--cases", nargs="+", metavar="CASE", help="override the default cases")
    commands.add_parser("summarize", help="rebuild results/ from saved data (no GPU)")
    env = commands.add_parser("env", help="record the GPU and software environment")
    env.add_argument("--device", default="cuda:0")
    env.add_argument("--output", type=Path, help="also write the report to this JSON file")
    return parser


def _expand(names):
    """Workload names from a mix of workload names, group names, and "all"."""
    from efficientfuse.workloads.registry import group_of, groups, workload_names

    selected = []
    for name in names:
        if name == "all":
            selected += workload_names()
        elif name in groups():
            selected += [w for w in workload_names() if group_of(w) == name]
        else:
            selected.append(name)
    return list(dict.fromkeys(selected))


def _list(root):
    from efficientfuse import report
    from efficientfuse.workloads.registry import get_definition, group_of, workload_names

    measured = {(d.parent.name, d.name) for d in report.case_dirs(root / "results")}
    group = None
    for name in workload_names():
        if group_of(name) != group:
            group = group_of(name)
            print(f"\n{group}")
        definition = get_definition(name)
        cases = ", ".join(
            case + (" (measured)" if (name, case) in measured else "") for case in definition.cases
        )
        print(f"  {name:22} {definition.formula}")
        if definition.source:
            print(f"  {'':22} source: {definition.source}")
        print(f"  {'':22} cases:  {cases}")
    return 0


def _prepare(args):
    from efficientfuse import PreparationError, prepare
    from efficientfuse.pipeline import MAX_GROUPINGS
    from efficientfuse.workloads.registry import get_workload, get_workload_spec

    spec = get_workload_spec(args.workload, args.case)
    if not args.exclusive_gpu:
        raise ValueError("Reserve an exclusive GPU and pass --exclusive-gpu")

    user_cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    cache = (args.cache_dir or user_cache / "efficientfuse" / "decisions").expanduser().resolve()
    label = f"{args.workload}/{args.case}"
    print(f"Workload: {label}", flush=True)
    print(f"Cache directory: {cache}", flush=True)

    import torch

    from efficientfuse.workloads.inputs import make_inputs

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device available")
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    model = get_workload(args.workload, args.case, device="cuda:0").eval()
    inputs = make_inputs(spec, device="cuda:0")
    try:
        with prepare(
            model, inputs, workload=args.workload, case=args.case, cache_dir=cache,
            exclusive_gpu=True, selection="unified", search_budget=MAX_GROUPINGS,
            rounds=3, seed=spec.seed, calibrate_on_miss=not args.cache_only,
            progress=lambda message: print(message, flush=True),
        ) as executor:
            output = executor.run(inputs)
            torch.cuda.synchronize()
            print(f"Selected route: {executor.selected_id} ({executor.route}, {executor.execution_mode})")
            print(f"Cache status: {executor.cache_status}")
            print(f"Routes prepared: {executor.candidates_prepared}")
            print(f"Output shape: {list(output.shape)}")
    except PreparationError as error:
        print(f"Cache or calibration status: {error.status}", flush=True)
        print(f"Decision key: {error.decision_key}", flush=True)
        if error.evidence and error.evidence.get("decision_path"):
            print(f"Calibration evidence: {error.evidence['decision_path']}", flush=True)
        raise
    return 0


def _run(root, names, cases):
    from efficientfuse import pipeline, report
    from efficientfuse.workloads.registry import groups

    for name in names:
        if name in ("all", *groups()):
            raise ValueError(
                f"run takes specific workloads, not {name!r}; see `python main.py list`"
            )
    for name in names:
        pipeline.experiment_config(name, cases)  # fail on a typo before any GPU work starts
    succeeded = [pipeline.run(name, root, cases) for name in names]
    report.write_index(root / "results")
    if all(succeeded):
        print(f"Done. Summary: {root / 'results' / 'README.md'}")
        return 0
    print("Finished with failures; see runs/<workload>/<case>/run.log")
    return 1


def _env(device, output):
    from efficientfuse.measurement.environment import environment_report

    environment = environment_report(device, exclusive_gpu=True)
    text = json.dumps(environment, indent=2, allow_nan=False) + "\n"
    print(text, end="")
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text)
    return 0 if environment["status"] != "unavailable" else 1


def main(argv=None, root=None):
    """Run one command. `root` is the folder that holds results/ and runs/ (default: cwd)."""
    args = _parser().parse_args(argv)
    root = Path(root or Path.cwd()).resolve()
    try:
        if args.command == "list":
            return _list(root)
        if args.command == "prepare":
            return _prepare(args)
        if args.command == "check":
            from efficientfuse.pipeline import check

            for name in _expand(args.names or ["all"]):
                check(name)
            return 0
        if args.command == "run":
            return _run(root, args.names, args.cases)
        if args.command == "summarize":
            from efficientfuse.pipeline import summarize

            cases = summarize(root)
            print(
                f"Rebuilt results/ from {len(cases)} measured cases: "
                f"{root / 'results' / 'README.md'}"
            )
            return 0
        return _env(args.device, args.output)
    except USAGE_ERRORS as error:
        print(f"efficientfuse: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
