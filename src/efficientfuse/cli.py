"""EfficientFuse command-line interface.

    efficientfuse list                        workloads, default shapes, and which are measured
    efficientfuse check [w4 ...]              CPU check: every grouping matches eager PyTorch
    efficientfuse run w4 [w5 ...] [--shapes]  measure on the GPU and update results/ ("all" = all)
    efficientfuse summarize                   rebuild results/ tables and plots from saved data
    efficientfuse env [--output FILE]         record the GPU, driver, and software environment

`python main.py <command>` is the same program; `sbatch run.sh <workloads>` wraps `run` for Slurm.
"""

import argparse
import json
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
    commands.add_parser("list", help="list workloads and what has been measured")
    check = commands.add_parser("check", help="CPU check of workloads (default: all)")
    check.add_argument("workloads", nargs="*")
    run = commands.add_parser("run", help="measure workloads on the GPU and update results/")
    run.add_argument("workloads", nargs="+", help='workload names, or "all"')
    run.add_argument("--shapes", nargs="+", metavar="MxN", help="override the default shapes")
    commands.add_parser("summarize", help="rebuild results/ from saved data (no GPU)")
    env = commands.add_parser("env", help="record the GPU and software environment")
    env.add_argument("--device", default="cuda:0")
    env.add_argument("--output", type=Path, help="also write the report to this JSON file")
    return parser


def _list(root):
    from efficientfuse import report
    from efficientfuse.pipeline import shape_label
    from efficientfuse.workloads.registry import get_definition, workload_names

    measured = {(d.parent.name, d.name) for d in report.shape_dirs(root / "results")}
    for name in workload_names():
        definition = get_definition(name)
        shapes = ", ".join(
            shape_label(s) + (" (measured)" if (name, shape_label(s)) in measured else "")
            for s in definition.shapes
        )
        print(f"{name:6} {definition.formula}")
        print(f"       shapes: {shapes}")
        print(f"       why:    {definition.why}")
    return 0


def _run(root, names, shapes):
    from efficientfuse import pipeline, report
    from efficientfuse.workloads.registry import get_definition, workload_names

    names = list(workload_names()) if names == ["all"] else names
    for name in names:
        get_definition(name)  # fail on a typo before any GPU work starts
    shapes = [pipeline.parse_shape(s) for s in shapes] if shapes else None
    succeeded = [pipeline.run(name, root, shapes) for name in names]
    report.write_index(root / "results")
    if all(succeeded):
        print(f"Done. Summary: {root / 'results' / 'README.md'}")
        return 0
    print("Finished with failures; see runs/<workload>/<shape>/run.log")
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
        if args.command == "check":
            from efficientfuse.pipeline import check
            from efficientfuse.workloads.registry import workload_names

            for name in args.workloads or workload_names():
                check(name)
            return 0
        if args.command == "run":
            return _run(root, args.workloads, args.shapes)
        if args.command == "summarize":
            from efficientfuse.pipeline import summarize

            shapes = summarize(root)
            print(
                f"Rebuilt results/ from {len(shapes)} measured shapes: "
                f"{root / 'results' / 'README.md'}"
            )
            return 0
        return _env(args.device, args.output)
    except USAGE_ERRORS as error:
        print(f"efficientfuse: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
