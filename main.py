"""GreenFuse: which grouping of GPU operations uses the least energy?

  python main.py list                       workloads, formulas, default shapes, what has been measured
  python main.py check w4                   quick CPU check (every grouping matches eager PyTorch); no name = all
  python main.py w4                         measure w4 on the GPU and update results/   (on Great Lakes: sbatch run.sh w4)
  python main.py w4 w5 --shapes 4096x4096   several workloads, chosen shapes
  python main.py all                        every workload in the catalog
  python main.py summarize                  rebuild results/ tables and plots from saved data (no GPU)
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", help="list | check | summarize | all | one or more workload names")
    parser.add_argument("names", nargs="*", help="workload names")
    parser.add_argument("--shapes", nargs="+", metavar="MxN", help="override the workload's default shapes")
    args = parser.parse_args()

    from greenfuse import pipeline, report
    from greenfuse.workloads.registry import get_definition, workload_names

    try:
        if args.command == "list":
            measured = {(d.parent.name, d.name) for d in report.shape_dirs(ROOT / "results")}
            for name in workload_names():
                definition = get_definition(name)
                shapes = ", ".join(f"{pipeline.shape_label(s)}{' (done)' if (name, pipeline.shape_label(s)) in measured else ''}"
                                   for s in definition.shapes)
                print(f"{name:6} {definition.formula}\n       shapes: {shapes}\n       why: {definition.why}")
            return 0
        if args.command == "summarize":
            shapes = pipeline.summarize(ROOT)
            print(f"Rebuilt results/ from {len(shapes)} measured shapes: {ROOT / 'results' / 'README.md'}")
            return 0
        if args.command == "check":
            for name in args.names or workload_names():
                pipeline.check(name)
            return 0
        names = list(workload_names()) if args.command == "all" else [args.command, *args.names]
        for name in names:
            get_definition(name)  # fail fast on a typo before any GPU work
        shapes = [pipeline.parse_shape(s) for s in args.shapes] if args.shapes else None
        ok = all([pipeline.run(name, ROOT, shapes) for name in names])
        report.write_index(ROOT / "results")
        print(f"{'Done' if ok else 'Finished with failures (see runs/<workload>/<shape>/run.log)'}. "
              f"Summary: {ROOT / 'results' / 'README.md'}")
        return 0 if ok else 1
    except (ValueError, TypeError, RuntimeError, ImportError, AssertionError) as error:
        print(f"main.py: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
