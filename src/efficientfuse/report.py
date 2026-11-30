"""Turn saved planner evidence into results tables and plots. Needs no GPU.

Per shape, results/<workload>/<shape>/:
  summary.csv             every candidate in both measurement passes, with all metrics
  selection.csv           the chosen grouping at each runtime allowance (5%, 10%, 15%)
  runtime_vs_energy.png   every candidate, with the allowance cutoffs
  raw/                    the planner's evidence (initial.json, validation.json, decision.json)
Across workloads, results/: README.md, summary.csv, selections.csv, energy_vs_full.png
"""

import csv
import json
from pathlib import Path

from efficientfuse.naming import grouping_name
from efficientfuse.partition.enumerate import PartitionSpec
from efficientfuse.planner.select import select_report
from efficientfuse.records import load_report, summarize_candidate
from efficientfuse.workloads.registry import get_definition, natural_key, workload_names

# Allowed slowdown over the fastest grouping. The first is the planner's predeclared rule, checked
# by a fresh validation run; the others apply the same rule to the same medians.
TOLERANCES = (0.05, 0.10, 0.15)
MODES = {"launch": "ordinary", "graph": "replay"}
SUMMARY_FIELDS = [
    "workload",
    "shape",
    "pass",
    "candidate",
    "grouping",
    "category",
    "mode",
    "groups",
    "kernels",
    "runtime_us",
    "runtime_us_min",
    "runtime_us_max",
    "energy_mJ",
    "energy_mJ_min",
    "energy_mJ_max",
    "power_W",
    "energy_vs_full",
    "runtime_vs_full",
    "edp_vs_full",
] + [f"best_at_{round(t * 100)}pct" for t in TOLERANCES]
SELECTION_FIELDS = [
    "workload",
    "shape",
    "allowance",
    "planner_status",
    "best",
    "category",
    "same_in_both_passes",
    "best_in_initial_pass",
    "fastest",
    "slowdown_vs_fastest_pct",
    "energy_vs_fastest_pct",
    "energy_vs_best_full_pct",
]
COLORS = {"full": "#257de0", "partial": "#f47230", "separate": "#00b894", "eager": "#8a8985"}
ALLOWANCE_COLORS = ("#84b9f3", "#257de0", "#0f4a96")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4e0"


def pct(tolerance):
    return f"{round(tolerance * 100)}%"


def apply_rule(candidates, tolerance):
    """The planner's rule: fastest -> runtime cutoff -> lowest median energy -> runtime -> ID."""
    fastest = min(candidates, key=lambda c: (candidates[c]["seconds"], c))
    limit = candidates[fastest]["seconds"] * (1 + tolerance)
    feasible = [c for c, v in candidates.items() if v["seconds"] <= limit]
    return fastest, min(
        feasible, key=lambda c: (candidates[c]["joules"], candidates[c]["seconds"], c)
    )


def choices(report):
    """Return (status, {tolerance: (fastest_id, chosen_id)}, reason).

    The planner's own checks validate the evidence before any choice is made.
    """
    result = select_report(report)
    if result["status"] != "selected":
        return result["status"], {}, result["reason"]
    picks = {}
    for tolerance in TOLERANCES:
        if tolerance == result["policy"]["latency_tolerance"]:
            picks[tolerance] = (result["fastest_id"], result["selected_id"])
        else:
            picks[tolerance] = apply_rule(result["candidates"], tolerance)
    return "selected", picks, None


def describe(report):
    """Map candidate id -> readable name, grouping, category, mode, and group count."""
    kinds = [op["kind"] for op in report["metadata"]["planner_identity"]["graph"]["operations"]]
    partitions = {p["id"]: tuple(p["cuts"]) for p in report["metadata"]["partitions"]}
    info = {}
    for cid in report["candidates"]:
        if cid == "eager_launch":
            info[cid] = {
                "candidate": "eager",
                "grouping": "eager",
                "category": "eager",
                "mode": "ordinary",
                "groups": "",
            }
            continue
        pid, mode = cid.rsplit("_", 1)
        cuts = partitions[pid]
        grouping = grouping_name(PartitionSpec("", cuts, ()), kinds)
        category = "full" if not any(cuts) else "separate" if all(cuts) else "partial"
        info[cid] = {
            "candidate": f"{grouping}_{MODES[mode]}",
            "grouping": grouping,
            "category": category,
            "mode": MODES[mode],
            "groups": sum(cuts) + 1,
        }
    return info


def _kernels(entry):
    counts = {
        p.get("profiling", {}).get("kernel_launches_per_invocation")
        for p in entry.get("preparations", [])
    } - {None}
    return max(counts) if counts else ""


def _ratio(a, b):
    return round(a / b, 3) if a and b else ""


def measure(report):
    """candidate id -> medians and ranges in readable units."""
    rounds, gpu = report["config"]["rounds"], report["scope"] == "gpu"
    kernels = {
        cid.rsplit("_", 1)[0]: _kernels(e)
        for cid, e in report["candidates"].items()
        if cid.endswith("_launch")
    }
    values = {}
    for cid, entry in report["candidates"].items():
        summary = summarize_candidate(entry, rounds, gpu_run=gpu)
        time, energy = summary["timing"], summary["energy"]
        values[cid] = {
            "seconds": time["median"],
            "joules": energy["median"],
            "runtime": [
                time[k] * 1e6 if time["count"] else None for k in ("median", "minimum", "maximum")
            ],
            "energy": [
                energy[k] * 1e3 if energy["count"] else None
                for k in ("median", "minimum", "maximum")
            ],
            # replay hides launches, so use the ordinary-mode count of the same grouping
            "kernels": kernels.get(cid.rsplit("_", 1)[0], "")
            if cid != "eager_launch"
            else _kernels(entry),
        }
    return values


def load_shape(shape_dir):
    """Everything derived for one workload and shape.

    The final pass is the fresh validation run when it is usable, else the initial run.
    """
    shape_dir = Path(shape_dir)
    raw = shape_dir / "raw"
    decision = json.loads((raw / "decision.json").read_text())
    reports = {
        name: load_report(raw / f"{name}.json")
        for name in ("initial", "validation")
        if (raw / f"{name}.json").exists()
    }
    picks = {name: choices(report) for name, report in reports.items()}
    final = "validation" if picks.get("validation", ("",))[0] == "selected" else "initial"
    problem = None if picks[final][0] == "selected" else f"{picks[final][0]}: {picks[final][2]}"
    report = reports[final]
    info = describe(report)
    rows = []
    for name, rep in reports.items():
        values, chosen = measure(rep), picks[name][1]
        full = {info[c]["mode"]: c for c in info if info[c]["category"] == "full"}
        for cid, d in info.items():
            v = values[cid]
            ref = values.get(full.get(d["mode"]), {})
            seconds, joules = v["seconds"], v["joules"]
            row = {
                "workload": report["metadata"]["workload"]["name"],
                "shape": shape_dir.name,
                "pass": name,
                **d,
                "kernels": v["kernels"],
                **{
                    f"runtime_us{s}": round(x, 3) if x else ""
                    for s, x in zip(("", "_min", "_max"), v["runtime"])
                },
                **{
                    f"energy_mJ{s}": round(x, 4) if x else ""
                    for s, x in zip(("", "_min", "_max"), v["energy"])
                },
                "power_W": round(joules / seconds, 1) if joules and seconds else "",
                "energy_vs_full": _ratio(joules, ref.get("joules")),
                "runtime_vs_full": _ratio(seconds, ref.get("seconds")),
                "edp_vs_full": _ratio(
                    joules and seconds and joules * seconds,
                    ref.get("joules") and ref.get("seconds") and ref["joules"] * ref["seconds"],
                ),
            }
            for tolerance in TOLERANCES:
                row[f"best_at_{round(tolerance * 100)}pct"] = (
                    "yes" if chosen.get(tolerance, (None, None))[1] == cid else ""
                )
            rows.append(row)
    values = measure(report)
    best_full = min(
        (
            values[c]["joules"]
            for c in info
            if info[c]["category"] == "full" and values[c]["joules"]
        ),
        default=None,
    )
    selection = []
    for tolerance in TOLERANCES:
        fastest, chosen = picks[final][1].get(tolerance, (None, None))
        initial = picks.get("initial", ("", {}, None))[1].get(tolerance, (None, None))[1]
        row = {
            "workload": report["metadata"]["workload"]["name"],
            "shape": shape_dir.name,
            "allowance": pct(tolerance),
            "planner_status": decision.get("status", "") if tolerance == TOLERANCES[0] else "",
            "best": info[chosen]["candidate"] if chosen else "",
            "category": info[chosen]["category"] if chosen else "",
            "same_in_both_passes": ("yes" if initial == chosen else "no")
            if len(reports) == 2 and chosen
            else "",
            "best_in_initial_pass": info[initial]["candidate"] if initial else "",
            "fastest": info[fastest]["candidate"] if fastest else "",
            "slowdown_vs_fastest_pct": "",
            "energy_vs_fastest_pct": "",
            "energy_vs_best_full_pct": "",
        }
        if chosen:
            c, f = values[chosen], values[fastest]
            row.update(
                slowdown_vs_fastest_pct=round((c["seconds"] / f["seconds"] - 1) * 100, 1),
                energy_vs_fastest_pct=round((c["joules"] / f["joules"] - 1) * 100, 1),
                energy_vs_best_full_pct=round((c["joules"] / best_full - 1) * 100, 1)
                if best_full
                else "",
            )
        selection.append(row)
    environment = report["environment"]
    return {
        "workload": report["metadata"]["workload"]["name"],
        "shape": shape_dir.name,
        "dir": shape_dir,
        "status": decision.get("status", ""),
        "final_pass": final,
        "problem": problem,
        "rows": rows,
        "selection": selection,
        "values": values,
        "info": info,
        "picks": picks[final][1],
        "measured": report.get("created_utc", "")[:10],
        "software": (
            f"{environment['device'].get('name', 'GPU')}, "
            f"torch {environment['versions'].get('torch')}"
        ),
    }


def _write_csv(path, fields, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _style(axis):
    axis.grid(color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(MUTED)
    axis.tick_params(colors=MUTED, labelsize=8)


def plot_shape(shape, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    values, info, picks = shape["values"], shape["info"], shape["picks"]
    figure, axis = plt.subplots(figsize=(9, 5.5), layout="constrained")
    for cid, d in info.items():
        (x, x0, x1), (y, y0, y1) = values[cid]["runtime"], values[cid]["energy"]
        if x is None or y is None:
            continue
        color, replay = COLORS[d["category"]], d["mode"] == "replay"
        layer = {"partial": 3, "separate": 4, "eager": 5, "full": 6}[d["category"]]
        axis.errorbar(
            x,
            y,
            xerr=[[x - x0], [x1 - x]],
            yerr=[[y - y0], [y1 - y]],
            fmt="none",
            ecolor=color,
            elinewidth=1,
            capsize=2,
            alpha=0.6,
        )
        axis.plot(
            x,
            y,
            "s" if d["category"] == "eager" else ("D" if replay else "o"),
            markersize=8,
            color=color,
            mfc="white" if replay else color,
            mew=2,
            zorder=layer,
        )
    if picks:
        fastest = values[picks[TOLERANCES[0]][0]]["runtime"][0]
        for index, (tolerance, color) in enumerate(zip(TOLERANCES, ALLOWANCE_COLORS)):
            axis.axvline(
                fastest * (1 + tolerance), color=color, linewidth=1.2, linestyle="--", zorder=1
            )
            axis.annotate(
                f"+{pct(tolerance)}",
                (fastest * (1 + tolerance), 1),
                xycoords=("data", "axes fraction"),
                xytext=(3, -12 - 12 * index),
                textcoords="offset points",
                fontsize=8,
                color=MUTED,
            )
        for _, chosen in set(picks.values()):
            x, y = values[chosen]["runtime"][0], values[chosen]["energy"][0]
            axis.scatter(
                [x], [y], s=360, facecolors="none", edgecolors=INK, linewidths=1.3, zorder=7
            )
    handles = [
        Line2D([], [], marker="o", linestyle="", color=COLORS[c], markersize=8, label=label)
        for c, label in (
            ("full", "full fusion"),
            ("partial", "partial grouping"),
            ("separate", "no fusion (separate)"),
        )
    ]
    handles += [
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            color=COLORS["eager"],
            markersize=8,
            label="eager PyTorch",
        ),
        Line2D(
            [], [], marker="o", linestyle="", color=MUTED, markersize=8, label="ordinary launch"
        ),
        Line2D(
            [],
            [],
            marker="D",
            linestyle="",
            color=MUTED,
            mfc="white",
            mew=2,
            markersize=8,
            label="CUDA Graph replay",
        ),
        Line2D([], [], color=MUTED, linestyle="--", label="runtime allowance over fastest"),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=INK,
            mfc="none",
            markersize=14,
            label="chosen grouping",
        ),
    ]
    axis.legend(handles=handles, fontsize=8, frameon=False, loc="best")
    _style(axis)
    axis.set_xlabel("Runtime per call (µs, median and range)", color=INK)
    axis.set_ylabel("GPU energy per call (mJ, median and range)", color=INK)
    chosen = (
        " · ".join(f"{pct(t)}: {info[c]['candidate']}" for t, (_, c) in picks.items())
        or "none selected"
    )
    axis.set_title(
        f"{shape['workload']} {shape['shape']}: runtime vs energy ({shape['final_pass']} pass)\n"
        f"Lowest energy within the runtime allowance: {chosen}",
        fontsize=10,
        color=INK,
    )
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_index(shapes, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shapes = [s for s in shapes if any(r["energy_vs_best_full_pct"] != "" for r in s["selection"])]
    if not shapes:
        return False
    figure, axis = plt.subplots(figsize=(max(6, 1.3 * len(shapes) + 2), 4.8), layout="constrained")
    width = 0.8 / len(TOLERANCES)
    for si, shape in enumerate(shapes):
        for ti, (row, color) in enumerate(zip(shape["selection"], ALLOWANCE_COLORS)):
            if row["energy_vs_best_full_pct"] == "":
                continue
            value = 1 + row["energy_vs_best_full_pct"] / 100
            x = si + (ti - (len(TOLERANCES) - 1) / 2) * width
            axis.bar(
                x,
                value,
                width=width - 0.04,
                color=color,
                edgecolor="white",
                linewidth=2,
                label=f"best @ {row['allowance']}" if si == 0 else None,
            )
            if abs(value - 1) >= 0.02:
                axis.annotate(
                    f"{value:.2f}",
                    (x, value),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                    color=MUTED,
                )
    axis.axhline(1, color=INK, linewidth=1)
    tallest = max(
        1 + r["energy_vs_best_full_pct"] / 100
        for s in shapes
        for r in s["selection"]
        if r["energy_vs_best_full_pct"] != ""
    )
    axis.set_ylim(0, max(1.25, tallest * 1.15))
    axis.set_xticks(
        range(len(shapes)),
        [f"{s['workload']}\n{s['shape']}" for s in shapes],
        fontsize=8,
        color=INK,
    )
    axis.set_ylabel("Energy of best grouping ÷ best full fusion", color=INK)
    axis.set_title(
        "Below 1.0: a split saves energy over full fusion. At 1.0: full fusion is best.",
        fontsize=10,
        color=INK,
    )
    _style(axis)
    axis.grid(axis="x", visible=False)
    axis.legend(fontsize=8, frameon=False, ncols=len(TOLERANCES), loc="upper center")
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return True


def write_shape(shape_dir):
    shape = load_shape(shape_dir)
    _write_csv(shape_dir / "summary.csv", SUMMARY_FIELDS, shape["rows"])
    _write_csv(shape_dir / "selection.csv", SELECTION_FIELDS, shape["selection"])
    if shape["picks"]:
        plot_shape(shape, shape_dir / "runtime_vs_energy.png")
    return shape


def shape_dirs(results):
    """results/<workload>/<shape>/ folders holding planner evidence, in workload then size order."""

    def key(shape_dir):
        m, n = (int(v) for v in shape_dir.name.split("x"))
        return natural_key(shape_dir.parent.name), m, n

    return sorted((p.parent.parent for p in Path(results).glob("*/*/raw/decision.json")), key=key)


def _cell(row, problem=None):
    if not row["best"]:
        return f"— ({problem.split(':')[0]})" if problem else "—"
    flag = "" if row["same_in_both_passes"] != "no" else " *"
    saving = (
        f" ({row['energy_vs_best_full_pct']:+.1f}%)" if row["energy_vs_best_full_pct"] != "" else ""
    )
    return f"`{row['best']}`{saving}{flag}"


def write_index(results):
    """Rebuild results/README.md and the cross-workload tables from every measured shape."""
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    shapes = [load_shape(d) for d in shape_dirs(results)]
    _write_csv(
        results / "summary.csv",
        SUMMARY_FIELDS,
        [r for s in shapes for r in s["rows"] if r["pass"] == s["final_pass"]],
    )
    _write_csv(
        results / "selections.csv", SELECTION_FIELDS, [r for s in shapes for r in s["selection"]]
    )
    has_plot = plot_index(shapes, results / "energy_vs_full.png")
    measured = {}
    for s in shapes:
        measured.setdefault(s["workload"], []).append(s["shape"])
    lines = [
        "# Results",
        "",
        "Generated by `python main.py`; do not edit by hand. After a `git pull`, or if this "
        "file conflicts in a merge, "
        "run `python main.py summarize` to rebuild it from the saved data.",
        "",
        "## Workloads",
        "",
        "| Workload | Formula | Why splitting might win | Measured shapes |",
        "|---|---|---|---|",
    ]
    for name in workload_names():
        definition = get_definition(name)
        done = (
            ", ".join(f"[{label}]({name}/{label}/)" for label in measured.get(name, []))
            or "not run yet"
        )
        why = definition.why.replace("|", "\\|")
        lines.append(f"| {name} | `{definition.formula}` | {why} | {done} |")
    allowances = " | ".join(f"Best @ {pct(t)}" for t in TOLERANCES)
    lines += [
        "",
        "## Which grouping wins",
        "",
        "Best @ X% = the lowest-energy grouping whose runtime is within X% of the fastest "
        "grouping. The % in brackets is "
        "its energy relative to the best full-fusion candidate "
        "(negative means splitting saves energy). "
        "`*` means the first measurement pass picked something else. "
        "Planner status `validated` means a fresh second "
        f"run picked the same grouping at {pct(TOLERANCES[0])}.",
        "",
        f"| Workload | Shape | Planner @ {pct(TOLERANCES[0])} | {allowances} |",
        "|---|---|---|" + "---|" * len(TOLERANCES),
    ]
    for s in shapes:
        cells = " | ".join(_cell(r, s["problem"]) for r in s["selection"])
        lines.append(
            f"| {s['workload']} | [{s['shape']}]({s['workload']}/{s['shape']}/) "
            f"| {s['status']} | {cells} |"
        )
    if not shapes:
        lines.append("| — | — | — |" + " — |" * len(TOLERANCES))
    if has_plot:
        lines += ["", "![Energy of the best grouping vs full fusion](energy_vs_full.png)"]
    software = sorted({s["software"] for s in shapes})
    lines += [
        "",
        "## Files",
        "",
        "- `summary.csv`: every candidate of every shape (final pass). Columns: runtime (µs) "
        "and GPU energy (mJ) medians with min/max over rounds; `power_W` = energy ÷ runtime "
        "(average power); `*_vs_full` = ratio to full fusion in the same execution mode "
        "(below 1 is better); `edp` = energy × runtime; `kernels` = kernel "
        "launches per call; `best_at_*` marks the chosen grouping.",
        "- `selections.csv`: the chosen grouping at each allowance, with its slowdown and "
        "energy change.",
        "- `<workload>/<shape>/`: the same tables for one shape (both passes), "
        "`runtime_vs_energy.png`, and `raw/` "
        "planner evidence.",
        "- `../archive/results/`: earlier per-person runs (v1–v7), kept for reference.",
        "",
        "Measured on: " + ("; ".join(software) if software else "nothing yet") + ".",
    ]
    if len(software) > 1:
        lines.append(
            "**Warning:** rows were measured with different GPUs or PyTorch versions; "
            "compare winners, not absolute numbers."
        )
    (results / "README.md").write_text("\n".join(lines) + "\n")
    return shapes
