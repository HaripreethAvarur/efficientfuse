#!/usr/bin/env python3
"""Render the published figures using only the compact CSVs in this folder."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
PLANNER = "#087C72"
STOCK = "#354B8C"
GRAY = "#657383"
MODES = {
    "stock_default": ("default", "o"),
    "stock_reduce_overhead": ("reduce-overhead", "s"),
    "stock_max_autotune": ("max-autotune", "^"),
    "stock_max_autotune_no_cudagraphs": ("max-autotune-no-cudagraphs", "D"),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.labelcolor": "#25354A", "text.color": "#182537",
    "xtick.color": "#435467", "ytick.color": "#435467", "axes.edgecolor": "#B0BCC8",
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def point(row):
    return float(row["runtime_us"]), float(row["energy_mj"])


def interval(values):
    lo, hi = min(values), max(values)
    pad = max(hi - lo, hi * .08) * .13
    return max(0, lo - pad), hi + pad


def draw_case(winner, rows):
    screening = [r for r in rows if r["pass"] == "original_screening" and r["runtime_us"]]
    validation = [r for r in rows if r["headline"] == "yes" and r["runtime_us"]]
    coordinates = [point(r) for r in screening + validation]
    xlim = interval([p[0] for p in coordinates] + [float(winner["validation_runtime_limit_us"])])
    ylim = interval([p[1] for p in coordinates])
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 6.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.977, top=.77, bottom=.365, wspace=.16)
    fig.text(.085, .94, f'{winner["workload"]} / {winner["case"]}', fontsize=19, weight="bold")
    fig.text(.085, .891, f'{winner["dtype"]} {winner["input_shape"]}   •   A40   •   {winner["grouping_type"]}',
             color=GRAY)
    for ax, subset, title in zip(axes, (screening, validation),
                                ("Original screening · 5 rounds", "Headline validation · 10 paired rounds")):
        ax.set_title(title, loc="left", fontweight="bold", pad=12)
        ax.set(xlim=xlim, ylim=ylim, xlabel="Runtime (µs/call)")
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.grid(color="#E9EDF2", linewidth=.8, zorder=0)
        handles = []
        for row in sorted(subset, key=lambda r: (r["implementation"] != "planner", r["candidate_id"])):
            cid = row["candidate_id"]
            if row["implementation"] == "planner":
                label = f'EfficientFuse · {row["policy_label"]}'
                marker, color = "*", PLANNER
            else:
                name, marker = MODES[cid]
                label, color = f"Stock · {name}", STOCK
                if title.startswith("Headline"):
                    roles = []
                    if cid == winner["fastest_stock_candidate_id"]:
                        roles.append("fastest")
                    if cid == winner["stock_candidate_id"]:
                        roles.append("lowest-energy eligible")
                    label += f' ({", ".join(roles)})'
            outline = marker in {"D", "s"}
            handles.append(ax.scatter(*point(row), label=label, marker=marker,
                                      s=200 if marker == "*" else 105 if outline else 48,
                                      facecolors="none" if outline else color,
                                      edgecolors=color if outline else "white",
                                      linewidths=1.25 if outline else .7, zorder=4 if outline else 5))
        if title.startswith("Headline"):
            limit = float(winner["validation_runtime_limit_us"])
            handles.append(ax.axvline(limit, linestyle="--", color="#8B5C21", linewidth=1.3,
                                     label=f"5% runtime limit · {limit:.2f} µs"))
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-.02, -.24), frameon=False,
                  fontsize=8.3, labelspacing=.62, borderaxespad=0, handletextpad=.65)
    axes[0].set_ylabel("GPU energy (mJ/call)")
    saving, lo, hi = (float(winner[k]) for k in ("paired_saving_pct", "ci_low_pct", "ci_high_pct"))
    fig.text(.085, .063, f'Paired saving vs eligible stock   {saving:+.2f}%  '
             f'  [95% interval {lo:+.2f}%, {hi:+.2f}%]   ·   '
             f'{winner["lower_energy_rounds"]}/{winner["paired_rounds"]} rounds lower',
             color="#193C3A", fontsize=10, weight="bold")
    fig.savefig(ROOT / winner["workload"] / winner["case"] / "runtime_vs_energy.png", dpi=160)
    plt.close(fig)


def draw_overview(rows):
    colors = {"relaxed": PLANNER, "unrestricted": STOCK}
    ordered = sorted(rows, key=lambda r: float(r["paired_saving_pct"]), reverse=True)
    fig, ax = plt.subplots(figsize=(13, 8))
    fig.subplots_adjust(left=.215, right=.775, top=.824, bottom=.125)
    fig.text(.055, .937, "GPU energy savings versus eligible stock torch.compile", fontsize=21, weight="bold")
    fig.text(.055, .895, "13 preselected wins on NVIDIA A40  •  10 paired validation rounds per case",
             fontsize=11, color=GRAY)
    ax.axvline(0, color="#7B8796", linewidth=1.1, zorder=2)
    ax.xaxis.grid(color="#E9EDF2", linewidth=.8, zorder=0)
    ax.set_xlabel("Paired GPU energy saving (%)")
    ax.set_xlim(-5, max(float(r["ci_high_pct"]) for r in ordered) + 5)
    ax.set_yticks(range(len(ordered)), [f'{r["workload"]} / {r["case"]}' for r in ordered])
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_ylim(len(ordered) - .4, -.7)
    for i, r in enumerate(ordered):
        value, lo, hi = (float(r[k]) for k in ("paired_saving_pct", "ci_low_pct", "ci_high_pct"))
        color = colors[r["policy_category"]]
        ax.errorbar(value, i, xerr=[[value-lo], [hi-value]], color=color,
                    fmt="o" if r["policy_category"] == "relaxed" else "s",
                    markersize=6.5, capsize=3.5, elinewidth=1.6, zorder=3)
        ax.text(1.035, i, f"{value:5.2f}%  [{lo:.2f}, {hi:.2f}]",
                transform=ax.get_yaxis_transform(), va="center", fontsize=9, color="#283C51")
    ax.text(1.035, 1.03, "Median [95% interval]", transform=ax.transAxes, weight="bold", fontsize=9)
    fig.legend(handles=[
        Line2D([], [], color=PLANNER, marker="o", linestyle="none", label="Forced lists relaxed (9)"),
        Line2D([], [], color=STOCK, marker="s", linestyle="none", label="Restriction never activated (4)"),
    ], loc="lower center", bbox_to_anchor=(.49, .015), ncol=2, frameon=False)
    fig.savefig(ROOT / "overview.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    winners = read_csv(ROOT / "winners.csv")
    for winner in winners:
        draw_case(winner, read_csv(ROOT / winner["workload"] / winner["case"] / "readings.csv"))
    draw_overview(winners)
