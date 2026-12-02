"""Planner verdict: which method uses the least GPU energy at each runtime allowance.

The verdict pools both measurement passes (initial and fresh validation, 2 x rounds energy
samples per candidate) and compares candidates with paired statistics. Candidates measured in
the same round run back to back, so the per-round energy ratio of two candidates cancels slow
drift such as GPU temperature. For each allowance:

1. Feasible = pooled median runtime within (1 + allowance) x the fastest candidate's.
2. Lowest = the feasible candidate with the lowest pooled median energy; Split = the feasible
   split (partial or separate grouping) with the lowest pooled median energy.
3. Reference = the best feasible full-fusion candidate in the same execution mode as Split
   (so the grouping effect is not confused with the replay effect), else the best full fusion.
   `ratio` = paired energy ratio Split / Reference, reported for every case.
4. If Lowest is Split, the ratio is below 1 - MIN_EFFECT with the whole 95% bootstrap interval
   below 1, and Split is lower in each pass on its own, the split wins: "partial wins" /
   "separate wins". Otherwise full fusion is chosen ("full fusion wins"; "tie" when the split
   was lowest but not significantly).

The execution mode gets the same test: replay wins only if it is significantly lower than
ordinary launch of the same grouping. This module does not import PyTorch.
"""

import random
import statistics

MIN_EFFECT = 0.01  # smaller energy differences are treated as ties
CONFIDENCE = 0.95
RESAMPLES = 4000
SEED = 20261201


def samples(report):
    """candidate id -> {round_index: (seconds, joules)} from valid trials."""
    out = {}
    for cid, entry in report["candidates"].items():
        rounds = {}
        for trial in entry["trials"]:
            if trial["status"] != "ok":
                continue
            slot = rounds.setdefault(trial["round_index"], [None, None])
            if trial["kind"] == "timing":
                slot[0] = trial["seconds_per_execution"]
            elif trial["kind"] == "energy":
                slot[1] = trial["energy_joules_per_execution"]
        out[cid] = {r: tuple(v) for r, v in rounds.items() if None not in v}
    return out


def _pooled(passes, cid, index):
    return [v[index] for p in passes for v in p.get(cid, {}).values()]


def paired_ratio(passes, a, b):
    """Energy ratio a / b per (pass, round): median, bootstrap CI, and median per pass."""
    per_pass = []
    for p in passes:
        common = sorted(set(p.get(a, {})) & set(p.get(b, {})))
        per_pass.append([p[a][r][1] / p[b][r][1] for r in common])
    flat = [x for ratios in per_pass for x in ratios]
    if not flat:
        return None
    rng = random.Random(SEED)
    boots = []
    for _ in range(RESAMPLES):
        draw = [x for ratios in per_pass if ratios for x in rng.choices(ratios, k=len(ratios))]
        boots.append(statistics.median(draw))
    boots.sort()
    tail = (1 - CONFIDENCE) / 2
    return {
        "median": statistics.median(flat),
        "low": boots[int(tail * RESAMPLES)],
        "high": boots[int((1 - tail) * RESAMPLES) - 1],
        "per_pass": [statistics.median(r) if r else None for r in per_pass],
    }


def significant(ratio):
    """True if `a` uses significantly less energy than `b` (ratio a/b)."""
    return bool(
        ratio
        and ratio["high"] < 1
        and ratio["median"] <= 1 - MIN_EFFECT
        and all(x is not None and x < 1 for x in ratio["per_pass"])
    )


def decide(reports, info, tolerances):
    """reports: [initial, validation] (or one); info: describe() output. Returns one row per
    allowance: verdict, chosen candidate, lowest candidate, effect sizes and intervals."""
    passes = [samples(r) for r in reports]
    ids = [c for c in info if all(c in p and len(p[c]) >= 3 for p in passes)]
    seconds = {c: statistics.median(_pooled(passes, c, 0)) for c in ids}
    joules = {c: statistics.median(_pooled(passes, c, 1)) for c in ids}
    fastest = min(ids, key=lambda c: (seconds[c], c))
    # Allowance-free comparison for reporting: best split vs best full fusion in its mode.
    all_splits = [c for c in ids if info[c]["category"] in ("partial", "separate")]
    overall = {"split": None, "reference": None, "ratio": None}
    if all_splits:
        best = min(all_splits, key=lambda c: (joules[c], seconds[c], c))
        same = [
            c
            for c in ids
            if info[c]["category"] == "full" and info[c]["mode"] == info[best]["mode"]
        ]
        if same:
            ref = min(same, key=lambda c: (joules[c], c))
            overall = {"split": best, "reference": ref, "ratio": paired_ratio(passes, best, ref)}
    rows = []
    for tolerance in tolerances:
        feasible = [c for c in ids if seconds[c] <= seconds[fastest] * (1 + tolerance)]
        lowest = min(feasible, key=lambda c: (joules[c], seconds[c], c))
        fulls = [c for c in feasible if info[c]["category"] == "full"]
        splits = [c for c in feasible if info[c]["category"] in ("partial", "separate")]
        split = min(splits, key=lambda c: (joules[c], seconds[c], c)) if splits else None
        reference, ratio = None, None
        if fulls:
            anchor = split or lowest
            same_mode = [c for c in fulls if info[c]["mode"] == info[anchor]["mode"]]
            reference = min(same_mode or fulls, key=lambda c: (joules[c], c))
            ratio = paired_ratio(passes, split, reference) if split else None
        category = info[lowest]["category"]
        if category == "full":
            verdict, chosen = "full fusion wins", lowest
        elif category == "eager":
            verdict, chosen = "eager wins", lowest
        elif reference is None:
            verdict, chosen = f"{category} wins (full fusion too slow)", lowest
        elif lowest == split and significant(ratio):
            verdict, chosen = f"{category} wins", lowest
        else:
            verdict, chosen = "tie: full fusion is enough", reference
        # Execution mode: is replay significantly better than ordinary launch, same grouping?
        twin = chosen.rsplit("_", 1)[0] + ("_launch" if chosen.endswith("_graph") else "_graph")
        mode_ratio = None
        if info[chosen]["category"] != "eager" and twin in ids:
            graph, launch = (chosen, twin) if chosen.endswith("_graph") else (twin, chosen)
            mode_ratio = paired_ratio(passes, graph, launch)
        rows.append(
            {
                "tolerance": tolerance,
                "verdict": verdict,
                "chosen": chosen,
                "lowest": lowest,
                "split": split,
                "reference": reference,
                "fastest": fastest,
                "ratio": ratio,
                "replay_vs_ordinary": mode_ratio,
                "overall": overall,
                "replay_significant": significant(mode_ratio),
                "seconds": seconds,
                "joules": joules,
            }
        )
    return rows
