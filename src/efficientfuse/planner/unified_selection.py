"""Select between frozen planner and stock routes using the same latency bound."""

from decimal import Decimal
from statistics import median

from efficientfuse.records import summarize_candidate, validate_report
from .identity import stable_environment
from .select import _candidate_checks, _identity_checks

VALIDATION_ROUNDS = 10
RULE = "unified-global-runtime-5pct-frozen-per-family-v1"


def eligible(rows):
    fastest = min(rows, key=lambda cid: (rows[cid]["seconds"], cid))
    limit = Decimal(str(rows[fastest]["seconds"])) * Decimal("1.05")
    return fastest, float(limit), sorted(
        cid for cid, row in rows.items() if Decimal(str(row["seconds"])) <= limit
    )


def freeze(rows):
    fastest, limit, feasible = eligible(rows)
    picks = {}
    for family in ("planner", "stock"):
        picks[family] = min(
            (cid for cid in feasible if rows[cid]["family"] == family),
            key=lambda cid: (rows[cid]["joules"], rows[cid]["seconds"], cid),
            default=None,
        )
    return {"picks": picks, "fastest_id": fastest, "runtime_limit_seconds": limit,
            "eligible_ids": feasible, "rows": rows}


def deploy(frozen, fresh_rows):
    """Return the frozen route to cache, independent of the energy-win verdict."""
    fastest, limit, feasible = eligible(fresh_rows)
    planner, stock = (frozen["picks"][family] for family in ("planner", "stock"))
    planner_ok, stock_ok = planner in feasible, stock in feasible
    result = {"fastest_id": fastest, "runtime_limit_seconds": limit, "eligible_ids": feasible,
              "rows": fresh_rows, "frozen_eligible": {"planner": planner_ok, "stock": stock_ok},
              "paired": None, "selected_id": None, "status": "inconclusive", "verdict": "inconclusive"}

    def choose(cid, verdict, reason):
        return {**result, "status": "validated", "selected_id": cid,
                "verdict": verdict, "reason": reason}

    if planner_ok and stock_ok:
        p, s = (fresh_rows[cid]["round_joules"] for cid in (planner, stock))
        if len(p) != VALIDATION_ROUNDS or len(s) != VALIDATION_ROUNDS:
            raise ValueError("Ten paired energy windows are required")
        savings = sorted(100 * (1 - a / b) for a, b in zip(p, s))
        low, high = savings[1], savings[-2]
        result["paired"] = {"median_pct": median(savings), "interval_pct": [low, high],
                            "lower_energy_rounds": sum(value > 0 for value in savings),
                            "pairs": len(savings)}
        if low > 0:
            return choose(planner, "planner_energy_win", "Planner energy interval is entirely above zero")
        if high < 0:
            return choose(stock, "stock_energy_win", "Planner energy interval is entirely below zero")
        return choose(stock, "inconclusive", "Paired energy interval includes zero; eligible stock deploys")

    if stock_ok:
        return choose(stock, "stock_latency" if not any(
            fresh_rows[cid]["family"] == "planner" for cid in feasible
        ) else "inconclusive", "Frozen stock route stayed eligible; no eligible frozen planner comparison")

    if planner_ok and all(fresh_rows[cid]["family"] != "stock" for cid in feasible):
        return choose(planner, "planner_latency", "No stock implementation met the validation runtime limit")

    result["reason"] = ("Frozen stock route did not qualify and another eligible stock route "
                        "was outside the frozen comparison" if planner_ok else
                        "Neither frozen route met the validation runtime limit")
    return result


def _stock_checks(report, entry, route):
    device = f"cuda:{report['environment']['device']['logical_index']}"
    config = report["config"]
    slots = {(p.get("measurement_pass"), p.get("round_index")) for p in entry["preparations"]}
    if len(entry["preparations"]) != 2 * config["rounds"] or slots != {
        (kind, index) for kind in ("timing", "energy") for index in range(config["rounds"])
    }:
        raise ValueError(f"{route['id']}: missing stock preparation evidence")
    for prep in entry["preparations"]:
        compile = prep["compilation"]
        correct = prep["correctness"]
        if (prep["graph_fingerprint"] != report["metadata"]["graph_fingerprint"]
                or prep["device"] != device or prep["requested_groups"] != 1
                or compile["backend"] != "inductor" or compile["mode"] != route["stock_mode"]
                or compile["options"] != route["options"] or compile["explicit_replay"]
                or compile["torch_version"] != report["environment"]["versions"]["torch"]
                or compile["cuda_build"] != report["environment"]["cuda_build"]
                or correct["status"] != "passed" or correct["rtol"] != config["rtol"]
                or correct["atol"] != config["atol"]
                or {c["inputs"] for c in correct["checks"]} != {"original", "changed"}
                or prep["profiling"]["replay_check"] != "passed"):
            raise ValueError(f"{route['id']}: incompatible stock preparation")


def report_rows(report, *, validation=False):
    """Derive metrics from raw trials and reject incomplete or mismatched comparisons."""
    validate_report(report)
    if report["scope"] != "gpu" or not report["complete"]:
        raise ValueError("Requires every scheduled GPU slot")
    _identity_checks(report)
    identity = report["metadata"]["planner_identity"]
    if identity["policy"]["unified_rule"] != RULE:
        raise ValueError("Unknown unified selection rule")
    config = report["config"]
    rounds = config["rounds"]
    if (rounds != (VALIDATION_ROUNDS if validation else identity["policy"]["screen_rounds"])
            or config["seed"] != identity["experiment"]["seed"] + int(validation)
            or rounds < 3 or config["allow_cpu"]):
        raise ValueError("Unexpected screening or validation measurement configuration")
    rows = {}
    missing = []
    for route in identity["candidates"]:
        cid = route["id"]
        entry = report["candidates"][cid]
        metrics = summarize_candidate(entry, rounds, gpu_run=True)
        if not metrics["eligible_for_selection"]:
            missing.append(cid)
            continue
        if any(t["elapsed_seconds"] < config["window_seconds"]
               or t["end_monotonic_seconds"] <= t["start_monotonic_seconds"]
               for t in entry["trials"]):
            raise ValueError(f"{cid}: invalid window duration")
        family = "stock" if "stock_mode" in route else "planner"
        if family == "stock":
            _stock_checks(report, entry, route)
        else:
            _candidate_checks(report, entry, route["partition"], route["mode"])
        energy = sorted((t["round_index"], t["energy_joules_per_execution"])
                        for t in entry["trials"] if t["kind"] == "energy")
        rows[cid] = {"family": family, "seconds": metrics["timing"]["median"],
                     "joules": metrics["energy"]["median"],
                     "round_joules": [value for _, value in energy]}
    if missing:
        raise ValueError("Missing or invalid measurements for " + ", ".join(missing))
    return rows


def validate_unified(initial, fresh):
    try:
        frozen = freeze(report_rows(initial))
        rows = report_rows(fresh, validation=True)
        if (not initial.get("run_id") or initial["run_id"] == fresh["run_id"]
                or initial["metadata"] != fresh["metadata"]
                or initial["energy_identity"] != fresh["energy_identity"]
                or stable_environment(initial["environment"]) != stable_environment(fresh["environment"])
                or {k: v for k, v in initial["config"].items() if k not in ("rounds", "seed")}
                != {k: v for k, v in fresh["config"].items() if k not in ("rounds", "seed")}
                or max(t["end_monotonic_seconds"] for e in initial["candidates"].values()
                       for t in e["trials"]) >=
                min(t["start_monotonic_seconds"] for e in fresh["candidates"].values()
                    for t in e["trials"])):
            raise ValueError("Validation did not use fresh windows on the same GPU and protocol")
        return {**deploy(frozen, rows), "frozen": frozen}
    except (ValueError, TypeError, KeyError, ArithmeticError, AttributeError) as error:
        return {"status": "incomplete", "verdict": "incomplete", "reason": str(error),
                "selected_id": None}
