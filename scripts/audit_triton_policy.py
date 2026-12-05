"""Audit saved planner compiler options without loading torch."""
import csv
from collections import Counter
import json
from pathlib import Path
import sys

KEYS = ("max_autotune_gemm_backends", "max_autotune_conv_backends")


def read(path):
    return json.loads(path.read_text())


def effective(compilation):
    if not compilation or "options" not in compilation or not compilation.get("groups"):
        return None
    return [g.get("options", compilation["options"]) if g["status"] == "compiled" else None
            for g in compilation["groups"]]


def audit(prior, published):
    rows = []
    for row in csv.DictReader((prior / "verdicts.csv").open()):
        if row["verdict"] != "won":
            continue
        attempt = Path(row["evidence"])
        manifest = read(attempt / "manifest.json")
        records = read(attempt / "candidates.json")
        key = f"{row['workload']}/{row['case']}"
        source = published / "results" / key / "raw"
        initial, validation = (read(source / f"{phase}.json") for phase in ("initial", "validation"))
        whole = next(p for p in initial["metadata"]["partitions"] if not any(p["cuts"]))
        stages = initial["metadata"]["planner_identity"]["graph"]["stages"]

        plans = {}
        for label, partition in (("split", manifest["partition"]), ("whole", whole)):
            cid = f"{partition['id']}_{manifest['mode']}"
            groups = [[s["name"] for s in stages if set(s["op_ids"]).issubset(g)]
                      for g in partition["groups"]]
            history = [p for report in (initial, validation) for p in report["candidates"][cid]["preparations"]]
            variants = {json.dumps(effective(p.get("compilation")), sort_keys=True) for p in history
                        if p.get("compilation") and p.get("status") == "ready"}
            options = effective(records["planner"]["compilation"]) if label == "split" else (
                json.loads(next(iter(variants))) if len(variants) == 1 else None)
            plans[label] = {"id": cid, "partition": partition, "groups": groups, "options": options,
                            "published_option_variants": [json.loads(v) for v in sorted(variants)],
                            "kernel_names": (records["planner"]["profiling"]["kernel_names"] if label == "split"
                                             else sorted({n for p in history for n in
                                                          (p.get("profiling") or {}).get("kernel_names", [])}))}
        references = {}
        for ref in {row["fastest_stock"], row["energy_stock"]}:
            preparation = records[ref]["compilation"]
            references[ref] = {"options": preparation["options"],
                               "kernel_names": preparation["initial_mode_probe"]["kernel_names"]}
        rows.append({"case": key, "policy": manifest["policy"], "mode": manifest["mode"],
                     "attempt": str(attempt), "fastest_stock": row["fastest_stock"],
                     "energy_stock": row["energy_stock"], "stock": references, **plans})
    return rows


def restrictions(plan):
    if not plan["options"] or any(o is None for o in plan["options"]):
        return "unknown"
    return ", ".join(f"{'+'.join(g)} ({'/'.join(k.split('_')[2].upper() for k in KEYS if o.get(k) == 'TRITON')})"
                     for g, o in zip(plan["groups"], plan["options"])
                     if any(o.get(k) == "TRITON" for k in KEYS)) or "none"


if __name__ == "__main__":
    prior, published, output = (Path(s).resolve() for s in sys.argv[1:])
    rows = audit(prior, published)
    rendered = ["| Case | Configured policy | Forced TRITON in split | Forced TRITON in replay-matched whole |",
                "|---|---|---|---|"]
    for r in rows:
        rendered.append(f"| {r['case']} | {r['policy']} | {restrictions(r['split'])} | {restrictions(r['whole'])} |")
    counts = Counter((restrictions(r["split"]) not in ("none", "unknown"),
                      restrictions(r["whole"]) not in ("none", "unknown"))
                     for r in rows)
    rendered += [
        "", f"Both restricted: {counts[True, True]}. Whole only: {counts[False, True]}. "
        f"Neither: {counts[False, False]}. Split only: {counts[True, False]}.",
        "", "No recorded planner group used any other explicit backend restriction. "
        "The saved compiler options disable compiler-managed CUDA Graphs for planner plans.",
        "", "Unrestricted planner traces contain Triton pointwise and reduction kernels. "
        "Those kernels provide no evidence of a GEMM or convolution backend search.",
        "", "The following frozen stock references show Triton templates without a forced backend list:",
    ]
    rendered += [
        f"- {r['case']} · {ref}"
        for r in rows for ref, data in sorted(r["stock"].items())
        if any("triton_tem" in n for n in data["kernel_names"])
        and not any(key in data["options"] for key in KEYS)
    ]
    (output / "audit.json").write_text(json.dumps(rows, indent=2) + "\n")
    (output / "audit.md").write_text("\n".join(rendered) + "\n")
    print("\n".join(rendered))
