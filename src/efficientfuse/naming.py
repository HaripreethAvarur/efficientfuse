"""Readable grouping names. Raw records keep internal IDs (p01, p0110, ...).

full = every stage compiled together; separate = every stage on its own; anything else lists its
groups in brackets, e.g. [attention+intermediate][output].
"""

# Aliases accepted by select_partitions for three-stage workloads (cut bit 1 = split).
GROUPING_NAMES = {"p00": "full", "p01": "first_pair", "p10": "last_pair", "p11": "separate"}
GROUPING_IDS = {name: partition_id for partition_id, name in GROUPING_NAMES.items()}


def grouping_name(cuts, stage_names):
    cuts = tuple(cuts)
    if not any(cuts):
        return "full"
    if all(cuts):
        return "separate"
    groups, current = [], [stage_names[0]]
    for bit, name in zip(cuts, stage_names[1:]):
        if bit:
            groups.append(current)
            current = [name]
        else:
            current.append(name)
    groups.append(current)
    return "".join("[" + "+".join(group) + "]" for group in groups)
