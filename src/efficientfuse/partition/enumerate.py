"""Enumerate every grouping of a workload's stages. This module does not import PyTorch.

A grouping is one 0/1 cut bit per boundary between consecutive stages (1 = compile the stages on
either side separately). A workload with S stages therefore has 2^(S-1) groupings, from full
fusion (all bits 0) to fully separate (all bits 1).
"""

from dataclasses import dataclass
from itertools import product

from efficientfuse.graph.ir import NormalizedGraph
from efficientfuse.graph.validate import validate_graph
from efficientfuse.naming import GROUPING_IDS


class SearchSpaceTooLarge(ValueError):
    """Fail explicitly instead of silently truncating an exhaustive search."""


@dataclass(frozen=True)
class PartitionSpec:
    graph_fingerprint: str
    cuts: tuple[int, ...]
    groups: tuple[tuple[str, ...], ...]  # operation IDs compiled together, in order

    @property
    def id(self) -> str:
        return "p" + "".join(str(bit) for bit in self.cuts) if self.cuts else "p_single"

    @property
    def key(self) -> str:
        return f"{self.graph_fingerprint}:{self.id}"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "graph_fingerprint": self.graph_fingerprint,
            "cuts": list(self.cuts),
            "groups": [list(group) for group in self.groups],
        }


def groups_from_cuts(stages, cuts: tuple[int, ...]) -> tuple[tuple[str, ...], ...]:
    """Operation IDs per group. `stages` is a sequence of operation-ID tuples."""
    stages = tuple(tuple(stage) for stage in stages)
    if not stages or any(not stage for stage in stages):
        raise ValueError("Expected a nonempty sequence of nonempty stages")
    flattened = [op_id for stage in stages for op_id in stage]
    if len(set(flattened)) != len(flattened):
        raise ValueError("Operation IDs must be unique")
    if len(cuts) != len(stages) - 1 or any(
        type(bit) is not int or bit not in (0, 1) for bit in cuts
    ):
        raise ValueError("Expected one 0/1 cut bit per stage boundary")
    groups = [list(stages[0])]
    for cut, stage in zip(cuts, stages[1:]):
        if cut:
            groups.append(list(stage))
        else:
            groups[-1].extend(stage)
    return tuple(tuple(group) for group in groups)


def _stage_ops(graph: NormalizedGraph):
    return tuple(stage.op_ids for stage in graph.stages)


def validate_partition(graph: NormalizedGraph, partition: PartitionSpec) -> None:
    validate_graph(graph)
    if partition.graph_fingerprint != graph.fingerprint:
        raise ValueError("Partition belongs to a different graph")
    if partition.groups != groups_from_cuts(_stage_ops(graph), partition.cuts):
        raise ValueError("Partition groups do not match their cuts and stages")


def enumerate_partitions(
    graph: NormalizedGraph, *, max_partitions: int = 256
) -> tuple[PartitionSpec, ...]:
    validate_graph(graph)
    if type(max_partitions) is not int or max_partitions < 1:
        raise ValueError("max_partitions must be a positive integer")
    gaps = len(graph.stages) - 1
    if gaps >= max_partitions.bit_length() or (1 << gaps) > max_partitions:
        raise SearchSpaceTooLarge(
            f"{len(graph.stages)} stages give 2**{gaps} groupings; the limit is {max_partitions}. "
            "Use coarser stages for this workload."
        )
    stages, fingerprint = _stage_ops(graph), graph.fingerprint
    return tuple(
        PartitionSpec(fingerprint, cuts, groups_from_cuts(stages, cuts))
        for cuts in product((0, 1), repeat=gaps)
    )


def select_partitions(partitions, names=None):
    """Keep only the requested partitions, given as IDs (p01) or aliases (first_pair)."""
    if not names:
        return tuple(partitions)
    wanted = [GROUPING_IDS.get(name, name) for name in names]
    by_id = {p.id: p for p in partitions}
    unknown = [name for name, pid in zip(names, wanted) if pid not in by_id]
    if unknown:
        raise ValueError(
            f"Unknown partitions {unknown}; choose from {sorted(by_id)} or {sorted(GROUPING_IDS)}"
        )
    return tuple(by_id[pid] for pid in dict.fromkeys(wanted))
