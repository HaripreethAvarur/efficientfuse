"""Structural checks on a captured graph, using metadata only (no PyTorch import).

Any ATen operation is allowed; TorchInductor decides how to compile it. What must hold is the
structure the partitioner relies on: operations in execution order, every dependency defined
earlier, and stages that split the operations into consecutive, non-empty runs.
"""

import math

from .ir import ConstantRef, NormalizedGraph, ValueRef


class UnsupportedGraphError(ValueError):
    """A workload cannot be captured or partitioned."""


def _check_constant(value, op_id):
    if isinstance(value, (ValueRef, ConstantRef)) or value is None:
        return
    if isinstance(value, tuple):
        for item in value:
            _check_constant(item, op_id)
        return
    if type(value) not in (int, float, bool, str):
        raise UnsupportedGraphError(f"{op_id}: unsupported argument {type(value).__name__}")
    if type(value) is float and not math.isfinite(value):
        raise UnsupportedGraphError(f"{op_id}: nonfinite constants are not supported")


def validate_graph(graph: NormalizedGraph) -> None:
    if graph.schema_version != 2:
        raise UnsupportedGraphError("Unsupported graph schema version")
    if not graph.inputs or not graph.operations:
        raise UnsupportedGraphError("Expected inputs and at least one operation")
    ids = [item.id for item in graph.inputs] + [op.id for op in graph.operations]
    names = [item.name for item in graph.inputs]
    if len(set(ids)) != len(ids) or len(set(names)) != len(names):
        raise UnsupportedGraphError("Graph IDs and input names must be unique")
    constants = {c.name for c in graph.constants}
    known = {item.id for item in graph.inputs}
    for op in graph.operations:
        if not set(op.dependencies) <= known:
            raise UnsupportedGraphError(f"{op.id}: unknown or forward dependency")
        if len(dict(op.kwargs)) != len(op.kwargs):
            raise UnsupportedGraphError(f"{op.id}: duplicate keyword argument")
        for value in (*op.args, *(v for _, v in op.kwargs)):
            _check_constant(value, op.id)
            if isinstance(value, ConstantRef) and value.name not in constants:
                raise UnsupportedGraphError(f"{op.id}: unknown constant {value.name}")
        known.add(op.id)
    order = [op.id for op in graph.operations]
    flattened = [op_id for stage in graph.stages for op_id in stage.op_ids]
    if flattened != order or any(not stage.op_ids for stage in graph.stages):
        raise UnsupportedGraphError("Stages must split the operations into consecutive runs")
    if len({stage.id for stage in graph.stages}) != len(graph.stages):
        raise UnsupportedGraphError("Stage IDs must be unique")
    if not isinstance(graph.output, ValueRef) or graph.output.id not in set(order):
        raise UnsupportedGraphError("Expected one tensor output produced by an operation")
