"""Portable graph records. Live FX modules belong in capture.py, not here.

A captured workload is a sequence of ATen operations in execution order. Operations are grouped
into stages (for a model layer: its submodules, such as attention or the feed-forward block), and
a grouping of the workload is a set of cuts between consecutive stages.
"""

from dataclasses import dataclass
import hashlib
import json


@dataclass(frozen=True)
class ValueRef:
    """A reference to a graph input or an earlier operation, not its tensor value."""

    id: str


@dataclass(frozen=True)
class ConstantRef:
    """A reference to a fixed tensor owned by the workload (a weight or buffer)."""

    name: str


def argument_to_dict(value):
    if isinstance(value, ValueRef):
        return {"ref": value.id}
    if isinstance(value, ConstantRef):
        return {"const": value.name}
    if isinstance(value, tuple):
        return [argument_to_dict(item) for item in value]
    return value


def references(value):
    """Every ValueRef inside an argument, including nested lists such as torch.cat inputs."""
    if isinstance(value, ValueRef):
        yield value.id
    elif isinstance(value, tuple):
        for item in value:
            yield from references(item)


@dataclass(frozen=True)
class InputBinding:
    id: str
    name: str


@dataclass(frozen=True)
class Constant:
    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class Operation:
    id: str
    kind: str  # short ATen name, e.g. "linear" or "layer_norm"
    target: str  # full ATen target, e.g. "aten.linear.default"
    args: tuple = ()
    kwargs: tuple[tuple[str, object], ...] = ()

    @property
    def dependencies(self) -> tuple[str, ...]:
        values = (*self.args, *(value for _, value in self.kwargs))
        return tuple(dict.fromkeys(ref for value in values for ref in references(value)))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "target": self.target,
            "args": [argument_to_dict(value) for value in self.args],
            "kwargs": {name: argument_to_dict(value) for name, value in self.kwargs},
        }


@dataclass(frozen=True)
class Stage:
    """Consecutive operations that are always compiled together, e.g. one submodule."""

    id: str
    name: str
    op_ids: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "op_ids": list(self.op_ids)}


@dataclass(frozen=True)
class NormalizedGraph:
    inputs: tuple[InputBinding, ...]
    operations: tuple[Operation, ...]
    output: ValueRef
    stages: tuple[Stage, ...] = ()  # empty = one stage per operation
    constants: tuple[Constant, ...] = ()
    schema_version: int = 2

    def __post_init__(self):
        if not self.stages:
            seen, stages = {}, []
            for i, op in enumerate(self.operations):
                seen[op.kind] = seen.get(op.kind, 0) + 1
                name = op.kind if seen[op.kind] == 1 else f"{op.kind}#{seen[op.kind]}"
                stages.append(Stage(f"stage_{i}", name, (op.id,)))
            object.__setattr__(self, "stages", tuple(stages))

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "inputs": [{"id": item.id, "name": item.name} for item in self.inputs],
            "constants": [
                {"name": c.name, "shape": list(c.shape), "dtype": c.dtype} for c in self.constants
            ],
            "operations": [operation.to_dict() for operation in self.operations],
            "stages": [stage.to_dict() for stage in self.stages],
            "output": argument_to_dict(self.output),
        }

    @property
    def fingerprint(self) -> str:
        """Graph identity only; input/device/compiler identity is separate."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode()).hexdigest()
