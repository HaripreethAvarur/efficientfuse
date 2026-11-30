"""Build independent FX group callables and an explicit ordered binding plan."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from efficientfuse.graph.capture import CapturedGraph
from efficientfuse.graph.ir import InputBinding
from .enumerate import PartitionSpec, validate_partition

if TYPE_CHECKING:
    from torch.fx import GraphModule


@dataclass(frozen=True)
class GroupBindings:
    node_ids: tuple[str, ...]
    input_ids: tuple[str, ...]
    output_id: str
    # Every value later groups need. Usually just output_id; fan-out (h - mean(h)) can export more.
    output_ids: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.output_ids:
            object.__setattr__(self, "output_ids", (self.output_id,))
        if self.output_id not in self.output_ids:
            raise ValueError("output_ids must include output_id")

    def to_dict(self) -> dict:
        return {
            "node_ids": list(self.node_ids),
            "input_ids": list(self.input_ids),
            "output_id": self.output_id,
            "output_ids": list(self.output_ids),
        }


@dataclass
class BuiltGroup:
    bindings: GroupBindings
    module: "GraphModule"


@dataclass
class BuiltPartition:
    """Live handoff to Person 2. The descriptor below contains no live objects."""

    spec: PartitionSpec
    inputs: tuple[InputBinding, ...]
    groups: tuple[BuiltGroup, ...]
    output_id: str

    def descriptor(self) -> dict:
        return {
            "partition": self.spec.to_dict(),
            "inputs": [{"id": item.id, "name": item.name} for item in self.inputs],
            "bindings": [group.bindings.to_dict() for group in self.groups],
            "output_id": self.output_id,
        }

    def run(self, inputs: dict):
        """Uncompiled reference execution only; the GPU adapter owns timed execution."""
        expected = {item.name for item in self.inputs}
        if set(inputs) != expected:
            raise ValueError(f"Expected inputs {sorted(expected)}, got {sorted(inputs)}")
        values = {item.id: inputs[item.name] for item in self.inputs}
        for group in self.groups:
            args = [values[key] for key in group.bindings.input_ids]
            result = group.module(*args)
            outputs = result if len(group.bindings.output_ids) > 1 else (result,)
            values.update(zip(group.bindings.output_ids, outputs))
        return values[self.output_id]


def build_partition(captured: CapturedGraph, spec: PartitionSpec) -> BuiltPartition:
    """One standalone FX module per group, with explicit inputs and exported values."""
    from torch.fx import Graph, GraphModule

    description = captured.description
    validate_partition(description, spec)
    fx_by_name = {node.name: node for node in captured.module.graph.nodes}
    original = {key: fx_by_name[name] for key, name in captured.node_names.items()}
    operations = {op.id: op for op in description.operations}
    group_of = {node_id: i for i, node_ids in enumerate(spec.groups) for node_id in node_ids}
    needed_later = {description.output.id: len(spec.groups)}  # value -> last group that reads it
    for node_id, op in operations.items():
        for dependency in op.dependencies:
            needed_later[dependency] = max(needed_later.get(dependency, -1), group_of[node_id])
    input_nodes = {
        item.id: next(n for n in captured.module.graph.nodes if n.op == "placeholder"
                      and n.target == item.name)
        for item in description.inputs
    }  # fmt: skip
    original.update(input_nodes)

    groups = []
    for index, node_ids in enumerate(spec.groups):
        members = set(node_ids)
        # First-use order is deterministic. External inputs include residuals and biases.
        input_ids = tuple(
            dict.fromkeys(
                dependency
                for node_id in node_ids
                for dependency in operations[node_id].dependencies
                if dependency not in members
            )
        )
        graph = Graph()
        remap = {original[key]: graph.placeholder(key) for key in input_ids}

        def lookup(node):
            if node not in remap and node.op == "get_attr":  # weights live in the group module
                remap[node] = graph.get_attr(node.target)
            return remap[node]

        for node_id in node_ids:
            remap[original[node_id]] = graph.node_copy(original[node_id], lookup)
        # Export every value a later group (or the final output) reads.
        output_ids = tuple(n for n in node_ids if needed_later.get(n, -1) > index)
        if not output_ids:
            raise ValueError(f"Group {index} of {spec.id} produces nothing later groups use")
        if len(output_ids) == 1:
            graph.output(remap[original[output_ids[0]]])
        else:
            graph.output(tuple(remap[original[key]] for key in output_ids))
        graph.lint()
        module = GraphModule(
            captured.module, graph, class_name=f"Partition_{spec.id}_Group_{index}"
        )
        bindings = GroupBindings(node_ids, input_ids, output_ids[-1], output_ids)
        groups.append(BuiltGroup(bindings, module))
    return BuiltPartition(spec, description.inputs, tuple(groups), description.output.id)
