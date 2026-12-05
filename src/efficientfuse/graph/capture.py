"""Capture a workload with torch.export: one ATen graph, its weights, and its stages.

The workload is exported at the exact input shapes and dtypes it will run with, functionalized
(no in-place operations), and turned into a standalone FX GraphModule whose placeholders are the
workload's named inputs and whose weights are module attributes. Each operation is then assigned
to a stage:

- stages=None: one stage per operation (the baseline workloads);
- stages=<int depth>: one stage per submodule at that nesting depth of the model, for example
  depth 1 of a BERT layer gives attention / intermediate / output;
- stages=[(name, start), ...]: explicit stages, for larger models. Each stage begins at the first
  operation (after the previous stage began) inside submodule `start`, or at the first top-level
  operation of kind `start[1:]` when `start` is "@kind"; it runs until the next stage begins.

In the first two modes, shape-only operations (views, transposes, getitem, ...) never start a
stage of their own; they join the stage of the operation before them.
"""

from dataclasses import dataclass
import operator
import re
from typing import TYPE_CHECKING

from .ir import Constant, ConstantRef, InputBinding, NormalizedGraph, Operation, Stage, ValueRef
from .validate import UnsupportedGraphError, validate_graph

if TYPE_CHECKING:
    from torch.fx import GraphModule
SHAPE_ONLY = {
    "alias", "chunk", "clone", "contiguous", "detach", "dropout", "expand", "flatten", "getitem",
    "lift_fresh_copy", "permute", "reshape", "select", "slice", "split", "split_with_sizes",
    "squeeze", "t", "to", "_to_copy", "transpose", "unflatten", "unsqueeze", "view",
    "_unsafe_view",
}  # fmt: skip
ASSERTIONS = {"_assert_tensor_metadata", "_assert_scalar", "_assert_async", "sym_constrain_range"}
ROOT = "workload.model"  # module path of the user's module inside the exported wrapper


@dataclass
class CapturedGraph:
    module: "GraphModule"
    description: NormalizedGraph
    node_names: dict[str, str]  # operation id -> FX node name in `module`


def op_kind(target) -> str:
    if target is operator.getitem:
        return "getitem"
    name = getattr(target, "__name__", str(target))
    text = str(target)
    if text.startswith("aten."):
        return text.split(".")[1]
    return name.split(".")[0]


def primary_output(value):
    """The main tensor of a model output: a tensor, the first item, or .sample/.logits/..."""
    import torch

    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (tuple, list)) and value:
        return primary_output(value[0])
    for attribute in ("sample", "last_hidden_state", "logits"):
        if getattr(value, attribute, None) is not None:
            return getattr(value, attribute)
    if isinstance(value, dict) and value:
        return primary_output(next(iter(value.values())))
    raise UnsupportedGraphError(f"Cannot find a tensor output in {type(value).__name__}")


_BOUND = None


def bind(model, call=None, *, strict_output=False):
    """Wrap a model or function as a module called with named inputs, returning one tensor.

    `call(model, **inputs)` adapts the inputs when the model needs extra arguments. The model is
    held at the module path the stage logic expects (ROOT).
    """
    global _BOUND
    import torch

    if _BOUND is None:

        class Bound(torch.nn.Module):
            def __init__(self, model, call, strict_output):
                super().__init__()
                if isinstance(model, torch.nn.Module):
                    self.model, self.function = model, None
                else:
                    self.model, self.function = None, model
                self.call = call
                self.strict_output = strict_output

            def forward(self, **inputs):
                target = self.model if self.model is not None else self.function
                result = self.call(target, **inputs) if self.call else target(**inputs)
                if self.strict_output and not isinstance(result, torch.Tensor):
                    raise UnsupportedGraphError("Expected a single tensor output from the inference module")
                return primary_output(result)

        _BOUND = Bound
    return model if isinstance(model, _BOUND) else _BOUND(model, call, strict_output)


def _export(workload, inputs: dict):
    """Export with positional inputs in a fixed order, so placeholders map to input names."""
    import torch

    names = tuple(inputs)

    class Positional(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.workload = inner

        def forward(self, *args):
            return self.workload(**dict(zip(names, args)))

    with torch.no_grad():
        exported = torch.export.export(
            Positional(workload), tuple(inputs[name] for name in names), strict=False
        )
        return exported.run_decompositions({}), names


def _standalone(exported, names):
    """GraphModule with named input placeholders, weights as attributes, and one output."""
    import torch
    from torch.export.graph_signature import InputKind, OutputKind
    from torch.fx import Graph, GraphModule

    signature = exported.graph_signature
    specs = {spec.arg.name: spec for spec in signature.input_specs}
    outputs = [i for i, s in enumerate(signature.output_specs) if s.kind == OutputKind.USER_OUTPUT]
    if len(outputs) != 1:
        raise UnsupportedGraphError(f"Expected one tensor output, got {len(outputs)}")
    if len(outputs) != len(signature.output_specs):
        raise UnsupportedGraphError("Workloads must not update buffers (call model.eval())")
    holder, graph, env = torch.nn.Module(), Graph(), {}
    user_inputs = iter(names)
    for node in exported.graph.nodes:
        if node.op == "placeholder":
            spec = specs[node.name]
            if spec.kind == InputKind.USER_INPUT:
                env[node] = graph.placeholder(next(user_inputs))
            else:
                source = exported.state_dict if spec.target in exported.state_dict else None
                tensor = (source or exported.constants)[spec.target]
                attr = "c_" + re.sub(r"\W", "_", spec.target)
                holder.register_buffer(attr, tensor.detach())
                env[node] = graph.get_attr(attr)
            env[node].meta = dict(node.meta)
        elif node.op == "call_function":
            if op_kind(node.target) in ASSERTIONS:
                continue
            env[node] = graph.node_copy(node, lambda value: env[value])
        elif node.op == "output":
            result = node.args[0][outputs[0]]
            if not isinstance(result, torch.fx.Node):
                raise UnsupportedGraphError("The workload output must be a tensor")
            graph.output(env[result])
        else:
            raise UnsupportedGraphError(f"Unsupported exported node {node.op}: {node.target}")
    module = GraphModule(holder, graph, class_name="CapturedWorkload")
    module.graph.eliminate_dead_code()
    module.graph.lint()
    module.recompile()
    return module


def _module_path(node):
    """Innermost submodule path of an operation, relative to the user's module ('' = top level)."""
    paths = [entry[0] for entry in node.meta.get("nn_module_stack", {}).values()]
    paths = [p for p in paths if p == ROOT or p.startswith(ROOT + ".")]
    nested = [p[len(ROOT) + 1 :] for p in paths if p != ROOT]
    return nested


def _matches(node, start):
    """Does this operation begin the stage declared as `start` ("module.path" or "@op_kind")?"""
    nested = _module_path(node)
    if start.startswith("@"):
        return not nested and op_kind(node.target) == start[1:]
    path = nested[-1] if nested else ""
    return path == start or path.startswith(start + ".")


def _stage_keys(nodes, stages):
    """(key, label) per operation. Consecutive operations with the same key form one stage."""
    if stages is not None and not isinstance(stages, int):
        # Explicit stages: [(name, start), ...], matched in order. Everything from one start up
        # to the next belongs to that stage, so residual adds join the stage before them.
        keys, index, current = [], 0, (stages[0][0], stages[0][0])
        for node in nodes:
            if index < len(stages) and _matches(node, stages[index][1]):
                current = (stages[index][0], stages[index][0])
                index += 1
            keys.append(current)
        if index < len(stages):
            raise UnsupportedGraphError(f"Stage start {stages[index][1]!r} matched no operation")
        return keys
    keys = []
    for node in nodes:
        kind, nested = op_kind(node.target), _module_path(node)
        if kind in SHAPE_ONLY:
            keys.append(None)
        elif stages is not None and len(nested) >= stages:
            keys.append((nested[stages - 1], nested[stages - 1]))
        else:
            keys.append((node.name, kind))
    # Shape-only operations join the previous stage (or the first one).
    following = next((key for key in keys if key is not None), ("graph", "graph"))
    filled, previous = [], following
    for key in keys:
        previous = key or previous
        filled.append(previous)
    return filled


def describe_graph(module, stages=None):
    """Portable description of a standalone GraphModule from _standalone()."""
    import torch
    from torch.fx import Node

    refs, names, inputs, operations, constants = {}, {}, [], [], []
    output = None

    def argument(value):
        if isinstance(value, Node):
            if value not in refs:
                raise UnsupportedGraphError("Unknown or forward graph reference")
            return refs[value]
        if isinstance(value, (tuple, list, torch.Size)):
            return tuple(argument(item) for item in value)
        if value is None or type(value) in (int, float, bool, str):
            return value
        return str(value)  # dtype, device, layout, memory format

    op_nodes = []
    for node in module.graph.nodes:
        if node.op == "placeholder":
            refs[node] = ValueRef(f"input_{len(inputs)}")
            inputs.append(InputBinding(refs[node].id, str(node.target)))
        elif node.op == "get_attr":
            tensor = getattr(module, node.target)
            constants.append(Constant(node.target, tuple(tensor.shape), str(tensor.dtype)))
            refs[node] = ConstantRef(node.target)
        elif node.op == "call_function":
            op_id = f"op_{len(operations)}"
            kwargs = tuple((k, argument(v)) for k, v in sorted(node.kwargs.items()))
            operations.append(
                Operation(op_id, op_kind(node.target), str(node.target),
                          tuple(argument(v) for v in node.args), kwargs)
            )  # fmt: skip
            refs[node], names[op_id] = ValueRef(op_id), node.name
            op_nodes.append(node)
        elif node.op == "output":
            output = argument(node.args[0])
        else:
            raise UnsupportedGraphError(f"Unsupported node {node.op}: {node.target}")
    runs, previous = [], None
    for op, key in zip(operations, _stage_keys(op_nodes, stages)):
        if key != previous:
            runs.append((key[1], []))
            previous = key
        runs[-1][1].append(op.id)
    result, seen = [], {}
    for index, (label, op_ids) in enumerate(runs):
        seen[label] = seen.get(label, 0) + 1
        name = label if seen[label] == 1 else f"{label}#{seen[label]}"
        result.append(Stage(f"stage_{index}", name, tuple(op_ids)))
    description = NormalizedGraph(
        tuple(inputs), tuple(operations), output, tuple(result), tuple(constants)
    )
    validate_graph(description)
    return description, names


def capture_graph(workload, inputs: dict, *, stages=None) -> CapturedGraph:
    """Export `workload(**inputs)` and describe it. Inputs fix the shapes, dtypes, and device."""
    workload = bind(workload)
    try:
        exported, names = _export(workload, inputs)
        module = _standalone(exported, names)
    except UnsupportedGraphError:
        raise
    except Exception as error:
        raise UnsupportedGraphError(
            f"torch.export failed: {type(error).__name__}: {error}"
        ) from error
    description, node_names = describe_graph(module, stages)
    return CapturedGraph(module, description, node_names)
