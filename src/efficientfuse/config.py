"""Strict experiment configuration: every setting that defines one measurement run."""

from dataclasses import asdict, dataclass, fields, replace
from typing import ClassVar
import math
import re

from .measurement.runner import MeasurementConfig
from .records import portable
from .workloads.registry import workload_names


@dataclass(frozen=True)
class ExperimentConfig:
    _require_catalog: ClassVar[bool] = True
    workload: str = "w1"
    cases: tuple = ("32x256",)  # case labels from the workload's catalog file (or MxN)
    device: str = "cuda:0"
    modes: tuple = ("launch", "graph")
    seed: int = 0
    rtol: float = 1e-5
    atol: float = 1e-6
    rounds: int = 5
    window_seconds: float = 3.0
    warmup_iterations: int = 3
    max_iterations: int = 10_000_000
    max_partitions: int = 256
    latency_tolerance: float = 0.05
    exclusion_policy: str = "none"
    eager_baseline: bool = True
    compiler_artifacts: bool = False
    partitions: tuple | None = (
        None  # Optional subset of partition IDs, e.g. ["p10", "p00"]; None means all
    )
    # GEMM implementation policy (matters for w2): default = cuBLAS, no autotuning;
    # autotune = Inductor benchmarks cuBLAS vs Triton templates; triton = Triton templates only.
    gemm_backend: str = "default"
    # CUDA Graph input policy: always = copy inputs every replay (original contract);
    # on_change = inputs already resident on the GPU are not re-copied (the pipeline's policy).
    replay_input_refresh: str = "always"

    def __post_init__(self):
        if self._require_catalog and self.workload not in workload_names():
            raise ValueError(f"Unknown workload {self.workload!r}")
        if (
            not isinstance(self.cases, tuple)
            or not self.cases
            or any(
                not isinstance(c, str) or not re.fullmatch(r"[A-Za-z0-9_.x-]+", c)
                for c in self.cases
            )
        ):
            raise ValueError("cases must be a nonempty sequence of labels such as 4096x4096")
        if len(set(self.cases)) != len(self.cases):
            raise ValueError("Duplicate cases are not allowed")
        if not isinstance(self.device, str) or not re.fullmatch(r"cpu|cuda:[0-9]+", self.device):
            raise ValueError("device must be cpu or an explicit cuda:N")
        if (
            not isinstance(self.modes, tuple)
            or not self.modes
            or len(set(self.modes)) != len(self.modes)
        ):
            raise ValueError("modes must be a nonempty sequence without duplicates")
        if any(mode not in ("launch", "graph") for mode in self.modes):
            raise ValueError("Supported modes are launch and graph")
        if self.device == "cpu" and self.modes != ("launch",):
            raise ValueError("CPU development supports launch mode only")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if type(self.max_partitions) is not int or self.max_partitions < 1:
            raise ValueError("max_partitions must be a positive integer")
        if (
            type(self.latency_tolerance) not in (int, float)
            or not math.isfinite(self.latency_tolerance)
            or not 0 <= self.latency_tolerance <= 1
        ):
            raise ValueError("latency_tolerance must be finite and between 0 and 1")
        if self.exclusion_policy not in ("none", "preparation_failures"):
            raise ValueError("Unknown exclusion policy")
        if self.replay_input_refresh not in ("always", "on_change"):
            raise ValueError("replay_input_refresh must be always or on_change")
        if self.gemm_backend not in ("default", "autotune", "triton", "fuse_epilogue"):
            raise ValueError("gemm_backend must be default, autotune, triton, or fuse_epilogue")
        if any(type(v) is not bool for v in (self.eager_baseline, self.compiler_artifacts)):
            raise ValueError("Baseline and artifact switches must be booleans")
        if self.partitions is not None and (
            not isinstance(self.partitions, tuple)
            or not self.partitions
            or len(set(self.partitions)) != len(self.partitions)
            or any(not isinstance(v, str) for v in self.partitions)
        ):
            raise ValueError("partitions must be a nonempty list of unique partition IDs")
        self.measurement()

    def select_partitions(self, partitions):
        if self.partitions is None:
            return tuple(partitions)
        known = {p.id: p for p in partitions}
        missing = [pid for pid in self.partitions if pid not in known]
        if missing:
            raise ValueError(f"Unknown partition IDs {missing}; available: {sorted(known)}")
        return tuple(known[pid] for pid in self.partitions)

    def measurement(self, *, validation=False):
        return MeasurementConfig(
            rounds=self.rounds,
            window_seconds=self.window_seconds,
            seed=self.seed + int(validation),
            warmup_iterations=self.warmup_iterations,
            max_iterations=self.max_iterations,
            allow_cpu=self.device == "cpu",
            rtol=self.rtol,
            atol=self.atol,
        )

    def to_dict(self):
        return portable(asdict(self))

    def for_case(self, case):
        if case not in self.cases:
            raise ValueError("Case is outside the configured experiment")
        return replace(self, cases=(case,))

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Configuration must be an object")
        data = dict(data)
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        if "cases" in data:
            if not isinstance(data["cases"], (list, tuple)):
                raise ValueError("cases must be a list of labels")
            data["cases"] = tuple(data["cases"])
        if "modes" in data:
            if not isinstance(data["modes"], (list, tuple)) or any(
                not isinstance(v, str) for v in data["modes"]
            ):
                raise ValueError("modes must be a list of strings")
            data["modes"] = tuple(data["modes"])
        if data.get("partitions") is not None:
            if not isinstance(data["partitions"], (list, tuple)):
                raise ValueError("partitions must be a list of partition IDs")
            data["partitions"] = tuple(data["partitions"])
        return cls(**data)
