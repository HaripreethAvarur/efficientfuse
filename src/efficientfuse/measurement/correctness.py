"""Reference checks performed during setup, outside measurement windows.

float32 outputs must match element by element (torch.testing.assert_close with rtol/atol).
bfloat16 and float16 outputs are compared by relative L2 error, ||actual - expected|| /
||expected|| <= rtol: compiled code keeps fused intermediates in float32 and rounds once, while
eager PyTorch rounds after every operation, so individual elements legitimately differ by a few
rounding steps. A wrong result (stale inputs, a wrong binding) gives a relative error near 1.
"""

import math

from efficientfuse.execution.buffers import synchronize

LOW_PRECISION = ("torch.bfloat16", "torch.float16")


def compare(actual, expected, *, rtol, atol):
    """Raise AssertionError if `actual` is not close to `expected`; return the observed errors."""
    import torch

    difference = (actual.double() - expected.double()).abs()
    observed = {"max_absolute_error": difference.max().item()}
    if str(expected.dtype) in LOW_PRECISION:
        relative = (difference.norm() / expected.double().norm().clamp_min(1e-30)).item()
        observed.update(criterion="relative_l2", relative_l2_error=relative)
        if not relative <= rtol:
            raise AssertionError(f"Relative L2 error {relative:.3g} exceeds {rtol}")
    else:
        observed["criterion"] = "elementwise"
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    return observed


def check_correctness(executor, reference, inputs, *, rtol=1e-5, atol=1e-6):
    """Check original and changed values, output metadata, and input mutation."""
    import torch

    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in (rtol, atol)):
        raise ValueError("Correctness tolerances must be finite and nonnegative")
    with torch.inference_mode(False), torch.no_grad():
        changed = {
            name: value.neg().add(0.25) if value.is_floating_point() else value.add(1)
            for name, value in inputs.items()
        }
    observations = []
    with torch.inference_mode():
        for label, batch in (("original", inputs), ("changed", changed)):
            before = {name: value.clone() for name, value in batch.items()}
            # Independent copies prevent a mutating reference from changing the
            # candidate's inputs or masking an incorrect implementation.
            expected = reference(**{name: value.clone() for name, value in batch.items()})
            actual = executor.run(batch)
            synchronize(executor.device)
            if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
                raise AssertionError("This measurement contract requires one tensor output")
            if actual.shape != expected.shape or actual.dtype != expected.dtype:
                raise AssertionError("Output shape or dtype differs from the reference")
            if not torch.isfinite(expected).all().item() or not torch.isfinite(actual).all().item():
                raise AssertionError("Nonfinite correctness output")
            observed = compare(actual, expected, rtol=rtol, atol=atol)
            for name, value in batch.items():
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
            observations.append({"inputs": label, **observed})
    return {"status": "passed", "rtol": rtol, "atol": atol, "checks": observations}
