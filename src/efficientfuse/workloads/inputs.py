"""Create and validate inputs outside execution/measurement loops."""

from .specs import WorkloadSpec

INTEGER_HIGH = 1000  # integer inputs (e.g. diffusion timesteps) are drawn from [0, 1000)


def make_inputs(spec: WorkloadSpec, *, device: str = "cpu") -> dict:
    """Seeded random inputs: standard normal for floating point, uniform integers otherwise."""
    import torch

    # A private CPU generator leaves the caller's global RNG state unchanged.
    generator = torch.Generator(device="cpu").manual_seed(spec.seed)
    inputs = {}
    for item in spec.inputs:
        dtype = getattr(torch, item.dtype)
        if dtype.is_floating_point:
            value = torch.randn(item.shape, generator=generator, dtype=torch.float32).to(dtype)
        else:
            value = torch.randint(0, INTEGER_HIGH, item.shape, generator=generator, dtype=dtype)
        inputs[item.name] = value.to(device)
    validate_inputs(spec, inputs)
    return inputs


def validate_inputs(spec: WorkloadSpec, inputs: dict) -> None:
    import torch

    expected = {item.name for item in spec.inputs}
    if set(inputs) != expected:
        raise ValueError(f"Expected input names {sorted(expected)}, got {sorted(inputs)}")
    devices = set()
    for item in spec.inputs:
        tensor = inputs[item.name]
        if type(tensor) is not torch.Tensor:
            raise ValueError(f"{item.name}: expected a plain torch.Tensor")
        if tuple(tensor.shape) != item.shape:
            raise ValueError(f"{item.name}: expected shape {item.shape}, got {tuple(tensor.shape)}")
        if tensor.dtype != getattr(torch, item.dtype) or not tensor.is_contiguous():
            raise ValueError(f"{item.name}: expected contiguous {item.dtype}")
        if tensor.requires_grad:
            raise ValueError(f"{item.name}: the measurement contract is forward-only")
        if tensor.is_floating_point() and not torch.isfinite(tensor).all().item():
            raise ValueError(f"{item.name}: expected finite input values")
        devices.add(tensor.device)
    if len(devices) != 1:
        raise ValueError("All inputs must be on the same device")
