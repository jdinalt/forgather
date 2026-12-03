"""Hardware conditions shared by unit and integration tests."""

from __future__ import annotations


def _parse_arch(arch: str) -> tuple[int, int] | None:
    # "sm_86" -> (8, 6); "sm_120" -> (12, 0). Ignore "compute_*" PTX entries.
    if not arch.startswith("sm_"):
        return None
    digits = arch[3:].rstrip("a")
    if len(digits) < 2 or not digits.isdigit():
        return None
    return int(digits[:-1]), int(digits[-1])


def gpu_newer_than_torch_build() -> str | None:
    """Return a reason string if GPU 0 is newer than this torch build supports.

    True when the device's compute capability exceeds the highest ``sm_XY``
    the torch wheel was compiled for (torch warns "Maximum cuda capability
    supported by this version of PyTorch is ..."). Example: the DGX Spark's
    GB10 (SM 12.1) under torch 2.10/cu128, whose arch list ends at sm_120.
    On such a GPU, kernels torch JIT-compiles through NVRTC (jiterator ops
    such as ``erfinv`` and ``exp2``) fail with "nvrtc: error: invalid value
    for --gpu-architecture", and precompiled kernels run as generic,
    untuned code. Returns None when there is no CUDA device or it is
    supported.
    """
    import torch

    if not torch.cuda.is_available():
        return None
    archs = [a for a in map(_parse_arch, torch.cuda.get_arch_list()) if a]
    if not archs:
        return None
    device = torch.cuda.get_device_capability(0)
    newest = max(archs)
    if device > newest:
        return (
            f"GPU compute capability {device[0]}.{device[1]} is newer than this "
            f"torch build supports (up to {newest[0]}.{newest[1]}): NVRTC "
            "cannot compile jiterator kernels for it"
        )
    return None


# Named conditions that integration specs can list under ``xfail_if:``.
CONDITIONS = {
    "gpu_newer_than_torch_build": gpu_newer_than_torch_build,
}
