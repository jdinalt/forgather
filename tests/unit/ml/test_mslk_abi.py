"""mslk must load against the installed torch.

The CUDA Docker images install mslk (torchao's int4 kernels) with an exact
pin, because it is a compiled extension built against a specific torch ABI.
torchao loads it whenever it is installed, so a build that does not match
the installed torch breaks every training run, not just int4. It cannot be
checked at image build time (loading it needs libcuda.so.1 from the host
driver), so this test checks it wherever a driver is present.
"""

import importlib.util

import pytest
import torch

pytestmark = [
    pytest.mark.skipif(
        importlib.util.find_spec("mslk") is None, reason="mslk not installed"
    ),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA driver"),
]


def test_mslk_loads_against_installed_torch():
    # Raises OSError ("Could not load this library: .../mslk.so") on an ABI
    # mismatch, e.g. an undefined c10 symbol.
    import mslk  # noqa: F401
