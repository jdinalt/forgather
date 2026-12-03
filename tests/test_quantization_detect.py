"""Unit tests for forgather.ml.quantization_detect.

Covers both detection paths (config.json hint, state_dict scan) and the
install helper. Tests use real torchao on tiny synthetic models so we
don't have to ship pickle fixtures; per-recipe cost is well under a
second. int4-weight-only (tile_packed_to_4d) packs for torch's CUDA
tinygemm kernel, so its fixtures are bf16 on CUDA and skip without a GPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from forgather.ml.qat_recipes import recipe_to_base_config
from forgather.ml.quantization_detect import (
    detect_torchao_quantization,
    install_torchao_quantization,
)


# Build a model -> install one recipe -> harvest its state_dict.
# Cached at module scope to avoid running quantize_ once per test.
_FIXTURES: dict[str, dict] = {}

_CUDA_ONLY_RECIPES = {"int4-weight-only"}

needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() < (8, 0),
    reason="int4-weight-only (tinygemm) needs a CUDA GPU with SM >= 8.0",
)


def _recipe_param(recipe: str):
    if recipe in _CUDA_ONLY_RECIPES:
        return pytest.param(recipe, marks=needs_cuda)
    return recipe


def _state_dict_for(recipe: str) -> dict:
    if recipe in _FIXTURES:
        return _FIXTURES[recipe]
    model = torch.nn.Sequential(
        torch.nn.Linear(128, 256, bias=False),
        torch.nn.Linear(256, 128, bias=False),
    )
    if recipe in _CUDA_ONLY_RECIPES:
        model = model.to(device="cuda", dtype=torch.bfloat16)
    install_torchao_quantization(model, recipe_to_base_config(recipe))
    _FIXTURES[recipe] = model.state_dict()
    return _FIXTURES[recipe]


@pytest.mark.parametrize(
    "recipe",
    [
        "int8-dynamic-act-int4-weight",
        _recipe_param("int4-weight-only"),
        # float8-* skipped: requires SM >= 8.9 to actually convert.
    ],
)
def test_detect_from_state_dict(recipe: str):
    """State_dict scan recovers a base config matching the recipe."""
    sd = _state_dict_for(recipe)
    base = detect_torchao_quantization(state_dict=sd)
    assert base is not None, f"failed to detect {recipe}"
    expected_type = type(recipe_to_base_config(recipe))
    assert type(base) is expected_type, (
        f"expected {expected_type.__name__}, got {type(base).__name__}"
    )


@pytest.mark.parametrize(
    "recipe",
    [
        "int8-dynamic-act-int4-weight",
        "int4-weight-only",
        "float8-dynamic-act-float8-weight",
    ],
)
def test_detect_from_config_json(tmp_path: Path, recipe: str):
    """config.json with a torchao quantization_config block resolves to the right base config.

    Includes float8: TorchAoConfig.from_dict doesn't need hardware to
    deserialize — only the quantize_ install step requires SM >= 8.9.
    """
    from transformers import TorchAoConfig

    block = TorchAoConfig(quant_type=recipe_to_base_config(recipe)).to_dict()
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["dummy"], "quantization_config": block})
    )
    base = detect_torchao_quantization(model_dir=str(tmp_path))
    assert base is not None
    assert type(base) is type(recipe_to_base_config(recipe))


def test_detect_returns_none_on_bf16(tmp_path: Path):
    """Plain config.json without a quantization_config block returns None."""
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["dummy"]}))
    assert detect_torchao_quantization(model_dir=str(tmp_path)) is None


def test_detect_returns_none_on_missing_config(tmp_path: Path):
    """No config.json anywhere → None (don't crash)."""
    assert detect_torchao_quantization(model_dir=str(tmp_path)) is None


def test_detect_walks_up_from_checkpoint_subdir(tmp_path: Path):
    """When passed <root>/checkpoints/checkpoint-N, look for config.json at <root>."""
    from transformers import TorchAoConfig

    recipe = "int4-weight-only"
    block = TorchAoConfig(quant_type=recipe_to_base_config(recipe)).to_dict()
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["dummy"], "quantization_config": block})
    )
    ckpt = tmp_path / "checkpoints" / "checkpoint-100"
    ckpt.mkdir(parents=True)
    base = detect_torchao_quantization(model_dir=str(ckpt))
    assert base is not None
    assert type(base) is type(recipe_to_base_config(recipe))


def test_detect_from_plain_state_dict_returns_none():
    """state_dict of plain bf16 tensors → no detection."""
    sd = {"a.weight": torch.randn(4, 4), "b.weight": torch.randn(8, 8)}
    assert detect_torchao_quantization(state_dict=sd) is None


def test_detect_unknown_subclass_raises(monkeypatch):
    """A torchao-namespaced tensor subclass we don't know about → ValueError."""
    import torch

    # Synthesize a subclass that lives in the torchao namespace but isn't on
    # our reverse-lookup table.
    class _UnknownTorchaoTensor(torch.Tensor):
        pass

    _UnknownTorchaoTensor.__module__ = "torchao.fake.module"
    fake = _UnknownTorchaoTensor()
    with pytest.raises(ValueError, match="re-finalize the source model"):
        detect_torchao_quantization(state_dict={"x.weight": fake})


@pytest.mark.parametrize(
    "recipe",
    [
        "int8-dynamic-act-int4-weight",
        _recipe_param("int4-weight-only"),
        # float8 omitted: requires SM ≥8.9 to run quantize_, and its
        # state_dict reverse-lookup is intentionally not covered in v1.
    ],
)
def test_forward_reverse_roundtrip(recipe: str):
    """Reverse-lookup recovers the same base config that produced the tensor.

    Locks down drift between :func:`recipe_to_base_config` (forward map,
    used by trainer + finalize) and :func:`_base_config_from_tensor`
    (reverse map, used by the native loader's state_dict scan). If
    either side adds a parameter the other doesn't read, this test
    flags it.
    """
    from forgather.ml.quantization_detect import _base_config_from_tensor

    forward = recipe_to_base_config(recipe)
    sd = _state_dict_for(recipe)
    sample = next(
        v for v in sd.values() if type(v).__module__.startswith("torchao")
    )
    reverse = _base_config_from_tensor(sample)

    assert reverse is not None
    assert type(reverse) is type(forward)
    # Spot-check the user-facing fields the reverse lookup actually reads.
    # We don't assert every attribute equals — torchao adds derived /
    # internal state — but the constructor-visible ones must match.
    if recipe == "int8-dynamic-act-int4-weight":
        assert reverse.weight_dtype == forward.weight_dtype
        assert (
            reverse.weight_granularity.group_size
            == forward.weight_granularity.group_size
        )
    elif recipe == "int4-weight-only":
        assert reverse.group_size == forward.group_size
        assert str(reverse.int4_packing_format) == str(
            forward.int4_packing_format
        )


def test_install_swaps_linear_for_quantized():
    """After install, the model's Linear modules carry torchao quantized weights."""
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 128, bias=False),
        torch.nn.Linear(128, 64, bias=False),
    )
    install_torchao_quantization(
        model, recipe_to_base_config("int8-dynamic-act-int4-weight")
    )
    # Either the module class or the weight class becomes a torchao subclass —
    # depending on the recipe, torchao may swap the module or just wrap the
    # weight tensor. Verify *something* downstream is torchao-flavored.
    has_torchao_artifact = False
    for m in model.modules():
        if type(m).__module__.startswith("torchao"):
            has_torchao_artifact = True
            break
        if isinstance(m, torch.nn.Linear) and type(m.weight).__module__.startswith(
            "torchao"
        ):
            has_torchao_artifact = True
            break
    assert has_torchao_artifact, "install did not produce a torchao tensor or module"


def test_qat_prepare_config_maps_tile_packing_to_plain():
    """QAT prepare only accepts plain/preshuffled int4; convert keeps tile."""
    from forgather.ml.qat_recipes import qat_prepare_config

    base = recipe_to_base_config("int4-weight-only")
    prepare = qat_prepare_config(base)
    assert str(base.int4_packing_format) == "tile_packed_to_4d"
    assert str(prepare.int4_packing_format) == "plain"
    assert prepare.group_size == base.group_size
    other = recipe_to_base_config("int8-dynamic-act-int4-weight")
    assert qat_prepare_config(other) is other


def test_install_int4_weight_only_rejects_cpu_fp32():
    """tile_packed_to_4d needs bf16 on CUDA: fail with an actionable error."""
    model = torch.nn.Sequential(torch.nn.Linear(128, 128, bias=False))
    with pytest.raises(ValueError, match="bfloat16 on a CUDA GPU"):
        install_torchao_quantization(
            model, recipe_to_base_config("int4-weight-only")
        )


@needs_cuda
@pytest.mark.parametrize("std", [0.005, 0.01, 0.02, 0.05])
def test_int4_weight_only_error_matches_unclamped_minmax(std: float):
    """int4-weight-only quantizes like unclamped per-group min/max.

    torchao's tinygemm qparams clamp group scales to bf16 eps (2**-7),
    which at typical trained-weight scales (std ~0.01) more than doubles
    the quantization error; install_torchao_quantization pre-scales to
    avoid it. Min/max 4-bit quantization of Gaussian weights has a
    relative error of ~0.10 at every scale.
    """
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(1024, 1024, bias=False))
    model = model.to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        model[0].weight.normal_(0, std)
    w = model[0].weight.detach().float().clone()
    install_torchao_quantization(model, recipe_to_base_config("int4-weight-only"))
    assert type(model[0].weight).__name__ == "Int4TilePackedTo4dTensor"
    eye = torch.eye(1024, device="cuda", dtype=torch.bfloat16)
    w_deq = model(eye).float().t()
    rel_err = ((w_deq - w).norm() / w.norm()).item()
    assert rel_err < 0.11, f"relative weight error {rel_err:.3f} at std={std}"


@needs_cuda
def test_int4_weight_only_restores_skipped_linears_exactly():
    """Linears torchao leaves unquantized must not keep the pre-scale."""
    torch.manual_seed(0)
    # in_features=200 is not a multiple of group_size=128: torchao skips it.
    model = torch.nn.Sequential(torch.nn.Linear(200, 128, bias=False))
    model = model.to(device="cuda", dtype=torch.bfloat16)
    w = model[0].weight.detach().clone()
    install_torchao_quantization(model, recipe_to_base_config("int4-weight-only"))
    assert type(model[0].weight).__name__ != "Int4TilePackedTo4dTensor"
    assert torch.equal(model[0].weight.detach(), w)
