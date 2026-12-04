"""Detect and install torchao quantization on a model at load time.

The native checkpoint loader (:func:`forgather.ml.sharded_checkpoint.load_checkpoint`)
uses these helpers to make ``-c CHECKPOINT_PATH`` work transparently on
torchao-quantized artifacts produced by ``forgather finalize --quantize``.
Detection is two-tier:

1. ``<model_dir>/config.json`` carries a ``quantization_config`` block
   (written by finalize). HF's ``TorchAoConfig`` deserializes it directly
   into an ``AOBaseConfig`` — the fast path; all Forgather-finalized
   artifacts hit it.
2. The saved state_dict contains torchao tensor subclasses. We reconstruct
   the base config from the subclass type and its attributes. v1 supports
   :data:`IntxUnpackedToInt8Tensor` (``int8-dynamic-act-int4-weight``) and
   :data:`Int4TilePackedTo4dTensor` (``int4-weight-only``; torchao's
   ``plain``-packed :data:`Int4Tensor` is also recognised); the ``float8`` recipe is
   only available via the config.json hint (saving its tensor subclass
   for state_dict-only reload would need SM ≥8.9 hardware at finalize
   time, which we can't test on common GPUs).

Once a base config is in hand, :func:`install_torchao_quantization` runs
``quantize_(module, QATConfig(base_config, step="prepare"))`` followed by
``step="convert"``. The convert step swaps each ``nn.Linear`` for the
corresponding torchao quantized linear class, so that a subsequent
``load_state_dict`` lands the saved quantized tensor subclasses in slots
that know how to hold them.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


def install_torchao_quantization(module, base_config) -> None:
    """Install torchao quantized linear modules in-place via prepare→convert.

    Mirrors what ``tools/finalize_model/finalize_model.py:_apply_quantize``
    does for QAT/PTQ at finalize time, but called at *load* time on an
    already-constructed model right before ``load_state_dict``. The scales
    computed during convert get overwritten by the loaded tensors; only
    the module type swap matters.

    Also registers torchao tensor subclasses with PyTorch's
    ``add_safe_globals`` so ``torch.load(weights_only=True)`` accepts them
    in the subsequent state_dict load. Without this, the load fails with
    ``UnpicklingError``: torchao classes aren't on PyTorch's default
    allowlist, and HF's ``TorchAoHfQuantizer`` does the same registration
    on its own load path.
    """
    from torchao.quantization import quantize_
    from torchao.quantization.qat import QATConfig

    from forgather.ml.qat_recipes import qat_prepare_config, requires_cuda_bf16

    tinygemm = requires_cuda_bf16(base_config)
    if tinygemm:
        _check_cuda_bf16_linears(module)
        prescaled = _prescale_linear_weights(module)

    _register_torchao_safe_globals()
    quantize_(module, QATConfig(qat_prepare_config(base_config), step="prepare"))
    quantize_(module, QATConfig(base_config, step="convert"))

    if tinygemm:
        _undo_prescale(module, prescaled)


# torchao 0.16's tinygemm qparams (Int4TilePackedTo4dTensor.from_hp ->
# _choose_qparams_affine_tinygemm) clamp every group scale to at least
# torch.finfo(bfloat16).eps = 2**-7, and Int4WeightOnlyConfig exposes no eps.
# A group of 128 weights needs a value range above 15 * 2**-7 ~= 0.117 to
# escape the clamp, so typical trained weights (std ~0.01-0.03) are rounded
# 1-4x too coarsely: relative weight error 0.11-0.45 instead of ~0.10. It also
# diverges from the QAT fake quantizer, which has no such clamp. Quantizing
# weights multiplied by a power of two and dividing the stored scales and
# zero points by it afterwards gives exactly the unclamped min/max
# quantization (power-of-two scaling is exact in bf16).
# Remove once torchao fixes the default or exposes eps (issue #247).
_TINYGEMM_PRESCALE = 2.0**12


def _prescale_linear_weights(module) -> list[str]:
    """Multiply every nn.Linear weight by _TINYGEMM_PRESCALE; return names."""
    import torch

    names = []
    with torch.no_grad():
        for name, m in module.named_modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.mul_(_TINYGEMM_PRESCALE)
                names.append(name)
    return names


def _undo_prescale(module, names: list[str]) -> None:
    """Undo _prescale_linear_weights after convert, or raise.

    Tile-packed weights get their scale/zero divided back; linears torchao
    left unquantized get their weight divided back. Anything else means the
    torchao internals changed and the model would be silently mis-scaled.
    """
    import torch

    modules = dict(module.named_modules())
    with torch.no_grad():
        for name in names:
            w = modules[name].weight
            cls_name = type(w).__name__
            if cls_name == "Int4TilePackedTo4dTensor":
                sz = getattr(w, "scale_and_zero", None)
                if not isinstance(sz, torch.Tensor) or sz.shape[-1] != 2:
                    raise RuntimeError(
                        f"{name!r}: Int4TilePackedTo4dTensor has no "
                        "scale_and_zero[..., 2] tensor; torchao internals "
                        "changed, update quantization_detect._undo_prescale"
                    )
                sz.div_(_TINYGEMM_PRESCALE)
            elif type(w) in (torch.Tensor, torch.nn.Parameter):
                w.div_(_TINYGEMM_PRESCALE)
            else:
                raise RuntimeError(
                    f"{name!r}: unexpected weight type {cls_name} after "
                    "int4-weight-only convert; cannot undo the tinygemm "
                    "pre-scale"
                )


def _check_cuda_bf16_linears(module) -> None:
    """Raise if any nn.Linear weight is not bf16 on CUDA.

    int4-weight-only (tile_packed_to_4d) packs weights for torch's CUDA
    tinygemm kernel, which accepts only bf16 and has no CPU implementation.
    Fail here with an actionable message rather than deep inside torchao.
    """
    import torch

    for name, m in module.named_modules():
        if not isinstance(m, torch.nn.Linear):
            continue
        w = m.weight
        if w.device.type != "cuda" or w.dtype != torch.bfloat16:
            raise ValueError(
                "int4-weight-only quantization needs the model in bfloat16 on "
                "a CUDA GPU with compute capability 8.0+ (it uses torch's "
                f"tinygemm int4 kernel); {name!r} has dtype {w.dtype} on "
                f"{w.device}. Construct/load the model with dtype bfloat16 "
                "on a CUDA device."
            )


_TORCHAO_SAFE_GLOBALS_REGISTERED = False


def _register_torchao_safe_globals() -> None:
    """Make torchao tensor subclasses safe to ``torch.load(weights_only=True)``.

    Idempotent. We scan ``torchao.quantization``, ``torchao.dtypes``, and a
    handful of enum modules for tensor-subclass / enum types and pass them
    to ``torch.serialization.add_safe_globals``. PyTorch's allowlist applies
    process-wide; subsequent ``torch.load`` calls with ``weights_only=True``
    will accept these classes.
    """
    global _TORCHAO_SAFE_GLOBALS_REGISTERED
    if _TORCHAO_SAFE_GLOBALS_REGISTERED:
        return

    import torch

    safe = []

    def _collect_from(module_name: str) -> None:
        try:
            mod = __import__(module_name, fromlist=["*"])
        except ImportError:
            return
        for name in dir(mod):
            if name.startswith("_"):
                continue
            obj = getattr(mod, name, None)
            if not isinstance(obj, type):
                continue
            # tensor subclasses + enums used by their __setstate__
            mod_path = getattr(obj, "__module__", "")
            if mod_path.startswith("torchao"):
                safe.append(obj)

    _collect_from("torchao.quantization")
    _collect_from("torchao.dtypes")
    _collect_from("torchao.quantization.granularity")
    _collect_from("torchao.quantization.quant_primitives")

    if safe:
        # Deduplicate; add_safe_globals warns on duplicates.
        torch.serialization.add_safe_globals(list(set(safe)))
    _TORCHAO_SAFE_GLOBALS_REGISTERED = True


def _base_config_from_config_json(model_dir: str):
    """Parse ``<model_dir>/config.json`` for a torchao ``quantization_config`` block.

    Returns the underlying ``AOBaseConfig`` (``TorchAoConfig.quant_type``) or
    None when the block is absent / malformed / not torchao.

    ``model_dir`` may point at the model root (which has ``config.json``) *or*
    at a ``checkpoints/checkpoint-N`` subdir (which doesn't). For the latter
    we walk up two parents to find the root.
    """
    candidates = [model_dir]
    parent = os.path.dirname(model_dir)
    if os.path.basename(parent) == "checkpoints":
        candidates.append(os.path.dirname(parent))

    for d in candidates:
        cfg_path = os.path.join(d, "config.json")
        if not os.path.isfile(cfg_path):
            continue
        try:
            with open(cfg_path) as f:
                cfg = json.load(f)
        except (OSError, ValueError):
            continue
        block = cfg.get("quantization_config")
        if not isinstance(block, dict):
            continue
        if block.get("quant_method") != "torchao":
            continue
        try:
            from transformers import TorchAoConfig

            return TorchAoConfig.from_dict(block).quant_type
        except Exception as e:
            logger.warning(
                "quantization_config present in %s but TorchAoConfig.from_dict failed: %s",
                cfg_path,
                e,
            )
            continue
    return None


def _base_config_from_tensor(t):
    """Reconstruct an ``AOBaseConfig`` from a saved torchao tensor subclass.

    Recognises the v1 recipes in :data:`QAT_RECIPES`. Returns None for
    unknown subclasses so callers can produce their own error message.

    Assumes the **canonical Forgather recipe** was used at finalize time
    (defaults in :func:`recipe_to_base_config`). Non-default packing
    formats, mapping types, or qparams algorithms saved into the tensor
    will be silently coerced to defaults here; the config.json path
    preserves them faithfully. For artifacts produced by Forgather's
    ``--quantize`` flag, the two recover the same config. For
    hand-crafted torchao configs without a ``quantization_config`` block
    in ``config.json``, prefer to restore the block rather than rely on
    this reverse-lookup.
    """
    import torch

    cls_name = type(t).__name__

    if cls_name == "IntxUnpackedToInt8Tensor":
        # int8-dynamic-act-int4-weight: weight is int4 per-group; group_size
        # comes from block_size = (1, group_size).
        from torchao.quantization import Int8DynamicActivationIntxWeightConfig
        from torchao.quantization.granularity import PerGroup

        block = getattr(t, "block_size", None)
        group_size = block[1] if block is not None and len(block) == 2 else 32
        return Int8DynamicActivationIntxWeightConfig(
            weight_dtype=torch.int4,
            weight_granularity=PerGroup(group_size=int(group_size)),
        )

    if cls_name in ("Int4TilePackedTo4dTensor", "Int4Tensor"):
        # int4-weight-only: group_size is dim-1 of block_size. Forgather's
        # recipe uses tile_packed_to_4d; Int4Tensor is torchao's "plain"
        # packing (needs the mslk kernel package to run).
        from torchao.quantization import Int4WeightOnlyConfig

        block = getattr(t, "block_size", None)
        group_size = block[1] if block is not None and len(block) == 2 else 128
        if cls_name == "Int4TilePackedTo4dTensor":
            packing = "tile_packed_to_4d"
        else:
            packing = "plain"
        return Int4WeightOnlyConfig(
            group_size=int(group_size), int4_packing_format=packing
        )

    return None


def _detect_quantized_tensor(state_dict):
    """Return the first torchao tensor subclass instance in ``state_dict``, or None."""
    for v in state_dict.values():
        # nn.Parameter wraps regular tensors; quantized weights show up as
        # bare tensor subclasses whose module path starts with "torchao".
        if type(v).__module__.startswith("torchao"):
            return v
    return None


def detect_torchao_quantization(
    *,
    model_dir: str | None = None,
    state_dict: dict[str, Any] | None = None,
):
    """Return a torchao ``AOBaseConfig`` if the model is quantized, else None.

    Both signals are optional; pass whichever you have. ``model_dir`` is
    the fast path (no shard load needed). ``state_dict`` enables detection
    for artifacts whose config.json lacks the ``quantization_config`` block.

    Raises:
        ValueError: If ``state_dict`` contains a torchao tensor subclass
            the v1 reverse-lookup doesn't recognise. The error names the
            class and points the user at ``forgather finalize --quantize``
            to restore the metadata.
    """
    if model_dir is not None:
        cfg = _base_config_from_config_json(model_dir)
        if cfg is not None:
            return cfg

    if state_dict is not None:
        sample = _detect_quantized_tensor(state_dict)
        if sample is not None:
            cfg = _base_config_from_tensor(sample)
            if cfg is not None:
                return cfg
            cls_name = type(sample).__name__
            float8_hint = ""
            if "Float8" in cls_name:
                float8_hint = (
                    " (the v1 reverse-lookup does not cover float8 — float8 "
                    "checkpoints must carry a `quantization_config` block.)"
                )
            raise ValueError(
                f"State dict contains a torchao quantized tensor subclass "
                f"{cls_name!r} that this version of Forgather doesn't know "
                f"how to reverse-engineer into a base config.{float8_hint} "
                f"Restore the `quantization_config` block in "
                f"`<model_dir>/config.json` (written by `forgather finalize "
                f"--quantize <recipe>`), or re-finalize the source model "
                f"with `--quantize`."
            )

    return None
