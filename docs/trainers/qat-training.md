# Quantization-Aware Training (QAT)

Forgather supports torchao-style quantization-aware training. At training
time `nn.Linear` modules are wrapped in `FakeQuantizedLinear`, which
simulates the target low-bit precision in the forward pass while the
backward pass stays in full precision. The model learns to be robust to the
quantization noise so that the converted (real low-bit) artifact retains
most of the bf16 accuracy.

QAT is a two-phase workflow:

1. **Prepare** -- done at training time via `--qat-recipe`. Inserts fake
   quantizers into the model. Training proceeds normally (the optimizer
   updates full-precision master weights; the fake-quant scales/zero-points
   are recomputed each step).
2. **Convert** -- done after training via `forgather finalize --quantize
   <recipe>`. Swaps each `FakeQuantizedLinear` for the real low-bit
   quantized linear op described by the recipe, producing a deployable
   artifact.

`forgather finalize --quantize` also works on **plain bf16 models**, in which
case it performs standard post-training quantization (PTQ) instead of the
QAT round-trip. Same flag, same recipes; the only difference is whether the
source weights were shaped under fake-quant noise during training. See
[PTQ Mode](#ptq-mode) below.

## Requirements

- **GPU**: any CUDA GPU (or CPU) for QAT training. QAT runs in full
  precision; the fake quantizers are pure PyTorch math with no hardware
  gating. Running an `int4-weight-only` model (and quantizing to it with
  `forgather finalize --quantize`) needs a CUDA GPU with compute capability
  8.0 or newer (Ampere+); see [Tradeoffs in detail](#tradeoffs-in-detail).
- **torchao**: `>=0.16.0`. Bundled in the Forgather Docker images.

## Quick Start

```bash
# 1. Train with fake quantizers installed
forgather -t config.yaml train --qat-recipe int8-dynamic-act-int4-weight

# 2. After training, produce the deployable quantized artifact
forgather finalize output_models/my_run out/my_run_int8_int4 \
    --quantize int8-dynamic-act-int4-weight
```

The converted artifact is always written as `.bin` — see
[Save Format](#save-format) below.

The recipe string passed to `--qat-recipe` and `--quantize` must be the
**same** -- the convert step needs the matching base config to know what
scales and dtypes to use. Recipe strings are validated against the registry
in `src/forgather/ml/qat_recipes.py`.

QAT is mutually exclusive with `fp8_recipe`. Both transform `nn.Linear`,
so the trainer rejects the combination at startup.

## Recipes

| Recipe | Activations | Weights | torchao base config |
|--------|-------------|---------|---------------------|
| `int8-dynamic-act-int4-weight` | int8 per-token dynamic | int4 per-group (group_size=32) | `Int8DynamicActivationIntxWeightConfig` |
| `int4-weight-only` | full precision | int4 per-group (group_size=128) | `Int4WeightOnlyConfig` (`tile_packed_to_4d` packing) |
| `float8-dynamic-act-float8-weight` | float8 per-row dynamic | float8 per-row | `Float8DynamicActivationFloat8WeightConfig` |

`float8-dynamic-act-int4-weight` is *not* exposed in v1 — torchao gates its
underlying kernel to the `preshuffled` int4 packing format which is Hopper-only
(SM90+ / FBGEMM). It will be added back behind a runtime capability check.

Recommended default: `int8-dynamic-act-int4-weight`. It's the most
broadly-validated production path -- the same recipe Meta and NVIDIA use
when shipping QAT'd LLMs for edge inference.

To add or tweak a recipe (e.g. change `group_size`), edit
`src/forgather/ml/qat_recipes.py:recipe_to_base_config`. Both the trainer
and finalize resolve through the same function, so they stay in sync.

## Choosing a Recipe

The three recipes hit different points on the memory / compute / accuracy
triangle. Pick one by working backward from the deployment constraint
that matters most.

### Quick guide

| Constraint | Recipe | Why |
|-----------|--------|-----|
| Smallest model on disk / smallest VRAM footprint | `int8-dynamic-act-int4-weight` | int4 weights = ~4× smaller than bf16; int8 activations dequant on the fly. |
| Memory-bound inference, accuracy-sensitive | `int4-weight-only` | int4 weight storage, matmul still in bf16 — keeps the bf16 accuracy ceiling. |
| Throughput on Hopper / Ada / Blackwell, near-lossless | `float8-dynamic-act-float8-weight` | Native fp8 tensor cores; ~2× weight memory savings, throughput parity or better with bf16. |
| Don't know yet | `int8-dynamic-act-int4-weight` | The most broadly-validated production path (same recipe Meta/NVIDIA ship for edge LLMs). |

### Tradeoffs in detail

| Recipe | Weight bits | Activation bits | Storage vs bf16 | Compute path | Hardware floor | Typical accuracy cost |
|--------|-------------|-----------------|-----------------|--------------|----------------|----------------------|
| `int8-dynamic-act-int4-weight` | 4 | 8 (dynamic) | ~4× smaller | int8 matmul (where available); else dequant + bf16 | any CUDA / CPU | small-to-moderate; QAT closes most of it |
| `int4-weight-only` | 4 | bf16 (unchanged) | ~4× smaller | tinygemm int4 matmul (`_weight_int4pack_mm`) | CUDA SM 8.0+ (Ampere, Ada, Hopper, Blackwell); not CPU | small; matmul stays at bf16 precision |
| `float8-dynamic-act-float8-weight` | 8 | 8 (dynamic) | ~2× smaller | native fp8 matmul on SM 8.9+; emulated below | SM 8.9+ (Ada, Hopper, Blackwell) for speed | near-zero on supported HW |

Important nuances:

- **`int4-weight-only` keeps the matmul in bf16.** It only quantizes the
  *storage* — weights are dequantized to bf16 in the matmul. That makes
  it the safest "I want a smaller model" choice for memory-bound regimes.
  Speed depends on how many tokens go through each matmul: the tinygemm
  kernel is fast for single-stream decode (on an RTX 3090, up to ~2.4x
  faster than bf16 on large MLP layers at 1-8 tokens), but slower than
  bf16 from about 32 tokens up (3-4.5x slower at prefill/batch sizes). Use
  it for memory footprint and small-batch generation, not throughput.
- **`int4-weight-only` uses the `tile_packed_to_4d` packing**, which runs
  on torch's built-in tinygemm kernel. torchao's default `plain` packing
  needs the separate `mslk` kernel package, whose int4 matmul only runs on
  the exact architectures it is compiled for (SM 9.0a, 10.0a, 12.0a), so
  it fails on Ampere and on the DGX Spark (SM 12.1). torchao's QAT
  fake-quantizer only accepts the `plain` format, so the prepare step
  (training-time fake quantization) uses `plain` and convert uses
  `tile_packed_to_4d`. Both use the same asymmetric per-group min/max
  scheme; they differ only in that tinygemm stores scales and zero points
  in bf16, which moves about 3% of weights to an adjacent int4 level.
- **torchao's tinygemm quantizer clamps each group's scale to at least the
  bf16 epsilon (2^-7)**, which at typical trained-weight scales (std
  around 0.01-0.03) would round weights up to 4x too coarsely. Forgather
  quantizes the weights multiplied by a power of two and divides the
  stored scales and zero points back, which is exact in bf16, so the
  result is plain per-group min/max quantization at any weight scale
  (`forgather.ml.quantization_detect.install_torchao_quantization`).
- **`int8-dynamic-act-int4-weight` quantizes both sides.** Its win is
  storage *and* (on hardware with int8 mma kernels) compute. Its risk is
  the int8 activation path: dynamic per-token scaling is fairly robust,
  but it's the recipe that benefits most from QAT.
- **`float8-...` is the only recipe that needs specific hardware to be
  fast.** On SM < 8.9 it emulates fp8 in software and is slower than
  bf16. Use it on Ada (RTX 4090, L40), Hopper (H100), or Blackwell.

### QAT vs PTQ for each recipe

QAT pays a ~1.67× training-time overhead on small models (Tiny Llama,
RTX 3090; see [Loss Trajectory](#loss-trajectory-1-chinchilla-tiny-llama)).
Whether that's worth it depends heavily on the recipe:

| Recipe | QAT vs PTQ delta (expected) | Recommendation |
|--------|---------------------------|----------------|
| `int8-dynamic-act-int4-weight` | Largest QAT benefit — int4 weights are aggressive enough that plain PTQ can drift noticeably. Measured Δ at 4.43M params is small (0.0013, see [Three-Way Comparison](#three-way-comparison-bf16--ptq--qat)); the gap is expected to widen at larger scale. | QAT if you care about the last point of eval loss; PTQ fine for prototyping. |
| `int4-weight-only` | Moderate QAT benefit. Per-group int4 + bf16 matmul is already quite robust. | PTQ first; reach for QAT only if eval drops more than you can absorb. |
| `float8-dynamic-act-float8-weight` | Minimal — fp8 is already near-lossless. | PTQ. QAT is rarely justified for fp8. |

### Recommended workflow

1. Train bf16 first. Establish your baseline eval loss / perplexity.
2. Run `forgather finalize --quantize <recipe>` on the bf16 model (PTQ).
   Eval the converted model. Most of the time this is good enough.
3. If PTQ eval is unacceptable, re-train with `--qat-recipe <recipe>` and
   convert. Compare the QAT-converted artifact's eval against the PTQ
   one. Decide if the training-time overhead is worth the gap.

This ordering minimizes wasted training cycles: you only pay the QAT
overhead when PTQ has already proven insufficient for *this specific
model + recipe combination*.

## How It Works

At trainer init, when `qat_recipe` is set:

```python
quantize_(model, QATConfig(base_config, step="prepare"))
```

`quantize_` walks the module tree and swaps each `nn.Linear` for a
`FakeQuantizedLinear` instance. On every forward pass:

1. Activations are quantize-then-dequantize through the activation fake
   quantizer (if the recipe has one).
2. Weights are quantize-then-dequantize through the weight fake quantizer.
3. The matmul runs in the original (bf16/fp32) dtype on the dequantized
   tensors.

In the backward pass nothing about this is special: gradients flow through
the standard linear backward in full precision, and the optimizer updates
the original full-precision weights. The fake quantizers don't have learned
parameters by default -- their scales and zero-points are derived from the
current weight/activation statistics every step.

At finalize, when `--quantize <recipe>` is set:

```python
# 1. Re-install fake quantizers on top of the loaded float weights
quantize_(model, QATConfig(base_config, step="prepare"))
# 2. Swap them for the real low-bit quantized linear ops
quantize_(model, QATConfig(base_config, step="convert"))
```

The first call is necessary because Forgather's sharded checkpoint saver
serialises `state_dict()` which returns *float* weights — the
`FakeQuantizedLinear` modules' scale/zero-point inner state is not
persistent. We re-install fake quantizers from the float weights and then
let convert compute the final low-bit weights and scales. The scales the
convert step picks are derived from the QAT-trained weight statistics, so
the QAT training-time accuracy benefit is preserved.

The result is a model whose `nn.Linear` modules are now torchao subclasses
(`Int8DynActInt4WeightLinear`, etc.). Forgather's `save_checkpoint` writes
the resulting state_dict as PyTorch `.bin` (safetensors is incompatible —
see below).

## Loss Trajectory: 1-Chinchilla Tiny Llama

Full-length training run of `examples/tutorials/tiny_llama:v2.yaml` (Tiny
Llama, 4.43M params, ~82.6M training tokens — chinchilla-optimal at
~20 tokens/param), single GPU (RTX 3090, sm_86, wopr), same seed, same
config. The baseline run uses the v2.yaml default precision settings (bf16
AMP via `mixed_precision: "bf16"`); the QAT run adds `--qat-recipe
int8-dynamic-act-int4-weight` on top.

| Eval step | bf16 AMP baseline (eval_loss) | QAT int8-act-int4-wt (eval_loss) | Δ (QAT − baseline) |
|-----------|-------------------------------|----------------------------------|--------------------|
| 642       | 2.0651                        | 2.0789                           | +0.0138            |
| 1284      | 1.6999                        | 1.7142                           | +0.0143            |
| 1926      | 1.5658                        | 1.5799                           | +0.0141            |
| 4494      | 1.3725                        | 1.3896                           | +0.0171            |
| 5136      | 1.3602                        | 1.3776                           | +0.0174            |
| **5140 (final)** | **1.3601**             | **1.3774**                       | **+0.0173**        |

Final train loss at step 5120 was 1.3352 vs 1.3534 (Δ +0.0182). The two
trajectories track each other from the very first eval through to
completion — QAT pays a stable ~+0.017 eval-loss premium throughout
training rather than a divergent late-training gap, which is the
encouraging signal: the model is learning under the fake-quant noise, not
just accumulating it.

**Wall-clock overhead.** Same GPU, same model, same data:

| Run | Wall time | Steps/sec | Tokens/sec |
|-----|-----------|-----------|------------|
| bf16 AMP baseline | 197 s | 26.1 | 419K |
| QAT int8-act-int4-wt | 329 s | 15.6 | 251K |

QAT is ~1.67× slower than the bf16 baseline (the cost of running the fake
quantizers in pure PyTorch in the forward pass). Whether it pays for
itself depends on what the converted artifact recovers — that comparison
needs `forgather eval` + inference-server support for quantized models
(tracked in #41 and #42).

## Save Format

`forgather finalize --quantize` always writes the converted artifact in
PyTorch (`.bin`) format. The `--safetensors` flag is silently disabled with
a warning when both are set: torchao's quantized tensor subclasses
(`Int8DynActInt4WeightLinear`, `Int4Tensor`, etc.) wrap multiple inner
tensors and don't expose a single `.storage().data_ptr()`, which is what
the safetensors writer requires. Until torchao ships explicit safetensors
serialization, `.bin` is the working save format.

The default `.bin` artifact loads cleanly through `torch.load` + the
torchao `quantize_(model, QATConfig(base_config, step="convert"))` re-cast
applied at load time. See the programmatic example below.

## PTQ Mode

`forgather finalize --quantize <recipe>` accepts any source model — it
does not require `--qat-recipe` at training time. The same
prepare-then-convert pipeline runs regardless; what changes is the
quality of the result:

- **QAT round-trip** (source was trained with `--qat-recipe`): the
  weights were already shaped under fake-quantization noise during
  training. The convert step recovers the QAT training-time accuracy
  benefit. This is the full intended workflow.
- **PTQ** (plain bf16 source, no QAT at training time): the recipe is
  applied to weights that have not seen quantization noise. The result
  is bog-standard post-training quantization — a valid, deployable
  low-bit artifact, but without the QAT accuracy benefit.

PTQ example:

```bash
# Plain bf16 training, no --qat-recipe
forgather -t config.yaml train

# Same finalize flag, plain source — this is PTQ
forgather finalize output_models/my_bf16_run out/my_bf16_run_int8_int4 \
    --quantize int8-dynamic-act-int4-weight
```

This is the path used for the AMP-baseline / PTQ / QAT three-way
comparison: train the same model once in plain bf16, then run finalize
twice (one source bf16, one source QAT) with the same `--quantize`
recipe and compare the eval results. See [Three-Way
Comparison](#three-way-comparison-bf16--ptq--qat) below for measured
numbers on Tiny Llama.

## Evaluating Quantized Models

`forgather eval` loads `--quantize`-finalized models with no extra flag:

```bash
# Same invocation as for a bf16 model — eval autodetects the quantized
# artifact and installs the right linear modules via the native loader.
forgather -p examples/tutorials/tiny_llama eval test tinystories \
    -M /path/to/quantized_model
```

How it works: at finalize time, `--quantize` writes a
`quantization_config` block into `config.json` with the recipe.
Forgather's native checkpoint loader
(`forgather.ml.sharded_checkpoint.load_checkpoint`) reads that block,
or — as a fallback when the block is absent — scans the first shard for
torchao tensor subclasses. When quantization is detected, the loader
installs the matching quantized linear modules (`quantize_(model,
QATConfig(base_config, step="convert"))`) on the constructed model
*before* `load_state_dict` runs, so the saved tensor subclasses land in
slots that know how to hold them.

This is built into the native loader, so it applies uniformly to every
tool that loads via Forgather checkpoints (`-c`):

- `forgather eval test ... -M <dir>` (and its `--checkpoint PATH` variant)
- `forgather inf server -m <dir> --from-checkpoint`
- Trainer resume (`resume_from_checkpoint`)

No caller-side recipe flag, no marker file. The check is purely
additive — bf16 models load through the exact same path with no
quantization step.

### Three-Way Comparison: bf16 / PTQ / QAT

Full eval against the Tiny Stories test split for the 4.43M Tiny Llama
trained at 1-Chinchilla on a single RTX 3090 (matching the [Loss
Trajectory](#loss-trajectory-1-chinchilla-tiny-llama) setup above), all
three using `int8-dynamic-act-int4-weight`:

| Model | eval_loss | perplexity | Δ vs bf16 |
|-------|-----------|------------|-----------|
| bf16 baseline | 1.3656 | 3.918 | — |
| PTQ on bf16 baseline | 1.3917 | 4.022 | +0.0262 |
| QAT-trained + converted | 1.3905 | 4.017 | +0.0249 |

At this scale (4.43M params, recipe = int4 weights / int8 dynamic
activations), QAT shaves about **0.0013 eval-loss** off PTQ — a real
but small gain. Whether QAT's ~1.67× training-time overhead pays for
that depends on your tolerance for the +0.025 eval-loss premium that
quantization itself imposes (PTQ buys you almost all of the win at zero
training cost). QAT is expected to scale better at larger models and
more aggressive recipes — measure your own setup before committing.

## Programmatic Usage

```python
from forgather.ml.trainer import Trainer, TrainingArguments

args = TrainingArguments(
    output_dir="output_models/my_qat_run",
    qat_recipe="int8-dynamic-act-int4-weight",
    # ... other training args
)

trainer = Trainer(
    args=args,
    model_init=model_factory,
    train_dataset=train_dataset,
)
trainer.train()
```

To run convert programmatically:

```python
from torchao.quantization import quantize_
from torchao.quantization.qat import QATConfig
from forgather.ml.qat_recipes import recipe_to_base_config

base_config = recipe_to_base_config("int8-dynamic-act-int4-weight")
quantize_(model, QATConfig(base_config, step="convert"))
model.save_pretrained("out/my_quantized_model", safe_serialization=True)
```

## Out of Scope

The v1 integration intentionally omits a few torchao QAT knobs that aren't
needed for the common case:

- **Auto-convert at training end**: convert is run by `forgather finalize`,
  not the trainer. Keeps training and deployment concerns separated.
- **Custom `group_size` / granularity flags on the CLI**: the per-recipe
  defaults in `qat_recipes.py` are the standard values. Edit them locally
  if you need to experiment.
- **Range learning** (learned per-channel scales): torchao supports it via
  `IntxFakeQuantizeConfig(range_learning=True)`, but the v1 recipes leave
  it off.

## See Also

- [FP8 Training](fp8-training.md) -- the other torchao Linear-swap recipe;
  mutually exclusive with QAT.
- [Finalizing a Trained Model](../guides/finalize-model.md) -- the
  `forgather finalize` reference (including `--quantize`).
