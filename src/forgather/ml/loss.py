import contextlib
import functools
import logging
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.functional import cross_entropy

from forgather.ml.distributed import prefix_logger_rank

logger = logging.getLogger(__name__)
prefix_logger_rank(logger)


def _causal_loss_fn(logits: Tensor, labels: Tensor) -> Tensor:
    # Shift so that tokens < n predict n
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()

    loss = cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        # labels with this value are ignored when computing loss
        ignore_index=-100,
        reduction="mean",
    )

    return loss


def _chunked_causal_loss_fn(
    logits: Tensor,
    labels: Tensor,
    chunk_size: int = 4096,
    ignore_index: int = -100,
) -> Tensor:
    """
    Compute causal cross-entropy loss with chunked vocabulary processing.

    This reduces peak memory by processing the vocabulary in chunks rather than
    materializing the full [batch*seq, vocab_size] logits tensor at once.

    Uses the log-sum-exp trick to compute cross-entropy correctly across chunks:
    1. Compute max logit value across all chunks (for numerical stability)
    2. For each chunk: compute exp(logits - max) and accumulate
    3. Compute log(sum_exp) and final cross-entropy

    Parameters
    ----------
    logits : Tensor
        [batch, seq_len, vocab_size] unnormalized logits
    labels : Tensor
        [batch, seq_len] target token indices
    chunk_size : int, optional
        Number of vocabulary elements to process at once
    ignore_index : int, optional
        Label value to ignore in loss computation

    Returns
    -------
    Tensor
        Scalar loss tensor
    """
    # Shift so that tokens < n predict n
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()

    # Flatten to [N, vocab_size] where N = batch * (seq_len - 1)
    flat_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_labels = shift_labels.view(-1)

    vocab_size = flat_logits.size(-1)
    n_tokens = flat_logits.size(0)

    # Mask for valid (non-ignored) tokens
    valid_mask = flat_labels != ignore_index
    n_valid = valid_mask.sum()

    if n_valid == 0:
        return torch.tensor(0.0, device=logits.device, dtype=logits.dtype)

    # Step 1: Find global max logit for numerical stability (only over valid tokens)
    max_logit = torch.full(
        (n_tokens,), float("-inf"), device=logits.device, dtype=logits.dtype
    )

    for start_idx in range(0, vocab_size, chunk_size):
        end_idx = min(start_idx + chunk_size, vocab_size)
        chunk_logits = flat_logits[:, start_idx:end_idx]
        chunk_max = chunk_logits.max(dim=-1).values
        max_logit = torch.maximum(max_logit, chunk_max)

    # Step 2: Accumulate exp(logits - max) and compute target logits
    sum_exp = torch.zeros(n_tokens, device=logits.device, dtype=logits.dtype)
    target_logits = torch.zeros(n_tokens, device=logits.device, dtype=logits.dtype)

    for start_idx in range(0, vocab_size, chunk_size):
        end_idx = min(start_idx + chunk_size, vocab_size)
        chunk_logits = flat_logits[:, start_idx:end_idx]

        # Accumulate exp(logit - max) for log-sum-exp
        chunk_exp = torch.exp(chunk_logits - max_logit.unsqueeze(-1))
        sum_exp += chunk_exp.sum(dim=-1)

        # Extract target logits for tokens whose labels fall in this chunk
        chunk_labels = flat_labels - start_idx
        in_chunk = (chunk_labels >= 0) & (chunk_labels < (end_idx - start_idx))

        if in_chunk.any():
            # Gather the logits corresponding to the true labels in this chunk
            indices = chunk_labels[in_chunk].unsqueeze(-1)
            selected_logits = torch.gather(
                chunk_logits[in_chunk], dim=-1, index=indices
            ).squeeze(-1)
            target_logits[in_chunk] = selected_logits

    # Step 3: Compute cross-entropy = -target_logit + log(sum_exp)
    # CE = -log(exp(target_logit - max) / sum_exp)
    #    = -(target_logit - max) + log(sum_exp)
    #    = -target_logit + max + log(sum_exp)
    log_sum_exp = max_logit + torch.log(sum_exp)
    token_losses = -target_logits + log_sum_exp

    # Step 4: Apply mask and reduce
    valid_losses = token_losses[valid_mask]
    loss = valid_losses.mean()

    return loss


class CausalLoss:
    def __init__(self, compile=False):
        super().__init__()
        if compile:
            self.loss_fn = torch.compile(_causal_loss_fn)
        else:
            self.loss_fn = _causal_loss_fn
        self.compile = compile

    def __repr__(self):
        return f"{type(self).__name__}(compile={self.compile})"

    def __call__(self, logits: Tensor, labels: Tensor) -> Tensor:
        return self.loss_fn(logits, labels)


class ChunkedCausalLoss:
    """
    Memory-efficient causal loss for large vocabulary models.

    Processes vocabulary in chunks to reduce peak memory usage. Particularly
    beneficial for models with very large vocabularies (e.g., 150K+ tokens)
    where full logits tensor can consume several GB of memory.

    Memory savings example (Qwen3 with vocab_size=151936):
    - Standard loss: ~5GB for logits alone (batch=8, seq=2048, bf16)
    - Chunked loss (chunk_size=4096): ~140MB peak per chunk

    Parameters
    ----------
    chunk_size : int, optional
        Number of vocabulary elements to process at once.
        Smaller values use less memory but increase computation time.
        Recommended: 4096-8192 for vocabularies over 100K.
    compile : bool, optional
        Whether to use torch.compile() for the loss function.
        Note: Compilation may reduce chunking benefits.
    """

    def __init__(self, chunk_size: int = 4096, compile: bool = False):
        super().__init__()
        self.chunk_size = chunk_size
        self.compile = compile

        if compile:
            # Note: torch.compile may try to fuse chunks, reducing memory benefit
            self.loss_fn = torch.compile(
                lambda logits, labels: _chunked_causal_loss_fn(
                    logits, labels, chunk_size=self.chunk_size
                )
            )
        else:
            self.loss_fn = lambda logits, labels: _chunked_causal_loss_fn(
                logits, labels, chunk_size=self.chunk_size
            )

    def __repr__(self):
        return f"{type(self).__name__}(chunk_size={self.chunk_size}, compile={self.compile})"

    def __call__(self, logits: Tensor, labels: Tensor) -> Tensor:
        return self.loss_fn(logits, labels)


class LinearCrossEntropyLoss:
    """
    General wrapper for fused linear + cross-entropy implementations.

    This class provides a unified interface for different fused loss implementations,
    supporting automatic fallback and dependency injection. It solves the memory
    problem for large vocabulary models by computing loss directly from hidden states
    without materializing the full logits tensor.

    Supported implementations:
    - "cce": Apple's Cut Cross-Entropy (Triton kernels, best memory: 83% reduction)
    - "liger": LinkedIn's Liger Kernel (best framework integration, 60% reduction)
    - "pytorch": Pure PyTorch implementation (best compatibility, 43% reduction)
    - "auto": Automatically select best available (tries Liger → CCE → PyTorch)

    Memory savings example (Qwen3 1.7B, vocab=151936, batch=1, seq=4096):
    - Standard approach: 10.5 GB peak
    - Apple CCE: 1.8 GB (83% reduction)
    - Liger: ~5 GB (50% reduction, estimated)
    - PyTorch: 6.0 GB (43% reduction)

    Parameters
    ----------
    output_embeddings : nn.Module
        The output layer from model.get_output_embeddings().
        Can be nn.Linear or any module with .weight and optional .bias
    impl : str, optional
        Implementation to use ("cce", "liger", "pytorch", "auto")
    chunk_size : int, optional
        For pytorch impl, chunk size for vocabulary processing
    ignore_index : int, optional
        Label value to ignore in loss computation
    **kwargs
        Additional arguments passed to the underlying implementation

    Examples
    --------
    Usage:
        # Extract output embeddings from model
        output_embeddings = model.get_output_embeddings()

        # Create fused loss with automatic backend selection
        loss_fn = LinearCrossEntropyLoss(
            output_embeddings=output_embeddings,
            impl="auto"  # or "cce", "liger", "pytorch"
        )

        # Use in trainer (trainer detects via hasattr(loss_fn, 'forward_logits'))
        trainer = Trainer(
            model=model,
            compute_loss_func=loss_fn,
            ...
        )

        # Direct usage
        loss = loss_fn(hidden_states, labels)  # Training
        logits = loss_fn.forward_logits(hidden_states)  # Inference

    Integration with Trainer:
        The trainer automatically detects fused loss via hasattr(loss_fn, 'forward_logits').
        When detected:
        1. Model returns hidden states instead of logits
        2. Trainer extracts hidden states from model outputs
        3. Loss is computed directly: loss_fn(hidden_states, labels)
    """

    weight: Tensor
    bias: Optional[Tensor]

    def __init__(
        self,
        output_embeddings: nn.Module,
        impl: str = "auto",
        chunk_size: int = 4096,
        ignore_index: int = -100,
        compile: bool = False,
        softcap: Optional[float] = None,
        **kwargs,
    ):
        self.output_embeddings = output_embeddings
        self.requested_impl = impl
        self.chunk_size = chunk_size
        self.ignore_index = ignore_index
        self.compile = compile
        self.kwargs = kwargs

        # Extract weight and bias from output embeddings
        _weight = output_embeddings.weight
        if not isinstance(_weight, Tensor):
            raise TypeError(
                f"Expected output_embeddings.weight to be a Tensor, got {type(_weight)}"
            )
        self.weight = _weight
        self.bias = getattr(output_embeddings, "bias", None)

        # Auto-discover softcap from the lm_head module if not explicitly provided.
        # Models like Gemma attach a ``softcap`` attribute to their lm_head module
        # (via SoftcappedLinear). The fused-loss path bypasses the lm_head's forward,
        # so we read the softcap value directly off the module here and apply it
        # inside each backend.
        if softcap is None:
            softcap = getattr(output_embeddings, "softcap", None)
        self.softcap = softcap

        # Select and initialize implementation
        self.actual_impl, self._compute_fn = self._select_implementation(impl, **kwargs)
        if self.compile:
            self._compute_fn = torch.compile(self._compute_fn)

    def _select_implementation(
        self, impl: str, impl_was_auto: bool = False, **kwargs
    ) -> tuple[str, Callable[..., Any]]:
        """
        Select and initialize the loss implementation.

        Returns
        -------
        tuple of (str, Callable)
            (actual_impl_name, compute_function)
        """

        # Detect DTensor weights (FSDP2-sharded lm_head). None of the three
        # backends — CCE, Liger, or pytorch chunked — handle DTensor inputs:
        # CCE and Liger are Triton kernels that expect plain tensors and
        # silently produce zero gradients, and the pytorch path does a
        # ``hidden_states @ weight.T`` which mixes plain tensor with DTensor
        # and raises "aten.mm.default got mixed torch.Tensor and DTensor".
        # Fused loss under FSDP2 requires either gathering the full lm_head
        # weight up front (losing the memory benefit) or a DTensor-native
        # implementation; neither is in place yet, so refuse construction
        # here and let the caller fall back to the standard logits path.
        try:
            from torch.distributed.tensor import DTensor as _DTensor
        except ImportError:
            _DTensor = None  # type: ignore[assignment]
        weight_is_dtensor = _DTensor is not None and isinstance(self.weight, _DTensor)

        if weight_is_dtensor:
            raise RuntimeError(
                "LinearCrossEntropyLoss cannot be constructed against a "
                "DTensor lm_head weight (detected FSDP2 / tensor-parallel "
                "sharding). None of the CCE / Liger / pytorch backends "
                "handle DTensor inputs correctly: CCE and Liger silently "
                "produce zero gradients, and the pytorch chunked path "
                "raises on the hidden_states @ weight.T matmul. Disable "
                "fused loss for the sharded code path (the FSDP2 trainer "
                "does this automatically) and use the standard logits "
                "path, whose lm_head forward composes with FSDP2 via the "
                "normal all_gather hooks."
            )

        if impl == "auto":
            if self.bias is not None:
                # Only pytorch support bias at present
                candidates = ["pytorch"]
            else:
                # Try implementations in order: CCE → Liger → PyTorch
                # CCE because it's almost as fast as Liger, but works with validation.
                candidates = ["cce", "liger", "pytorch"]

            for candidate in candidates:
                try:
                    actual_impl, compute_fn = self._select_implementation(
                        candidate, impl_was_auto=True, **kwargs
                    )
                    logger.info(
                        f"LinearCrossEntropyLoss: auto-selected '{actual_impl}' implementation"
                    )
                    return actual_impl, compute_fn
                except (ImportError, RuntimeError) as e:
                    logger.debug(
                        f"LinearCrossEntropyLoss: {candidate} not available: {e}"
                    )
                    continue

            raise RuntimeError(
                "No fused cross-entropy implementation available. "
                "Install cut-cross-entropy or liger-kernel, or use impl='pytorch'"
            )

        elif impl == "cce":
            assert self.bias is None, "Bias is not supported by CCE v25.1.1"

            try:
                # Detect which kwargs the installed version supports by
                # inspecting the function signature.  The pip-installable
                # v25.1.1 lacks accum_e_fp32 / accum_c_fp32 (among others);
                # the source-installable v25.9.3+ has them.
                import inspect

                from cut_cross_entropy import linear_cross_entropy

                _cce_params = set(
                    inspect.signature(linear_cross_entropy).parameters.keys()
                )
                self._cce_supported_params = _cce_params

                self.cce_impl = kwargs.get("cce_impl", "cce")
                if self.cce_impl == "cce" and not (
                    self.weight.dtype == torch.bfloat16
                    or self.weight.dtype == torch.float16
                ):
                    logger.warning(
                        "Optimized Cross-Cut-Entropy implementation requires bfloat16 or float16 dtype. Using 'torch_compile'"
                    )
                    self.cce_impl = "torch_compile"

                # For half-precision weights, default to fp32 gradient accumulation
                # to prevent spectral norm explosion in lm_head during training.
                # When explicitly requested, warn instead of overriding.
                _has_fp32_accum = "accum_e_fp32" in _cce_params
                if self.weight.dtype in (torch.bfloat16, torch.float16):
                    if _has_fp32_accum:
                        if impl_was_auto:
                            self.kwargs.setdefault("accum_e_fp32", True)
                            self.kwargs.setdefault("accum_c_fp32", True)
                        else:
                            if not kwargs.get("accum_e_fp32", False):
                                logger.warning(
                                    "CCE with %s weights: accum_e_fp32 is not enabled. "
                                    "This may cause numerical instability (lm_head spectral norm explosion) "
                                    "during long training runs. Consider setting accum_e_fp32=True.",
                                    self.weight.dtype,
                                )
                            if not kwargs.get("accum_c_fp32", False):
                                logger.warning(
                                    "CCE with %s weights: accum_c_fp32 is not enabled. "
                                    "This may cause numerical instability (lm_head spectral norm explosion) "
                                    "during long training runs. Consider setting accum_c_fp32=True.",
                                    self.weight.dtype,
                                )
                    else:
                        logger.warning(
                            "Installed cut-cross-entropy does not support "
                            "accum_e_fp32/accum_c_fp32 (needed for numerical stability "
                            "with %s weights). Training may exhibit lm_head spectral "
                            "norm explosion. Install from source:\n"
                            '  pip install "cut-cross-entropy @ '
                            'git+https://github.com/apple/ml-cross-entropy.git@b7a02791b234e187b524fb1dba6a812d521b203a"',
                            self.weight.dtype,
                        )

                logger.info(
                    f"LinearCrossEntropyLoss: using Apple CCE ({self.cce_impl}), "
                    f"kwargs={self.kwargs}"
                )
                return "cce", self._compute_cce
            except ImportError as e:
                raise ImportError(
                    "cut-cross-entropy not installed. Install with:\n"
                    '  pip install "cut-cross-entropy @ git+https://github.com/apple/ml-cross-entropy.git@b7a02791b234e187b524fb1dba6a812d521b203a"'
                ) from e

        elif impl == "liger":
            assert not self.bias, "Liger does not support bias"

            try:
                from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

                # For half-precision weights, default to fp32 accumulation
                # to prevent spectral norm explosion in lm_head during training.
                liger_kwargs = dict(self.kwargs)
                if self.weight.dtype in (torch.bfloat16, torch.float16):
                    if impl_was_auto:
                        liger_kwargs.setdefault("accum_dtype", torch.float32)
                    elif liger_kwargs.get("accum_dtype") is None:
                        logger.warning(
                            "Liger with %s weights: accum_dtype is not set. "
                            "This may cause numerical instability (lm_head spectral norm explosion) "
                            "during long training runs. Consider setting accum_dtype=torch.float32.",
                            self.weight.dtype,
                        )

                logger.info(
                    f"LinearCrossEntropyLoss: using Liger Kernel, kwargs={liger_kwargs}, "
                    f"softcap={self.softcap}"
                )

                # Initialize Liger loss function
                self._liger_loss = LigerFusedLinearCrossEntropyLoss(
                    ignore_index=self.ignore_index,
                    softcap=self.softcap,
                    **liger_kwargs,
                )
                return "liger", self._compute_liger
            except ImportError as e:
                raise ImportError(
                    "liger-kernel not installed. Install with:\n"
                    "  pip install liger-kernel"
                ) from e

        elif impl == "pytorch":
            logger.info(
                f"LinearCrossEntropyLoss: using pure PyTorch, kwargs={self.kwargs}"
            )
            return "pytorch", self._compute_pytorch

        else:
            raise ValueError(
                f"Unknown implementation: {impl}. "
                "Must be one of: 'auto', 'cce', 'liger', 'pytorch'"
            )

    def _compute_cce(self, hidden_states: Tensor, labels: Tensor) -> Tensor:
        """Use Apple's CCE implementation."""
        from cut_cross_entropy import linear_cross_entropy

        # Filter kwargs to only those the installed version accepts.
        cce_kwargs = {
            k: v for k, v in self.kwargs.items() if k in self._cce_supported_params
        }

        return linear_cross_entropy(
            hidden_states,
            self.weight,
            labels,
            # Bias is not supported by v25.1.1
            # bias=self.bias,
            shift=True,  # Automatic causal shifting
            ignore_index=self.ignore_index,
            softcap=self.softcap,
            impl=self.cce_impl,
            reduction="mean",
            **cce_kwargs,
        )

    def _compute_liger(self, hidden_states: Tensor, labels: Tensor) -> Tensor:
        """Use Liger Kernel implementation."""
        # Liger expects: loss_fn(weight, input, target)
        # Shift for causal prediction
        shift_hidden = hidden_states[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        # Flatten
        flat_hidden = shift_hidden.view(-1, shift_hidden.size(-1))
        flat_labels = shift_labels.view(-1)

        return self._liger_loss(self.weight, flat_hidden, flat_labels)

    def _compute_pytorch(self, hidden_states: Tensor, labels: Tensor) -> Tensor:
        """Use pure PyTorch chunked implementation."""
        # Shift for causal prediction
        shift_hidden = hidden_states[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        # Flatten
        flat_hidden = shift_hidden.view(-1, shift_hidden.size(-1))
        flat_labels = shift_labels.view(-1)

        # Use the same chunked cross-entropy logic as FusedLinearCrossEntropy
        return self._fused_linear_cross_entropy_pytorch(
            flat_hidden,
            flat_labels,
            self.weight,
            self.bias,
            chunk_size=self.chunk_size,
            ignore_index=self.ignore_index,
            softcap=self.softcap,
        )

    def _fused_linear_cross_entropy_pytorch(
        self,
        hidden_states: Tensor,
        labels: Tensor,
        weight: Tensor,
        bias: Optional[Tensor],
        chunk_size: int,
        ignore_index: int,
        softcap: Optional[float] = None,
    ) -> Tensor:
        """
        Pure PyTorch implementation of fused linear + cross-entropy.

        This is the same algorithm as FusedLinearCrossEntropy._fused_forward_loss,
        but as a standalone function for use with external weight matrices.

        If ``softcap`` is provided, ``cap * tanh(chunk_logits / cap)`` is applied
        to each materialized vocab chunk immediately after the linear, before any
        reduction. Softcap is element-wise so it commutes with the chunk boundary.
        """
        n_tokens = hidden_states.size(0)
        vocab_size = weight.size(0)

        # Ensure weight and bias match hidden_states dtype (for mixed precision training)
        if weight.dtype != hidden_states.dtype:
            weight = weight.to(hidden_states.dtype)
        if bias is not None and bias.dtype != hidden_states.dtype:
            bias = bias.to(hidden_states.dtype)

        # Mask for valid tokens
        valid_mask = labels != ignore_index
        n_valid = valid_mask.sum()

        if n_valid == 0:
            return torch.tensor(
                0.0, device=hidden_states.device, dtype=hidden_states.dtype
            )

        # Step 1: Find max logit across all vocab chunks
        max_logit = torch.full(
            (n_tokens,),
            float("-inf"),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

        for start_idx in range(0, vocab_size, chunk_size):
            end_idx = min(start_idx + chunk_size, vocab_size)
            chunk_weight = weight[start_idx:end_idx]
            chunk_bias = bias[start_idx:end_idx] if bias is not None else None
            chunk_logits = F.linear(hidden_states, chunk_weight, chunk_bias)
            if softcap is not None:
                chunk_logits = softcap * torch.tanh(chunk_logits / softcap)

            chunk_max = chunk_logits.max(dim=-1).values
            max_logit = torch.maximum(max_logit, chunk_max)

        # Step 2: Accumulate exp(logits - max) and extract target logits
        sum_exp = torch.zeros(
            n_tokens, device=hidden_states.device, dtype=hidden_states.dtype
        )
        target_logits = torch.zeros(
            n_tokens, device=hidden_states.device, dtype=hidden_states.dtype
        )

        for start_idx in range(0, vocab_size, chunk_size):
            end_idx = min(start_idx + chunk_size, vocab_size)
            chunk_weight = weight[start_idx:end_idx]
            chunk_bias = bias[start_idx:end_idx] if bias is not None else None
            chunk_logits = F.linear(hidden_states, chunk_weight, chunk_bias)
            if softcap is not None:
                chunk_logits = softcap * torch.tanh(chunk_logits / softcap)

            # Accumulate exp(logit - max)
            chunk_exp = torch.exp(chunk_logits - max_logit.unsqueeze(-1))
            sum_exp += chunk_exp.sum(dim=-1).to(sum_exp.dtype)

            # Extract target logits for labels in this chunk
            chunk_labels = labels - start_idx
            in_chunk = (chunk_labels >= 0) & (chunk_labels < (end_idx - start_idx))

            if in_chunk.any():
                indices = chunk_labels[in_chunk].unsqueeze(-1)
                selected_logits = torch.gather(
                    chunk_logits[in_chunk], dim=-1, index=indices
                ).squeeze(-1)
                target_logits[in_chunk] = selected_logits.to(target_logits.dtype)

        # Step 3: Compute cross-entropy
        log_sum_exp = max_logit + torch.log(sum_exp)
        token_losses = -target_logits + log_sum_exp

        # Step 4: Apply mask and reduce
        valid_losses = token_losses[valid_mask]
        loss = valid_losses.mean()

        return loss

    def __call__(self, hidden_states: Tensor, labels: Tensor) -> Tensor:
        """
        Compute fused loss from hidden states.

        Parameters
        ----------
        hidden_states : Tensor
            [batch, seq_len, hidden_dim]
        labels : Tensor
            [batch, seq_len] target token indices

        Returns
        -------
        Tensor
            Scalar loss tensor
        """
        return self._compute_fn(hidden_states, labels)

    def forward_logits(self, hidden_states: Tensor) -> Tensor:
        """
        Inference mode: materialize logits for generation.

        This method is used by the trainer to detect fused loss capability.

        Parameters
        ----------
        hidden_states : Tensor
            [batch, seq_len, hidden_dim]

        Returns
        -------
        Tensor
            logits: [batch, seq_len, vocab_size]
        """
        logits = F.linear(hidden_states, self.weight, self.bias)
        if self.softcap is not None:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits

    def __repr__(self):
        return (
            f"{type(self).__name__}("
            f"impl='{self.actual_impl}', "
            f"vocab_size={self.weight.size(0)}, "
            f"hidden_dim={self.weight.size(1)}, "
            f"chunk_size={self.chunk_size}, "
            f"softcap={self.softcap}, "
            f"compile={self.compile})"
        )


class RescaleLoss:
    """Rescales loss by specified factor

    This is adapted from Torch Titan
    """

    def __init__(self, unwrapped_loss_fn, scale_factor):
        self.unwrapped_loss_fn = unwrapped_loss_fn
        self.scale_factor = scale_factor
        self.skip_rescale = False

        functools.update_wrapper(self, unwrapped_loss_fn, updated=tuple())

    def __call__(self, *args, **kwargs):
        loss = self.unwrapped_loss_fn(*args, **kwargs)
        if self.skip_rescale:
            return loss
        return loss * self.scale_factor

    @contextlib.contextmanager
    def no_rescale(self):
        """Context manager for disabling rescaling"""
        previous = self.skip_rescale
        self.skip_rescale = True
        try:
            yield
        finally:
            self.skip_rescale = previous
