"""GPTQ core: quantize one weight matrix using second-order (Hessian) information.

Paper: Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative
Pre-trained Transformers" (ICLR 2023), https://arxiv.org/abs/2210.17323

Problem solved for every ``nn.Linear`` (weight ``W``, shape ``[rows, cols]``)::

    Q* = argmin_Q || W X^T - Q X^T ||_F^2      with Q restricted to the quant grid

where ``X`` (``[n, cols]``) are the layer's inputs on some calibration data.
The objective is quadratic, with Hessian ``H = 2 X^T X`` (``[cols, cols]``),
identical for every row, so all rows are processed in parallel.

Algorithm (Optimal Brain Quantization, column by column)::

    for each column j (left to right):
        q_j  = quant(w_j)                               # round the column
        err  = (w_j - q_j) / [H^-1]_jj                  # scaled error
        w_k -= err * [H^-1]_jk     for all k > j        # compensate in the remaining columns
        drop column j from H^-1                         # one Gaussian-elimination step

GPTQ's three tricks that make this fast enough for LLMs:
  1. Same column order for all rows  -> the H^-1 updates are shared by every row.
  2. Lazy batch updates               -> update the "far" columns once per block of B columns.
  3. Cholesky of H^-1                 -> the rows of the upper Cholesky factor already contain
                                         every "H^-1 with previous columns eliminated" we need.
"""

from __future__ import annotations

import math  # noqa: F401 -- handy for Exercise 1

import torch
import torch.nn as nn

from .utils import GPTQConfig, QParams, compute_qparams, fake_quantize


# --------------------------------------------------------------------------- #
# Hessian
# --------------------------------------------------------------------------- #


def compute_hessian(input_activations: torch.Tensor) -> torch.Tensor:
    """One-shot Hessian of the layer-wise objective: ``H = 2/n * X^T X``.

    Args:
        input_activations: Layer inputs, shape ``[..., cols]``; every leading
            dimension (batch, sequence) is treated as one more sample.

    The ``1/n`` normalization does not change the minimizer; it only keeps the
    numbers in a sane range. Dampening is applied later (``prepare_hessian_inverse``).
    """
    X = input_activations.reshape(-1, input_activations.shape[-1]).float()
    return 2.0 / X.shape[0] * (X.T @ X)


class GPTQ:
    """GPTQ state for one ``nn.Linear``: accumulates H, then quantizes the weight in place.

    Usage::

        g = GPTQ(layer)
        handle = layer.register_forward_hook(lambda m, inp, out: g.add_batch(inp[0]))
        ... run calibration data through the model ...
        handle.remove()
        g.quantize(GPTQConfig(bits=4, group_size=128))
    """

    def __init__(self, layer: nn.Linear):
        if not isinstance(layer, nn.Linear):
            raise TypeError(f"GPTQ only supports nn.Linear, got {type(layer).__name__}")
        self.layer = layer
        self.columns = layer.weight.shape[1]
        self.H = torch.zeros(self.columns, self.columns, device=layer.weight.device, dtype=torch.float32)
        self.nsamples = 0

    @torch.no_grad()
    def add_batch(self, inp: torch.Tensor) -> None:
        """Fold a batch of layer inputs into the running Hessian estimate.

        After all batches, ``self.H`` must equal ``compute_hessian(cat(all inputs))``.

        # ------------------------------------------------------------------ #
        # EXERCISE 1  (test: test_add_batch_matches_one_shot_hessian)
        # ------------------------------------------------------------------ #
        Calibration data arrives in many small batches (one forward hook call
        per sample) and you cannot keep all activations in memory: a 2048-token
        sample of Qwen-1.5B's down_proj input is already 2048 x 8960 floats.
        So maintain H as a *running mean* of 2 x x^T over every token seen.

        Hints:
          * ``inp`` may be [batch, seq, cols] or [n, cols]. Every token is one
            sample: flatten all leading dims -> X of shape [n_new, cols].
            Convert to float32 (the model runs in bf16; X^T X in bf16 is bad).
          * If H currently holds  (2 / n_old) * sum_old x x^T, then the mean
            over n_old + n_new samples is
                H_new = H_old * n_old / (n_old + n_new)  +  (2 / (n_old + n_new)) * X^T X
          * Update ``self.nsamples`` too.
          * (Optional trick) multiplying X by sqrt(2 / n_total) before X^T X
            avoids building a second [cols, cols] temporary.
        """
        # TODO: implement the running-mean Hessian update.
        inp_new = inp.reshape(-1, self.columns).to(torch.float32)
        n_new = inp_new.shape[0]
        incomingHessian = 2 * inp_new.T @ inp_new
        self.H =  ( (self.H * self.nsamples) + incomingHessian) /  (self.nsamples + n_new)
        self.nsamples = self.nsamples + n_new
        


    @torch.no_grad()
    def quantize(self, config: GPTQConfig) -> dict[str, float]:
        """Run GPTQ on ``self.layer.weight`` (in place) and free the Hessian."""
        if self.nsamples == 0:
            raise RuntimeError("add_batch() was never called: no calibration data for this layer.")
        weight = self.layer.weight
        Q, losses = gptq_quantize_weight(weight.data, self.H, config)
        weight.data.copy_(Q.to(weight.dtype))
        self.free()
        return {"loss": losses.sum().item(), "nsamples": float(self.nsamples)}

    def free(self) -> None:
        self.H = None  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# GPTQ building blocks
# --------------------------------------------------------------------------- #


def prepare_hessian_inverse(H: torch.Tensor, W: torch.Tensor, damp_percent: float) -> torch.Tensor:
    """Turn ``H`` into the upper Cholesky factor of ``H^-1`` used by the GPTQ loop.

    Mutates ``H`` and ``W`` in place (dead columns + dampening).

    Returns:
        ``U`` (``[cols, cols]``, upper triangular) with ``U^T U = (H + damp I)^-1``.

    # ---------------------------------------------------------------------- #
    # EXERCISE 2  (tests: test_prepare_hessian_inverse_*)
    # ---------------------------------------------------------------------- #
    WHY a Cholesky factor? In OBQ, after quantizing column j you must remove j
    from the problem: H_F^-1 <- H_F^-1 - (H_F^-1[:, j] H_F^-1[j, :]) / H_F^-1[j, j].
    Doing that for every column costs O(cols^3) per column. But look at what the
    loop actually *uses* at step j: only row j of the current H_F^-1, from j on.
    Those rows, divided by sqrt of their diagonal, are exactly the rows of the
    UPPER Cholesky factor U of H^-1 (Cholesky is "Gaussian elimination stored").
    So one Cholesky up front replaces all the per-column updates, and in the
    main loop  Hinv[j, j] = d  and  Hinv[j, j:] / d  give what OBQ needs.
    Cholesky is also more numerically stable than repeated inverse updates.

    Steps / hints:
      1. Dead columns: features that were always 0 in the calibration data have
         H[i, i] == 0, which makes H singular. Find them (``torch.diag(H) == 0``),
         set H[i, i] = 1 and W[:, i] = 0 (the weight never affects the output).
         Careful: ``H[dead, dead] = 1`` with a boolean mask on both dims does
         what you want here; ``W[:, dead] = 0`` too.
      2. Dampening: add  lambda = damp_percent * mean(diag(H))  to the diagonal
         (``H.diagonal().add_(...)``). Without it, Cholesky can fail on the
         nearly singular H of real LLM activations.
      3. Inverse via Cholesky: ``L = torch.linalg.cholesky(H)`` then
         ``torch.cholesky_inverse(L)`` gives H^-1 (cheaper/stabler than linalg.inv).
      4. Return the UPPER Cholesky factor of H^-1:
         ``torch.linalg.cholesky(Hinv, upper=True)``.
    """
    # TODO: dead columns, dampening, inverse, upper Cholesky of the inverse.
    
    dead = torch.diag(H) == 0
    H[dead,dead] = 1
    W[:, dead] = 0
    H.diagonal().add_(damp_percent * torch.diag(H).mean())
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper = True)
    return Hinv


def _gptq_blocks(W: torch.Tensor, Hinv: torch.Tensor, config: GPTQConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """The GPTQ main loop. ``W`` is modified in place.

    Args:
        W: Float32 weight ``[rows, cols]`` (already permuted if act_order).
        Hinv: Upper Cholesky factor of ``H^-1`` from ``prepare_hessian_inverse``.

    Returns:
        ``(Q, losses)``: fake-quantized weight and per-element loss, both ``[rows, cols]``.

    # ---------------------------------------------------------------------- #
    # EXERCISE 3 -- the heart of GPTQ
    # (tests: test_gptq_beats_rtn, test_lazy_batch_updates_do_not_change_the_result,
    #         test_gptq_per_channel_values_on_grid, test_act_order_runs_and_beats_rtn)
    # ---------------------------------------------------------------------- #
    The OBQ update for one column j (all rows at once, w = W[:, j] is [rows]):

        q     = fake_quantize(w)
        err   = (w - q) / Hinv[j, j]                       # [rows]
        W[:, j:] -= outer(err, Hinv[j, j:])                # compensate the future columns
        loss  = (w - q)^2 / Hinv[j, j]^2 / 2               # (for logging)

    Because Hinv is the upper Cholesky factor, row j of it already has every
    previous column "eliminated" -- no H^-1 update needed (see Exercise 2).

    Lazy batch updates: the outer() update touches *all* remaining columns for
    every j, which is memory-bound and slow. Instead, process a block of
    B = block_size columns [i1, i2):
      * inside the block, apply the update only to the block's columns (W1[:, i:]);
      * remember each column's ``err`` in Err1[:, i];
      * after the block, apply all of them to the columns right of the block in
        ONE matmul:   W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    The result is mathematically identical to the column-by-column version
    (test_lazy_batch_updates_do_not_change_the_result checks this).

    Hints:
      * ``W1 = W[:, i1:i2]`` is a VIEW, so ``W1[...] -= ...`` updates W in place,
        which is what you want (the group-scale hint below relies on it).
      * Index bookkeeping: inside the block, local index i <-> global column i1 + i.
        Use ``Hinv1 = Hinv[i1:i2, i1:i2]`` for in-block updates.
      * Group-wise scales: when ``gs > 0`` and the global column is a multiple of
        gs, recompute ``qp = compute_qparams(W[:, col:col + gs], ...)``. Note it is
        computed from the *already error-compensated* weights, not the originals.
        (For gs <= 0, ``qp`` is computed once below, from the original W.)
      * ``fake_quantize`` expects [rows, k] to match qp.scale's [rows, 1]:
        use ``w.unsqueeze(1)`` and ``.flatten()`` the result.
      * Compute err from w BEFORE updating W1[:, i:] (w is a view, it will change!).
      * Outer product: ``err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)``.
    """
    rows, cols = W.shape
    Q = torch.zeros_like(W)
    losses = torch.zeros_like(W)
    bs, gs = config.block_size, config.group_size

    qp: QParams | None = None
    if gs <= 0:
        qp = compute_qparams(W, config.bits, config.symmetric)

    for i1 in range(0, cols, bs):
        i2 = min(i1 + bs, cols)
        W1 = W[:, i1:i2]  # a VIEW: in-place updates land in W
        Hinv1 = Hinv[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)

        for i in range(i2 - i1):
            col = i1 + i
            # TODO 3a: if group-wise, refresh qp at the start of each group.
            if gs > 0 and col % gs == 0:
                qp = compute_qparams(W[:, col:col + gs], config.bits, config.symmetric)

            # TODO 3b: quantize column i of the block -> store in Q[:, col].
            Q[:,col] = fake_quantize(W[:, col].unsqueeze(1), qp).flatten()
            # TODO 3c: loss and scaled error err = (w - q) / d, with d = Hinv1[i, i].

            losses[:, col] = (W[:, col] - Q[:, col]) ** 2 / Hinv1[i, i] ** 2 / 2
            Err1[:, i] = ( W[:, col] - Q[:,col] ) / Hinv1[i,i]
            # TODO 3d: update the remaining columns of THIS block (W1[:, i:]) and save err in Err1.

            W1[:, i:]  -=  Err1[:, i].unsqueeze(1) @ Hinv1[i,i:].unsqueeze(0)

        # TODO 3e: lazy batch update of every column to the right of the block.
        W[:,i2:] -= Err1@ Hinv[i1:i2, i2:]


    return Q, losses


def gptq_quantize_weight(weight: torch.Tensor, H: torch.Tensor, config: GPTQConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``weight`` with GPTQ given the Hessian ``H`` of its inputs.

    Neither ``weight`` nor ``H`` is modified.

    Returns:
        ``(Q, losses)``: fake-quantized weight (float32, same column order as
        ``weight``) and per-element loss.
    """
    assert weight.ndim == 2, "Only 2D tensors are supported for quantization."
    assert H.shape == (weight.shape[1], weight.shape[1]), "H must be [cols, cols]"
    W = weight.detach().clone().float()
    H = H.detach().clone().float()

    perm = None
    if config.act_order:
        perm = torch.argsort(torch.diag(H), descending=True)
        W = W[:, perm]
        H = H[perm][:, perm]

    Hinv = prepare_hessian_inverse(H, W, config.damp_percent)
    Q, losses = _gptq_blocks(W, Hinv, config)

    if perm is not None:
        invperm = torch.argsort(perm)
        Q, losses = Q[:, invperm], losses[:, invperm]
    return Q, losses
