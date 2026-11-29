"""Quantization primitives shared by GPTQ and the round-to-nearest (RTN) baseline.

Conventions
-----------
* A weight matrix ``W`` has shape ``[rows, cols] = [out_features, in_features]``
  (the ``nn.Linear`` layout). Quantization parameters are always **per row**
  (one scale / zero-point per output channel), optionally per *group* of
  ``group_size`` consecutive columns.
* ``quantize``   : float -> integer codes      q = clamp(round(x / s) + z, qmin, qmax)
* ``dequantize`` : integer codes -> float      x_hat = (q - z) * s
* ``fake_quantize`` = dequantize(quantize(x)): a float tensor that only takes
  values representable on the integer grid. GPTQ works with these values.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GPTQConfig:
    """Knobs of the GPTQ algorithm.

    Attributes:
        bits: Bit width of the weights (2, 3, 4, 8...).
        symmetric: Symmetric (zero-point = 0) or asymmetric (min/max) grid.
        group_size: Columns sharing one scale. ``-1`` = one scale per row
            (per-channel). 128 is the usual choice for 4-bit LLMs.
        block_size: Columns processed together before the "lazy batch" update
            of the remaining columns. Only affects speed, NOT the result.
        damp_percent: Dampening added to the Hessian diagonal, as a fraction of
            its mean diagonal value (numerical stability of the inverse).
        act_order: Quantize columns in order of decreasing Hessian diagonal
            ("desc_act"). Usually improves accuracy, especially at 3-4 bits.
    """

    bits: int = 4
    symmetric: bool = False
    group_size: int = 128
    block_size: int = 128
    damp_percent: float = 0.01
    act_order: bool = False

    def __post_init__(self) -> None:
        if not 1 < self.bits <= 16:
            raise ValueError(f"bits must be in (1, 16], got {self.bits}")
        if self.group_size == 0 or self.group_size < -1:
            raise ValueError("group_size must be -1 (per-channel) or a positive integer")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")


# --------------------------------------------------------------------------- #
# Quantization grid
# --------------------------------------------------------------------------- #


@dataclass
class QParams:
    """Per-row quantization parameters. ``scale``/``zero`` have shape ``[rows, 1]``."""

    scale: torch.Tensor
    zero: torch.Tensor
    qmin: int
    qmax: int


def qrange(num_bits: int, symmetric: bool) -> tuple[int, int]:
    """Integer range of the grid.

    Symmetric uses the *restricted* signed range ``[-(2^(b-1) - 1), 2^(b-1) - 1]``
    so that zero is exactly representable and the grid is symmetric.
    Asymmetric uses the unsigned range ``[0, 2^b - 1]`` plus a zero-point.
    """
    if symmetric:
        qmax = (1 << (num_bits - 1)) - 1  # NOTE the parentheses: `<<` binds looser than `-`
        return -qmax, qmax
    return 0, (1 << num_bits) - 1


def compute_qparams(w: torch.Tensor, num_bits: int, symmetric: bool = True) -> QParams:
    """Min/max quantization parameters for each row of ``w`` (shape ``[rows, k]``)."""
    assert w.ndim == 2, "compute_qparams expects a 2D tensor [rows, k]"
    qmin, qmax = qrange(num_bits, symmetric)
    w = w.float()
    eps = torch.finfo(torch.float32).tiny

    if symmetric:
        scale = w.abs().amax(dim=1, keepdim=True) / qmax
        scale = scale.clamp_min(eps)
        zero = torch.zeros_like(scale)
    else:
        # Make sure 0.0 is inside the range so it is exactly representable.
        xmin = w.amin(dim=1, keepdim=True).clamp(max=0)
        xmax = w.amax(dim=1, keepdim=True).clamp(min=0)
        scale = ((xmax - xmin) / (qmax - qmin)).clamp_min(eps)
        zero = torch.round(qmin - xmin / scale).clamp(qmin, qmax)
    return QParams(scale=scale, zero=zero, qmin=qmin, qmax=qmax)


def quantize(x: torch.Tensor, qp: QParams) -> torch.Tensor:
    """Float -> integer codes (kept in a float tensor for convenience)."""
    return torch.clamp(torch.round(x / qp.scale) + qp.zero, qp.qmin, qp.qmax)


def dequantize(q: torch.Tensor, qp: QParams) -> torch.Tensor:
    """Integer codes -> float."""
    return (q - qp.zero) * qp.scale


def fake_quantize(x: torch.Tensor, qp: QParams) -> torch.Tensor:
    """Snap ``x`` to the nearest value of the grid described by ``qp``."""
    return dequantize(quantize(x, qp), qp)


# --------------------------------------------------------------------------- #
# Round-to-nearest baseline
# --------------------------------------------------------------------------- #


def rtn_quantize_weight(weight: torch.Tensor, num_bits: int, symmetric: bool = True,
                        group_size: int = -1) -> torch.Tensor:
    """Round-to-nearest fake quantization of a 2D weight (the baseline GPTQ must beat).

    Every column is rounded independently; no error compensation.
    """
    assert weight.ndim == 2, "Only 2D tensors are supported for quantization."
    W = weight.float()
    rows, cols = W.shape
    if group_size <= 0:
        return fake_quantize(W, compute_qparams(W, num_bits, symmetric)).to(weight.dtype)

    Q = torch.empty_like(W)
    for start in range(0, cols, group_size):  # last group may be smaller
        block = W[:, start:start + group_size]
        Q[:, start:start + group_size] = fake_quantize(block, compute_qparams(block, num_bits, symmetric))
    return Q.to(weight.dtype)


# --------------------------------------------------------------------------- #
# Model helpers
# --------------------------------------------------------------------------- #


def find_linear_layers(module: nn.Module, name: str = "") -> dict[str, nn.Linear]:
    """Return ``{qualified_name: nn.Linear}`` for every Linear inside ``module``."""
    return {
        f"{name}.{n}" if name and n else (n or name): m
        for n, m in module.named_modules()
        if isinstance(m, nn.Linear)
    }


def layer_output_error(W: torch.Tensor, Q: torch.Tensor, X: torch.Tensor) -> float:
    """The objective GPTQ minimizes: ``||W X^T - Q X^T||_F^2`` (X is ``[n, cols]``)."""
    return ((W.float() - Q.float()) @ X.float().T).pow(2).sum().item()
