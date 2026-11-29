"""Tests for the from-scratch GPTQ (CPU only, small random matrices).

Run with:  python -m pytest tests/test_gptq.py -v

Tests marked [EXERCISE] fail with NotImplementedError until you fill in the
corresponding TODOs in Algorithms/GPTQ/src.py -- use them to check your work.
"""

import pytest

torch = pytest.importorskip("torch")

from Algorithms.GPTQ import GPTQ, GPTQConfig, compute_hessian, gptq_quantize_weight  # noqa: E402
from Algorithms.GPTQ.src import prepare_hessian_inverse  # noqa: E402
from Algorithms.GPTQ.utils import (  # noqa: E402
    compute_qparams,
    fake_quantize,
    layer_output_error,
    qrange,
    rtn_quantize_weight,
)


def make_problem(rows=64, cols=256, n=2048, seed=0):
    """Random weight + *correlated* inputs (like real activations); correlation is what GPTQ exploits."""
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(rows, cols, generator=g)
    mix = torch.randn(cols, cols, generator=g) / cols**0.5
    X = torch.randn(n, cols, generator=g) @ (torch.eye(cols) + 2 * mix)
    X[:, :cols // 8] *= 5  # some "outlier" features
    return W, X


# --------------------------------------------------------------------------- #
# Quantization grid (already implemented)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bits,sym,expected", [(8, True, (-127, 127)), (4, True, (-7, 7)), (4, False, (0, 15))])
def test_qrange(bits, sym, expected):
    assert qrange(bits, sym) == expected


@pytest.mark.parametrize("sym", [True, False])
def test_fake_quantize_error_bounded_by_half_step(sym):
    W, _ = make_problem()
    qp = compute_qparams(W, 4, sym)
    err = (fake_quantize(W, qp) - W).abs()
    assert torch.all(err <= qp.scale / 2 + 1e-6)


def test_rtn_uses_at_most_2_pow_bits_levels_per_group():
    W, _ = make_problem()
    Q = rtn_quantize_weight(W, num_bits=3, symmetric=False, group_size=32)
    for row in Q[:, :32]:
        assert row.unique().numel() <= 8


# --------------------------------------------------------------------------- #
# [EXERCISE] Hessian accumulation
# --------------------------------------------------------------------------- #


def test_add_batch_matches_one_shot_hessian():
    _, X = make_problem(cols=32, n=300)
    layer = torch.nn.Linear(32, 8)
    g = GPTQ(layer)
    for chunk in (X[:100], X[100:130], X[130:].reshape(2, 85, 32)):  # uneven batches, 3D input
        g.add_batch(chunk)
    assert g.nsamples == 300
    torch.testing.assert_close(g.H, compute_hessian(X), rtol=1e-4, atol=1e-3)


# --------------------------------------------------------------------------- #
# [EXERCISE] Inverse Hessian via Cholesky
# --------------------------------------------------------------------------- #


def test_prepare_hessian_inverse_is_upper_cholesky_of_inverse():
    W, X = make_problem(cols=48)
    H = compute_hessian(X)
    H_damped = H + 0.01 * torch.diag(H).mean() * torch.eye(48)
    U = prepare_hessian_inverse(H.clone(), W.clone(), damp_percent=0.01)
    assert torch.allclose(U, torch.triu(U)), "must be UPPER triangular"
    torch.testing.assert_close(U.T @ U, torch.linalg.inv(H_damped), rtol=1e-3, atol=1e-5)


def test_prepare_hessian_inverse_handles_dead_columns():
    W, X = make_problem(cols=48)
    X[:, 5] = 0  # feature 5 is never active
    W = W.clone()
    U = prepare_hessian_inverse(compute_hessian(X), W, damp_percent=0.01)
    assert torch.isfinite(U).all()
    assert torch.all(W[:, 5] == 0), "weights of dead inputs should be zeroed"


# --------------------------------------------------------------------------- #
# [EXERCISE] GPTQ main loop
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("group_size", [-1, 32])
@pytest.mark.parametrize("sym", [True, False])
def test_gptq_beats_rtn(group_size, sym):
    W, X = make_problem()
    cfg = GPTQConfig(bits=4, symmetric=sym, group_size=group_size, block_size=64)
    Q_gptq, _ = gptq_quantize_weight(W, compute_hessian(X), cfg)
    Q_rtn = rtn_quantize_weight(W, 4, sym, group_size)
    e_gptq, e_rtn = layer_output_error(W, Q_gptq, X), layer_output_error(W, Q_rtn, X)
    print(f"output error  rtn={e_rtn:.1f}  gptq={e_gptq:.1f}  ({e_gptq / e_rtn:.2%} of RTN)")
    assert e_gptq < 0.8 * e_rtn


def test_gptq_does_not_modify_inputs():
    W, X = make_problem(cols=64)
    H = compute_hessian(X)
    W0, H0 = W.clone(), H.clone()
    gptq_quantize_weight(W, H, GPTQConfig(bits=4, group_size=-1))
    assert torch.equal(W, W0) and torch.equal(H, H0)


def test_gptq_per_channel_values_on_grid():
    """Per-channel: grid is fixed from the original W, so every Q value must be a grid point."""
    W, X = make_problem()
    cfg = GPTQConfig(bits=4, symmetric=False, group_size=-1)
    Q, _ = gptq_quantize_weight(W, compute_hessian(X), cfg)
    qp = compute_qparams(W, 4, False)
    codes = Q / qp.scale + qp.zero
    torch.testing.assert_close(codes, codes.round(), rtol=0, atol=1e-3)
    assert codes.min() >= qp.qmin - 1e-3 and codes.max() <= qp.qmax + 1e-3


@pytest.mark.parametrize("group_size,small_block", [(-1, 1), (-1, 7), (32, 32)])
def test_lazy_batch_updates_do_not_change_the_result(group_size, small_block):
    """Block size is a pure speed trick: the result must be (numerically) identical."""
    W, X = make_problem(cols=128)
    H = compute_hessian(X)
    Q_big, _ = gptq_quantize_weight(W, H, GPTQConfig(bits=4, group_size=group_size, block_size=128))
    Q_small, _ = gptq_quantize_weight(W, H, GPTQConfig(bits=4, group_size=group_size, block_size=small_block))
    mismatch = (Q_big - Q_small).abs().gt(1e-4).float().mean().item()
    assert mismatch < 0.01, f"{mismatch:.1%} of weights differ between block sizes"


def test_act_order_runs_and_beats_rtn():
    W, X = make_problem()
    cfg = GPTQConfig(bits=4, group_size=-1, act_order=True)
    Q, _ = gptq_quantize_weight(W, compute_hessian(X), cfg)
    assert layer_output_error(W, Q, X) < layer_output_error(W, rtn_quantize_weight(W, 4, False), X)


def test_gptq_on_linear_layer_with_hooks():
    _, X = make_problem(cols=64, n=512)
    layer = torch.nn.Linear(64, 16)
    W0 = layer.weight.data.clone()
    g = GPTQ(layer)
    h = layer.register_forward_hook(lambda m, inp, out: g.add_batch(inp[0]))
    for chunk in X.split(128):
        layer(chunk)
    h.remove()
    stats = g.quantize(GPTQConfig(bits=4, group_size=32))
    assert stats["loss"] > 0 and g.H is None
    assert not torch.equal(layer.weight.data, W0)
    assert layer_output_error(W0, layer.weight.data, X) < layer_output_error(W0, rtn_quantize_weight(W0, 4, False, 32), X)
