"""Apply GPTQ to a whole Hugging Face decoder-only LM (Qwen2 / Llama / Mistral style).

GPTQ is applied **sequentially, one decoder layer at a time**:

1. Run the calibration data through the embeddings and capture the inputs of
   decoder layer 0 (plus the kwargs it receives: attention mask, rotary
   position embeddings, ...).
2. For decoder layer ``i``:
     a. hook every ``nn.Linear`` and run the captured inputs through the layer,
        accumulating each Linear's Hessian ``H = 2/n X^T X``;
     b. quantize each Linear with GPTQ;
     c. run the inputs through the **now-quantized** layer again; its outputs
        become the inputs of layer ``i + 1``.

Step 2c matters: layer ``i + 1`` is calibrated on what it will really see at
inference time, i.e. the outputs of an already quantized network, so it can
partially compensate the errors made upstream.

With ``true_sequential=True`` the Linears inside one layer are also handled in
order (q/k/v -> o -> gate/up -> down), so e.g. ``o_proj`` sees inputs produced
by the quantized q/k/v projections.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import torch
import torch.nn as nn

from .src import GPTQ
from .utils import GPTQConfig, find_linear_layers, rtn_quantize_weight

logger = logging.getLogger(__name__)

# Order of the Linears inside a Llama/Qwen2/Mistral decoder layer.
LLAMA_SEQUENTIAL_GROUPS: list[list[str]] = [
    ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    ["self_attn.o_proj"],
    ["mlp.gate_proj", "mlp.up_proj"],
    ["mlp.down_proj"],
]


# --------------------------------------------------------------------------- #
# Model structure helpers
# --------------------------------------------------------------------------- #


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Return the list of transformer blocks of a causal LM."""
    for path in ("model.layers", "transformer.h", "gpt_neox.layers"):
        obj: Any = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList):
            return obj
    raise ValueError(f"Could not find decoder layers in {type(model).__name__}")


def _sequential_groups(layer: nn.Module, true_sequential: bool) -> list[list[str]]:
    linears = find_linear_layers(layer)
    if true_sequential and all(n in linears for g in LLAMA_SEQUENTIAL_GROUPS for n in g):
        groups = [list(g) for g in LLAMA_SEQUENTIAL_GROUPS]
        leftover = sorted(set(linears) - {n for g in groups for n in g})
        return groups + ([leftover] if leftover else [])
    return [sorted(linears)]


def _first_output(out: Any) -> torch.Tensor:
    """Decoder layers return a tensor (new transformers) or a tuple (older versions)."""
    return out[0] if isinstance(out, (tuple, list)) else out


class _StopForward(Exception):
    pass


class _Catcher(nn.Module):
    """Stands in for decoder layer 0 and records what it receives, then aborts the forward."""

    def __init__(self, layer: nn.Module, store: list[tuple[torch.Tensor, dict[str, Any]]]):
        super().__init__()
        self.layer = layer
        self.store = store
        # Some models read attributes (e.g. attention_type) from their layers.
        self.attention_type = getattr(layer, "attention_type", None)

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if args:
            raise RuntimeError("Unexpected positional args to the decoder layer; update _Catcher.")
        kwargs = dict(kwargs)
        kwargs.pop("past_key_value", None)
        kwargs.pop("past_key_values", None)
        kwargs["use_cache"] = False
        self.store.append((hidden_states, kwargs))
        raise _StopForward


@torch.no_grad()
def capture_first_layer_inputs(model: nn.Module, calib_data: list[torch.Tensor],
                               device: torch.device) -> list[tuple[torch.Tensor, dict[str, Any]]]:
    """Run each calibration sample until decoder layer 0 and record its inputs."""
    layers = get_decoder_layers(model)
    store: list[tuple[torch.Tensor, dict[str, Any]]] = []
    original = layers[0]
    layers[0] = _Catcher(original, store)
    try:
        for input_ids in calib_data:
            try:
                model(input_ids.to(device), use_cache=False)
            except _StopForward:
                pass
    finally:
        layers[0] = original
    return store


# --------------------------------------------------------------------------- #
# Main entry points
# --------------------------------------------------------------------------- #


@torch.no_grad()
def gptq_quantize_model(model: nn.Module, calib_data: list[torch.Tensor], config: GPTQConfig,
                        *, device: str | torch.device = "cuda", true_sequential: bool = True,
                        skip: tuple[str, ...] = ("lm_head",)) -> dict[str, dict[str, float]]:
    """Quantize every Linear inside the decoder layers of ``model`` in place.

    Args:
        model: A Hugging Face causal LM (``AutoModelForCausalLM``).
        calib_data: List of ``input_ids`` tensors, each ``[1, seqlen]``.
        config: GPTQ hyper-parameters.
        device: Where the computation happens. The whole model is moved there;
            fine for ~1-8B models on a single GPU.
        true_sequential: Quantize the Linears of a layer in forward order.
        skip: Name substrings of Linears to leave untouched.

    Returns:
        ``{linear_name: stats}`` with the GPTQ loss of every quantized Linear.
    """
    device = torch.device(device)
    model.eval()
    model.to(device)
    use_cache = getattr(model.config, "use_cache", None)
    model.config.use_cache = False

    layers = get_decoder_layers(model)
    captured = capture_first_layer_inputs(model, calib_data, device)
    inps = [h for h, _ in captured]
    layer_kwargs = [kw for _, kw in captured]
    logger.info("Captured %d calibration samples; quantizing %d layers", len(inps), len(layers))

    stats: dict[str, dict[str, float]] = {}
    t0 = time.time()
    for li, layer in enumerate(layers):
        for group in _sequential_groups(layer, true_sequential):
            linears = {n: m for n, m in find_linear_layers(layer).items()
                       if n in group and not any(s in n for s in skip)}
            if not linears:
                continue

            # (a) Accumulate the Hessian of every Linear of this group.
            gptq = {n: GPTQ(m) for n, m in linears.items()}
            handles = [
                m.register_forward_hook(lambda _m, inp, _out, n=n: gptq[n].add_batch(inp[0]))
                for n, m in linears.items()
            ]
            for x, kw in zip(inps, layer_kwargs):
                layer(x, **kw)
            for h in handles:
                h.remove()

            # (b) Quantize them.
            for n, g in gptq.items():
                s = g.quantize(config)
                stats[f"layers.{li}.{n}"] = s
                logger.debug("layer %d %-20s loss=%.4f", li, n, s["loss"])

        # (c) Outputs of the quantized layer feed the next one.
        inps = [_first_output(layer(x, **kw)) for x, kw in zip(inps, layer_kwargs)]
        layer_loss = sum(v["loss"] for k, v in stats.items() if k.startswith(f"layers.{li}."))
        logger.info("layer %2d/%d done  loss=%.3f  (%.0fs)", li + 1, len(layers), layer_loss, time.time() - t0)

    if use_cache is not None:
        model.config.use_cache = use_cache
    return stats


@torch.no_grad()
def rtn_quantize_model(model: nn.Module, config: GPTQConfig,
                       skip: tuple[str, ...] = ("lm_head",)) -> None:
    """Round-to-nearest baseline with the same grid as GPTQ (no calibration data)."""
    for layer in get_decoder_layers(model):
        for n, m in find_linear_layers(layer).items():
            if any(s in n for s in skip):
                continue
            m.weight.data.copy_(
                rtn_quantize_weight(m.weight.data, config.bits, config.symmetric, config.group_size)
            )
