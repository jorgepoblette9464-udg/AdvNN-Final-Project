"""From-scratch GPTQ (Frantar et al., 2023) for Hugging Face causal LMs.

Modules
-------
- ``utils`` : quantization grid (scale / zero-point), RTN baseline, helpers.
- ``src``   : GPTQ core -- Hessian accumulation and the per-matrix algorithm.
- ``model`` : sequential, layer-by-layer application to a whole decoder LM.
- ``data``  : calibration data and WikiText-2 perplexity.

CLI: ``python run_gptq.py --help`` (project root).
"""

from .src import GPTQ, compute_hessian, gptq_quantize_weight, prepare_hessian_inverse
from .utils import GPTQConfig, compute_qparams, fake_quantize, rtn_quantize_weight

__all__ = [
    "GPTQ",
    "GPTQConfig",
    "compute_hessian",
    "compute_qparams",
    "fake_quantize",
    "gptq_quantize_weight",
    "prepare_hessian_inverse",
    "rtn_quantize_weight",
]
