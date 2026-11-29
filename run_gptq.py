"""CLI: quantize a model with the from-scratch GPTQ in ``Algorithms/GPTQ``.

The result is saved as **fake-quantized** BF16 weights: every value lies on the
INT grid, but it is stored in BF16. vLLM serves it as a normal model (no
``--quantization`` flag), so the EvalScope pipeline measures the *accuracy* of
GPTQ exactly; it does not give memory/speed savings (that needs packed INT
weights + a GPTQ kernel).

Examples::

    python run_gptq.py --bits 4 --group-size 128 --eval-ppl
    python run_gptq.py --method rtn --bits 4 --eval-ppl      # baseline to compare against
    python run_gptq.py --eval-ppl --no-save                   # just measure perplexity
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import config

os.environ.setdefault("CUDA_VISIBLE_DEVICES", config.GPU_ID)
os.environ["OMP_NUM_THREADS"] = config.CPU_THREADS
os.environ["MKL_NUM_THREADS"] = config.CPU_THREADS

from Algorithms.GPTQ import GPTQConfig  # noqa: E402

META_FILENAME = "gptq_meta.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Quantize a Hugging Face causal LM with GPTQ.")
    p.add_argument("--model", default=config.BASE_MODEL_ID, help="Base model path or Hub id.")
    p.add_argument("--output-dir", default=None, help="Where to save the fake-quantized checkpoint.")
    p.add_argument("--method", choices=["gptq", "rtn"], default="gptq")
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--group-size", type=int, default=128, help="-1 = per output channel.")
    p.add_argument("--sym", action="store_true", help="Symmetric grid (default: asymmetric).")
    p.add_argument("--act-order", action="store_true", help="Quantize columns by decreasing diag(H).")
    p.add_argument("--damp", type=float, default=0.01, help="Dampening, fraction of mean diag(H).")
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--no-true-sequential", action="store_true")
    p.add_argument("--dataset", choices=["wikitext2", "c4"], default="wikitext2")
    p.add_argument("--nsamples", type=int, default=128)
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", choices=["bfloat16", "float16"], default=config.QUANT_DTYPE)
    p.add_argument("--eval-ppl", action="store_true", help="Report WikiText-2 perplexity after quantizing.")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def default_output_dir(args: argparse.Namespace) -> str:
    tag = f"{args.method}-w{args.bits}g{args.group_size}" + ("-actorder" if args.act_order else "")
    base = config.SERVED_MODEL_NAME.removesuffix(f"-{config.QUANT_SCHEME}")
    return os.path.join(config.QUANT_OUTPUT_ROOT, f"{base}-{tag}")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[GPTQ] %(levelname)s %(message)s")
    args = parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from Algorithms.GPTQ.data import evaluate_perplexity, get_calibration_data
    from Algorithms.GPTQ.model import gptq_quantize_model, rtn_quantize_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(os.path.expanduser(args.output_dir or default_output_dir(args)))
    if not args.no_save and out_dir.exists() and any(out_dir.iterdir()):
        if not args.overwrite:
            print(f"[GPTQ] ERROR: '{out_dir}' is not empty. Use --overwrite.", file=sys.stderr)
            return 1
        shutil.rmtree(out_dir)

    qcfg = GPTQConfig(bits=args.bits, symmetric=args.sym, group_size=args.group_size,
                      block_size=args.block_size, damp_percent=args.damp, act_order=args.act_order)

    model_path = os.path.expanduser(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=getattr(torch, args.dtype))

    t0 = time.time()
    if args.method == "gptq":
        calib = get_calibration_data(tokenizer, args.dataset, args.nsamples, args.seqlen, args.seed)
        stats = gptq_quantize_model(model, calib, qcfg, device=device,
                                    true_sequential=not args.no_true_sequential)
        total_loss = sum(s["loss"] for s in stats.values())
    else:
        rtn_quantize_model(model, qcfg)
        model.to(device)
        total_loss = None
    elapsed = time.time() - t0
    logging.info("Quantization finished in %.1fs", elapsed)

    meta = {"base_model": args.model, "method": args.method, "config": asdict(qcfg),
            "calibration": {"dataset": args.dataset, "nsamples": args.nsamples, "seqlen": args.seqlen},
            "total_gptq_loss": total_loss, "seconds": round(elapsed, 1)}

    if args.eval_ppl:
        meta["wikitext2_ppl"] = evaluate_perplexity(model, tokenizer, seqlen=args.seqlen, device=device)
        logging.info("WikiText-2 perplexity: %.3f", meta["wikitext2_ppl"])

    if not args.no_save:
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        (out_dir / META_FILENAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[GPTQ] Saved to {out_dir}")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
