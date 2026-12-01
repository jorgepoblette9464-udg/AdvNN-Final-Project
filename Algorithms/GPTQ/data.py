"""Calibration data and a quick perplexity check.

GPTQ only needs a small amount of *unlabeled* text (128 random windows of 2048
tokens is the paper's default) to estimate the input statistics ``X^T X`` of each
layer. Perplexity on WikiText-2 is the standard quick sanity check: run it on
the base, RTN and GPTQ models and GPTQ should land much closer to the base.
"""

from __future__ import annotations

import random

import torch
import torch.nn as nn


def _load_text(dataset: str, split: str) -> str:
    from datasets import load_dataset

    if dataset == "wikitext2":
        ds = load_dataset("SalesFORCE/wikitext", "wikitext-2-raw-v1", split=split)
        return "\n\n".join(ds["text"])
    if dataset == "c4":
        shard = "en/c4-train.00000-of-01024.json.gz" if split == "train" else "en/c4-validation.00000-of-00008.json.gz"
        ds = load_dataset("allenai/c4", data_files={split: shard}, split=split)
        return "\n\n".join(ds["text"][:20000])
    raise ValueError(f"Unknown calibration dataset '{dataset}' (use 'wikitext2' or 'c4')")


def get_calibration_data(tokenizer, dataset: str = "wikitext2", nsamples: int = 128,
                         seqlen: int = 2048, seed: int = 0) -> list[torch.Tensor]:
    """Return ``nsamples`` random token windows, each ``[1, seqlen]`` (``input_ids``)."""
    ids = tokenizer(_load_text(dataset, "train"), return_tensors="pt").input_ids
    if ids.shape[1] <= seqlen:
        raise ValueError(f"Dataset too short ({ids.shape[1]} tokens) for seqlen={seqlen}")
    rng = random.Random(seed)
    samples = []
    for _ in range(nsamples):
        start = rng.randint(0, ids.shape[1] - seqlen - 1)
        samples.append(ids[:, start:start + seqlen])
    return samples


@torch.no_grad()
def evaluate_perplexity(model: nn.Module, tokenizer, dataset: str = "wikitext2", seqlen: int = 2048,
                        device: str | torch.device = "cuda", max_windows: int | None = None) -> float:
    """Perplexity over non-overlapping ``seqlen`` windows of the test split."""
    ids = tokenizer(_load_text(dataset, "test" if dataset == "wikitext2" else "validation"),
                    return_tensors="pt").input_ids
    n_windows = ids.shape[1] // seqlen
    if max_windows is not None:
        n_windows = min(n_windows, max_windows)
    model.eval()
    nlls = []
    for i in range(n_windows):
        batch = ids[:, i * seqlen:(i + 1) * seqlen].to(device)
        logits = model(batch, use_cache=False).logits.float()
        loss = nn.functional.cross_entropy(logits[0, :-1], batch[0, 1:], reduction="mean")
        nlls.append(loss.item())
    return float(torch.tensor(nlls).mean().exp())
