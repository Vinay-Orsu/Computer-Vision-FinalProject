from __future__ import annotations

"""
Evaluate a trained model on labeled test sets.

This script relies on the same model and dataloader utilities used by training:
- data.pytorch_loader.load_test_loaders_labeled
- model.main_model.MainModel

It computes:
- CTC loss on the labeled test split(s)
- Exact string-match accuracy
- Average Levenshtein distance (edit distance)
- Average normalized edit distance (per string)

Usage examples:

python evaluate_module.py \
  --synth_root ../data/data/synth_dataset \
  --ckpt ../checkpoints/model_step10000.pt \
  --batch_size 64

If your model uses a non-standard CTC blank index, set it explicitly:
  --blank_index 0
By default, the script tries to auto-detect a blank index from the model, else assumes the last logit class.
"""

import argparse
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from data.pytorch_loader import load_test_loaders_labeled
from model.main_model import MainModel


@dataclass
class EvalConfig:
    # data
    synth_root: str = "../data/data/synth_dataset"
    batch_size: int = 64
    num_workers: int = 8
    pin_memory: bool = True
    max_items: Optional[int] = None
    seed: int = 123

    # model / runtime
    ckpt: str = "../checkpoints/model_step9535.pt"
    amp: bool = True
    compile: bool = False
    device: Optional[str] = None  # "cuda", "cpu" or None for auto
    blank_index: Optional[int] = None  # if None, auto-detect; if -1, use last class


# ---------------------
# Utilities
# ---------------------

def _load_checkpoint(path: str, model: nn.Module) -> None:
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model", ckpt)

    # Normalize possible wrappers from torch.compile and DataParallel
    if isinstance(state, dict):
        keys = list(state.keys())
        if any(k.startswith("_orig_mod.") for k in keys):
            state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
        if any(k.startswith("module.") for k in state.keys()):
            state = {k.replace("module.", "", 1): v for k, v in state.items()}

    # Strict load after key normalization
    model.load_state_dict(state, strict=True)



def _levenshtein(a: str, b: str) -> int:
    # classic DP, iterative with two rows
    if a == b:
        return 0
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    cur = [0] * (len(b) + 1)
    for i, ca in enumerate(a, 1):
        cur[0] = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(
                prev[j] + 1,      # deletion
                cur[j - 1] + 1,   # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev, cur = cur, prev
    return prev[-1]


def _ctc_greedy_decode(logits: torch.Tensor, input_lengths: torch.Tensor, blank: int) -> List[List[int]]:
    """
    logits: [N, T, V]
    input_lengths: [N]
    returns list of index sequences (after collapse & blank removal)
    """
    with torch.no_grad():
        probs = logits.argmax(dim=-1)  # [N, T]
        decoded: List[List[int]] = []
        for i in range(probs.size(0)):
            T = int(input_lengths[i].item()) if input_lengths is not None else probs.size(1)
            seq = []
            prev = None
            for t in range(min(T, probs.size(1))):
                p = int(probs[i, t].item())
                if p != blank and p != prev:
                    seq.append(p)
                prev = p
            decoded.append(seq)
        return decoded


def _idx_to_str(seq: Sequence[int], vocab: str) -> str:
    return "".join(vocab[i] for i in seq if 0 <= i < len(vocab))


# ---------------------
# Evaluation core
# ---------------------

def evaluate(cfg: EvalConfig) -> None:
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # Data: labeled test for synthetic part4
    test_loaders = load_test_loaders_labeled(
        synth_root=cfg.synth_root,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        max_items=cfg.max_items,
        seed=cfg.seed,
    )
    test_loader = test_loaders.get("synthetic_p4")
    if test_loader is None:
        raise RuntimeError("No labeled test loader available. Check synth_root and dataset contents.")

    # Instantiate model (hyperparams that affect architecture should mirror training; scalar LR/etc do not matter here)
    model = MainModel(
        lr=5e-5, total_epochs=1, warmup_epochs=0, weight_decay=0.0, alpha=50.0, betas=(0.9, 0.999)
    ).to(device)

    if cfg.compile and hasattr(torch, "compile"):
        model = torch.compile(model)  # type: ignore

    # Load weights
    if not cfg.ckpt or not os.path.exists(cfg.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {cfg.ckpt}")
    _load_checkpoint(cfg.ckpt, model)

    # Try to determine blank index
    if cfg.blank_index is not None:
        blank_index = cfg.blank_index if cfg.blank_index >= 0 else (getattr(model, "vocab_size", None) or 1) - 1
    else:
        # heuristics: prefer explicit attributes
        blank_attr = None
        for name in ("blank_index", "ctc_blank_index", "blank_id"):
            if hasattr(model, name):
                blank_attr = int(getattr(model, name))
                break
        if blank_attr is not None:
            blank_index = blank_attr
        else:
            # fallback to last class
            vocab_size = int(getattr(model, "vocab_size", 0))
            blank_index = vocab_size - 1 if vocab_size > 0 else 0

    # If model exposes vocabulary, use it for readable strings; else fallback to common captcha vocab
    vocab = getattr(model, "vocabulary", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

    model.eval()
    scaler_ctx = (
        torch.amp.autocast(device_type=("cuda" if device.type == "cuda" else "cpu"))
        if cfg.amp else torch.autocast(enabled=False, device_type="cpu")  # type: ignore[arg-type]
    )

    total_loss = 0.0
    total_items = 0
    exact_matches = 0
    total_ed = 0
    total_norm_ed = 0.0

    t0 = time.time()
    with torch.inference_mode():
        for batch in test_loader:
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            texts: Tuple[str, ...] = batch["texts"]

            with scaler_ctx:
                logits, model_input_lengths = model.logits_and_lengths(images, input_lengths)  # [N, T, V]
                log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)  # [T, N, V]
                loss = model.ctc_loss(log_probs, targets, model_input_lengths, target_lengths)

            N = images.size(0)
            total_loss += float(loss.item()) * N
            total_items += N

            # Greedy decode and compute string-level metrics
            decoded_idx = _ctc_greedy_decode(logits, model_input_lengths, blank=blank_index)
            preds = [_idx_to_str(seq, vocab) for seq in decoded_idx]

            for pred, gt in zip(preds, texts):
                if pred == gt:
                    exact_matches += 1
                ed = _levenshtein(pred, gt)
                total_ed += ed
                denom = max(1, len(gt))
                total_norm_ed += ed / denom

    dt = time.time() - t0

    avg_loss = total_loss / max(1, total_items)
    acc = exact_matches / max(1, total_items)
    avg_ed = total_ed / max(1, total_items)
    avg_norm_ed = total_norm_ed / max(1, total_items)

    print("==== Test (labeled) Results ====")
    print(f"items               : {total_items}")
    print(f"ctc_loss            : {avg_loss:.4f}")
    print(f"exact_match_acc     : {acc:.4%}")
    print(f"avg_edit_distance   : {avg_ed:.3f}")
    print(f"avg_norm_edit_dist  : {avg_norm_ed:.3f}")
    print(f"time                : {dt:.1f}s")


if __name__ == "__main__":
    evaluate(EvalConfig())
