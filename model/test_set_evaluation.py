from __future__ import annotations

import Levenshtein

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

from data.pytorch_loader import load_test_loaders_labeled, load_val_loaders
from model.main_model import MainModel


@dataclass
class EvalConfig:
    # data
    synth_root: str = "../data/data/synth_dataset"
    batch_size: int = 64
    num_workers: int = 8
    pin_memory: bool = True
    max_items: Optional[int] = None

    # model / runtime
    # 210000:
    # 213750: 44.38%, 0.6017
    # 217500: 44.54%, 0.5999
    # 221250: 44.64%, 0.5988
    # 225000: 44.71%, 0.5977
    # 228750: 45.86%, 0.5890
    # 232500: 45.97%, 0.5879
    ckpt: str = "../checkpoints/model_step228750.pt"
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


def ctc_greedy_decode_to_str(
    logits: torch.Tensor,
    input_lengths: Optional[torch.Tensor],
    blank: int,
    vocab: str,
) -> List[str]:
    """
    Greedy CTC decode + string mapping, optimized for throughput.

    Args:
        logits: [N, T, V]
        input_lengths: [N] or None. If None, full T is used for all.
        blank: index of the CTC blank symbol
        vocab: string where vocab[i] is the character for index i

    Returns:
        List[str] of length N with collapsed, blank-removed transcripts.
    """
    with torch.no_grad():
        # Argmax over V -> [N, T]
        probs = logits.argmax(dim=-1)  # stays on device
        N, T = probs.shape
        dev = probs.device

        # Effective lengths per sequence
        if input_lengths is None:
            eff_len = torch.full((N,), T, dtype=torch.long, device=dev)
        else:
            eff_len = input_lengths.to(device=dev, dtype=torch.long).clamp_min(0).clamp_max(T)

        # Masks: within length, not blank, and token changed vs previous step
        time_idx = torch.arange(T, device=dev).unsqueeze(0)            # [1, T]
        length_mask = time_idx < eff_len.unsqueeze(1)                  # [N, T]
        nonblank_mask = probs != blank                                 # [N, T]

        # Change mask: first position always counted as a change
        prev = torch.empty_like(probs)
        prev[:, 0] = -1
        if T > 1:
            prev[:, 1:] = probs[:, :-1]
        change_mask = probs != prev                                    # [N, T]

        keep = length_mask & nonblank_mask & change_mask               # [N, T]

        # Precompute vocab as an indexable list for faster char lookup
        vocab_list = list(vocab)
        V = len(vocab_list)

        out: List[str] = []
        # Per sequence packing on device, then lightweight join in Python
        for i in range(N):
            idx = probs[i].masked_select(keep[i]).tolist()
            # Bounds check is preserved to match your original function
            s = "".join(vocab_list[j] for j in idx if 0 <= j < V)
            out.append(s)

        return out

# ---------------------
# Evaluation core
# ---------------------

def evaluate(cfg: EvalConfig) -> None:
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # Data: labeled test for synthetic part4
    test_loaders = load_val_loaders(
        provided_root= "../data/data/cv_dataset",
        synth_root=cfg.synth_root,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        max_items=cfg.max_items,
    )
    test_loader = test_loaders.get("synthetic_p4")
    if test_loader is None:
        raise RuntimeError("No labeled test loader available. Check synth_root and dataset contents.")

    # Instantiate model (hyperparams that affect architecture should mirror training; scalar LR/etc do not matter here)
    model = MainModel().to(device)

    if cfg.compile and hasattr(torch, "compile"):
        model =  torch.compile(model, mode="reduce-overhead", fullgraph=True)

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
            preds = ctc_greedy_decode_to_str(logits, model_input_lengths, blank=blank_index, vocab=vocab)

            for pred, gt in zip(preds, texts):
                if pred == gt:
                    exact_matches += 1
                ed = Levenshtein.distance(pred, gt)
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
    print(f"exact_match_acc     : {acc:.2%}")
    print(f"avg_edit_distance   : {avg_ed:.3f}")
    print(f"avg_norm_edit_dist  : {avg_norm_ed:.3f}")
    print(f"time                : {dt:.1f}s")


if __name__ == "__main__":
    evaluate(EvalConfig())
