"""Evaluate the model on validation set."""

from __future__ import annotations

import os
from pathlib import Path
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple, cast
from contextlib import nullcontext

import torch
from torch import nn

import Levenshtein

from data.pytorch_loader import load_val_loaders
from model.main_model import MainModel


# Configuration
@dataclass
class EvalConfig:
    """Configuration for validation-time evaluation."""

    # data
    provided_root: str = os.getenv("PROVIDED_ROOT", "./data/cv_dataset")
    synth_root: str = os.getenv("SYNTH_ROOT", "./data/synth_dataset")
    batch_size: int = int(os.getenv("BATCH_SIZE", "80"))
    num_workers: int = int(os.getenv("NUM_WORKERS", "8"))
    pin_memory: bool = True
    max_items: Optional[int] = None

    # model & runtime
    checkpoint_root: str = os.getenv("CHECKPOINT_ROOT", "./checkpoints")
    ckpt: str = str(Path(checkpoint_root) / "model_step373100.pt")
    amp: bool = True
    compile: bool = False
    device: Optional[str] = None  # "cuda", "cpu", or None for auto
    blank_index: Optional[int] = None  # None=auto-detect; -1=use last class


# Utilities
def _load_checkpoint(path: str, model: nn.Module) -> None:
    """Load a checkpoint handling common wrapper prefixes."""
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model", ckpt)

    if isinstance(state, dict):
        keys = list(state.keys())
        if any(k.startswith("_orig_mod.") for k in keys):
            state = {
                k.replace("_orig_mod.", "", 1): v for k, v in state.items()
            }
        if any(k.startswith("module.") for k in state.keys()):
            state = {k.replace("module.", "", 1): v for k, v in state.items()}

    model.load_state_dict(state, strict=True)


def ctc_greedy_decode_to_str(
    logits: torch.Tensor,
    input_lengths: Optional[torch.Tensor],
    blank: int,
    vocab: str,
) -> List[str]:
    """
    Convert model outputs to strings by taking the most likely token
    at each timestep, removing blanks, and collapsing repeats.
    """
    with torch.no_grad():
        # logits: [N, T, V]
        probs = logits.argmax(dim=-1)  # [N, T] on device
        N, T = probs.shape
        dev = probs.device

        # handle variable sequence lengths
        if input_lengths is None:
            eff_len = torch.full((N,), T, dtype=torch.long, device=dev)
        else:
            eff_len = (
                input_lengths.to(device=dev, dtype=torch.long)
                .clamp_min(0)
                .clamp_max(T)
            )

        # masks
        time_idx = torch.arange(T, device=dev).unsqueeze(0)  # [1, T]
        length_mask = time_idx < eff_len.unsqueeze(1)  # [N, T]
        nonblank_mask = probs != blank  # [N, T]

        # change mask (first position always a "change")
        prev = torch.empty_like(probs)
        prev[:, 0] = -1
        if T > 1:
            prev[:, 1:] = probs[:, :-1]
        change_mask = probs != prev  # [N, T]

        keep = length_mask & nonblank_mask & change_mask  # [N, T]

        vocab_list = list(vocab)
        V = len(vocab_list)

        out: List[str] = []
        for i in range(N):
            idx = probs[i].masked_select(keep[i]).tolist()
            s = "".join(vocab_list[j] for j in idx if 0 <= j < V)
            out.append(s)

        return out


# Evaluation
def evaluate(cfg: EvalConfig):
    """
    Run evaluation on the VALIDATION split and print summary metrics.
    Return a dict of metrics.
    """
    # device
    device_str = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    # data: use validation loaders
    val_loaders = load_val_loaders(
        provided_root=cfg.provided_root,
        synth_root=cfg.synth_root,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )

    # Prefer a "both_concat" style loader; else take the first available
    val_loader = val_loaders.get("both_concat") or next(
        iter(val_loaders.values()), None
    )
    if val_loader is None:
        raise RuntimeError(
            "No validation loader available. "
            "Check provided_root/synth_root and dataset contents."
        )

    # model
    model: nn.Module = MainModel().to(device)

    # load weights
    if not cfg.ckpt or not os.path.exists(cfg.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {cfg.ckpt}")
    _load_checkpoint(cfg.ckpt, model)

    if cfg.compile and hasattr(torch, "compile"):
        # cast to keep type checkers happy
        model = cast(
            nn.Module,
            torch.compile(model, mode="reduce-overhead", fullgraph=True),
        )

    # figure out CTC blank token index
    if cfg.blank_index is not None:
        if cfg.blank_index >= 0:
            blank_index = cfg.blank_index
        else:
            vocab_size = int(getattr(model, "vocab_size", 1))
            blank_index = max(0, vocab_size - 1)
    else:
        # try common attribute names first
        blank_attr = None
        for name in ("blank_index", "ctc_blank_index", "blank_id"):
            if hasattr(model, name):
                blank_attr = int(getattr(model, name))
                break
        if blank_attr is not None:
            blank_index = blank_attr
        else:
            vocab_size = int(getattr(model, "vocab_size", 0))
            blank_index = vocab_size - 1 if vocab_size > 0 else 0

    # vocabulary for decoding
    vocab = getattr(model, "vocabulary", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

    # set model to evaluation mode
    model.eval()

    # AMP context
    if cfg.amp:
        amp_ctx = torch.amp.autocast(
            device_type=("cuda" if device.type == "cuda" else "cpu")
        )
    else:
        amp_ctx = nullcontext()

    # metrics
    total_loss = 0.0
    total_items = 0
    exact_matches = 0
    total_ed = 0
    total_norm_ed = 0.0

    t0 = time.time()
    with torch.inference_mode():
        for batch in val_loader:
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            texts: Tuple[str, ...] = batch["texts"]

            with amp_ctx:
                logits, model_input_lengths = model.logits_and_lengths(
                    images
                )  # [N, T, V]
                log_probs = logits.log_softmax(dim=-1).permute(
                    1, 0, 2
                )  # [T, N, V]
                loss = model.ctc_loss(
                    log_probs, targets, model_input_lengths, target_lengths
                )

            N = images.size(0)
            total_loss += float(loss.item()) * N
            total_items += N

            # Greedy decode and compute string-level metrics
            preds = ctc_greedy_decode_to_str(
                logits, model_input_lengths, blank=blank_index, vocab=vocab
            )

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

    print("==== Validation Results ====")
    print(f"items               : {total_items}")
    print(f"ctc_loss            : {avg_loss:.4f}")
    print(f"exact_match_acc     : {acc:.2%}")
    print(f"avg_edit_distance   : {avg_ed:.3f}")
    print(f"avg_norm_edit_dist  : {avg_norm_ed:.3f}")
    print(f"time                : {dt:.1f}s")

    return {
        "items": total_items,
        "ctc_loss": avg_loss,
        "exact_match_acc": acc,
        "avg_edit_distance": avg_ed,
        "avg_norm_edit_dist": avg_norm_ed,
        "time_s": dt,
    }


if __name__ == "__main__":
    evaluate(EvalConfig())
