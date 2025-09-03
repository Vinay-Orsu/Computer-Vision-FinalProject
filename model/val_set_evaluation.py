"""Evaluate the model on validation set."""

from __future__ import annotations

import os
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, cast

import Levenshtein
import torch
from torch import nn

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
    model: MainModel = MainModel().to(device)

    # load weights
    if not cfg.ckpt or not os.path.exists(cfg.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {cfg.ckpt}")
    _load_checkpoint(cfg.ckpt, model)

    if cfg.compile:
        model = torch.compile(model, mode="max-autotune", fullgraph=True, dynamic=False)

    # set model to evaluation mode
    model.eval()

    # AMP context
    if cfg.amp:
        amp_ctx = torch.amp.autocast(device_type=("cuda" if device.type == "cuda" else "cpu"))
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
                logits, model_input_lengths = model.logits_and_lengths(images)  # [N, T, V]
                log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)  # [T, N, V]
                loss = model.ctc_loss(log_probs, targets, model_input_lengths, target_lengths)

            N = images.size(0)
            total_loss += float(loss.item()) * N
            total_items += N

            # Greedy decode and compute string-level metrics
            predictions = model.greedy_decode_to_str(logits, model_input_lengths)

            for pred, gt in zip(predictions, texts):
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
