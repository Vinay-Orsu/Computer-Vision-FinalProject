"""Evaluate the model on validation set."""

from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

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
    provided_root: str = os.getenv("PROVIDED_ROOT", "../data/data/cv_dataset")
    synth_root: str = os.getenv("SYNTH_ROOT", "../data/data/synth_dataset")
    batch_size: int = int(os.getenv("BATCH_SIZE", "32"))
    num_workers: int = int(os.getenv("NUM_WORKERS", "8"))
    pin_memory: bool = True

    # model & runtime
    ckpt: str = str(Path(os.getenv("CHECKPOINT_ROOT", "../checkpoints")) / "model_step472500.pt")
    amp: bool = True
    compile: bool = False

    # reporting
    top_k_mistakes: int = 30


# Utilities
def _load_checkpoint(path: str, model: nn.Module, device: torch.Device) -> None:
    """Load a checkpoint handling common wrapper prefixes."""
    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("model", ckpt)

    if isinstance(state, dict):
        keys = list(state.keys())
        if any(k.startswith("_orig_mod.") for k in keys):
            state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
        if any(k.startswith("module.") for k in state.keys()):
            state = {k.replace("module.", "", 1): v for k, v in state.items()}

    model.load_state_dict(state, strict=True)


# Evaluation
def evaluate(cfg: EvalConfig):
    """
    Evaluate on the validation split and return:
      - items
      - ctc_loss (average)
      - exact_match_acc
      - ler (Levenshtein Error Rate)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # data
    val_loaders = load_val_loaders(provided_root=cfg.provided_root, synth_root=cfg.synth_root, batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, )
    val_loader = val_loaders.get("both_concat") or next(iter(val_loaders.values()), None)
    if val_loader is None:
        raise RuntimeError("No validation loader available. Check provided_root and synth_root.")

    # model
    model: MainModel = MainModel().to(device).eval()
    if not cfg.ckpt or not os.path.exists(cfg.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {cfg.ckpt}")
    _load_checkpoint(cfg.ckpt, model, device)

    # accumulators
    total_items = 0
    total_loss = 0.0
    exact_matches = 0
    sum_ler_terms = 0.0
    # store per-sample (ler, path, pred, gt)
    per_sample_ler = []

    with torch.inference_mode():
        for batch in val_loader:
            paths = batch["paths"]
            images = batch["images"].to(device, memory_format=torch.channels_last, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device, non_blocking=True)
            texts: Tuple[str, ...] = batch["texts"]

            logits, input_lengths = model.logits_and_lengths(images)  # [N, T, V]
            log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)  # [T, N, V]
            loss = model.ctc_loss(log_probs, targets, input_lengths, target_lengths)

            preds = model.greedy_decode_to_str(logits, input_lengths)

            n = images.size(0)
            total_items += n
            total_loss += float(loss.item()) * n

            for path, pred, gt in zip(paths, preds, texts):
                if pred == gt:
                    exact_matches += 1
                ed = Levenshtein.distance(gt, pred)

                # avoid divide by zero if target is empty
                denom = max(1, len(gt))
                sample_ler = ed / denom
                sum_ler_terms += sample_ler
                per_sample_ler.append((sample_ler, str(path), pred, gt,))

    # metrics
    avg_loss = total_loss / max(1, total_items)
    acc = exact_matches / max(1, total_items)
    ler = sum_ler_terms / max(1, total_items)

    print("==== Validation Results ====")
    print(f"items           : {total_items}")
    print(f"ctc_loss        : {avg_loss:.4f}")
    print(f"exact_match_acc : {acc:.2%}")
    print(f"ler             : {ler:.3f}")

    # Top-k highest LER samples
    if per_sample_ler:
        k = max(1, int(cfg.top_k_mistakes))
        per_sample_ler.sort(key=lambda x: x[0], reverse=True)
        topk = per_sample_ler[:k]
        print("\n==== Top-{} Highest LER Samples ====".format(len(topk)))
        for rank, (s_ler, path, pred, gt) in enumerate(topk, start=1):
            print(f"[{rank:02d}] {path}")
            print(f"     LER: ({s_ler:.3f})")
            print(f"     pred  : {pred}")
            print(f"     target: {gt}")
    else:
        print("\nNo samples collected for LER ranking.")


if __name__ == "__main__":
    evaluate(EvalConfig())
