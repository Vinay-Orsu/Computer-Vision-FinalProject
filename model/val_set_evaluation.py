"""Evaluate the model on validation set."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

from dotenv import load_dotenv
from tqdm.auto import tqdm
import Levenshtein
import torch
from torch import nn

from data.util.topk import TopK
from data.pytorch_loader import load_val_loaders
from model.main_model import MainModel

load_dotenv()


@dataclass
class EvalConfig:
    """Configuration wrapper for validation-time evaluation."""

    # data
    provided_root: str = os.getenv("PROVIDED_ROOT", "../data/data/cv_dataset")
    synth_root: str = os.getenv("SYNTH_ROOT", "../data/data/synth_dataset")
    batch_size: int = int(os.getenv("BATCH_SIZE", "32"))
    num_workers: int = int(os.getenv("NUM_WORKERS", "8"))
    pin_memory: bool = True

    # model & runtime
    # model_step472500: # ctc_loss : 0.5400 # exact_match_acc : 61.78% # ler : 0.105
    # model_step405000: # ctc_loss : 0.5445 # exact_match_acc : 60.41% # ler : 0.109

    ckpt: str = str(
        Path(os.getenv("CHECKPOINT_ROOT", "../checkpoints"))
        / "model_step410625.pt"
    )

    # reporting
    top_k_mistakes: int = 0


def _load_checkpoint(path: str, model: nn.Module, device: torch.device) -> None:
    """Load a checkpoint handling common wrapper prefixes."""
    ckpt = torch.load(path, map_location=device)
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


def evaluate(cfg: EvalConfig):
    """
    Evaluate on the validation split and return:
      - items
      - ctc_loss (average)
      - exact_match_acc
      - ler (Levenshtein Error Rate)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load validation data
    val_loaders = load_val_loaders(
        provided_root=cfg.provided_root,
        synth_root=cfg.synth_root,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )
    val_loader = val_loaders.get("both_concat") or next(
        iter(val_loaders.values()), None
    )
    if val_loader is None:
        raise RuntimeError(
            "No validation loader available. Check provided_root and synth_root."
        )

    # Load model
    model: MainModel = MainModel().to(device).eval()

    if not cfg.ckpt or not os.path.exists(cfg.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {cfg.ckpt}")
    _load_checkpoint(cfg.ckpt, model, device)

    model = torch.compile(
        model, mode="max-autotune", fullgraph=True, dynamic=False
    )

    # accumulators
    total_items = 0
    total_loss = 0.0
    exact_matches = 0
    sum_ler_terms = 0.0

    # store per-sample (ler, path, pred, gt)
    ler_topk = TopK(cfg.top_k_mistakes)

    # Validation loop
    with torch.inference_mode():
        pbar = tqdm(val_loader, desc="Validating", unit="batch")
        for batch in pbar:
            # Move data to device and prepare for inference
            paths = batch["paths"]
            images = batch["images"].to(
                device, memory_format=torch.channels_last, non_blocking=True
            )
            targets = batch["targets"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(
                device, non_blocking=True
            )
            texts: Tuple[str, ...] = batch["texts"]

            # Forward pass
            with torch.amp.autocast(device_type=device.type):
                logits, input_lengths = model.logits_and_lengths(
                    images
                )  # [N, T, V]
                log_probs = logits.log_softmax(dim=-1).permute(
                    1, 0, 2
                )  # [T, N, V]
                loss = model.ctc_loss(
                    log_probs, targets, input_lengths, target_lengths
                )

            # Decode predictions
            preds = model.greedy_decode_to_str(logits, input_lengths)

            n = images.size(0)
            total_items += n
            total_loss += float(loss.item()) * n

            # Update metrics
            exact_matches += sum(p == t for p, t in zip(preds, texts))
            lers = [
                Levenshtein.distance(text, pred) / len(text)
                for text, pred in zip(texts, preds)
            ]
            sum_ler_terms += sum(lers)

            if cfg.top_k_mistakes > 0:
                for ler, path, pred, text in zip(lers, paths, preds, texts):
                    ler_topk.add(
                        (
                            ler,
                            str(path),
                            pred,
                            text,
                        )
                    )

    # Calculate metrics
    avg_loss = total_loss / total_items
    acc = exact_matches / total_items
    ler = sum_ler_terms / total_items

    print("==== Validation Results ====")
    print(f"items           : {total_items}")
    print(f"ctc_loss        : {avg_loss:.4f}")
    print(f"exact_match_acc : {acc:.2%}")
    print(f"ler             : {ler:.3f}")

    if cfg.top_k_mistakes <= 0:
        return

    print("\n==== Top-{} Highest LER Samples ====".format(len(ler_topk)))

    for rank, (s_ler, path, pred, text) in enumerate(
        ler_topk.get_topk(), start=1
    ):
        print(f"[{rank:02d}] {path}")
        print(f"     LER: ({s_ler:.3f})")
        print(f"     pred  : {pred}")
        print(f"     target: {text}")


if __name__ == "__main__":
    evaluate(EvalConfig())
