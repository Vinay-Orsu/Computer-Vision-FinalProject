from __future__ import annotations

import Levenshtein

"""
Evaluation script for trained CTC models on labeled test data.
Calculates CTC loss and accuracy metrics, including edit distances.
"""

import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from torch import nn

from data.pytorch_loader import load_val_loaders
from model.main_model import MainModel

## config for evaluation parameters for the data paths, batch size, model settings
@dataclass
class EvalConfig:
    """ Configuration for evaluation parameters including data paths, batch size, and model settings."""
    # data
    provided_root: str = "../data/data/cv_dataset"
    synth_root: str = "../data/data/synth_dataset"
    batch_size: int = 64
    num_workers: int = 8
    pin_memory: bool = True
    max_items: Optional[int] = None

    # model and runtime settings
    ckpt: str = "../checkpoints/model_step373100.pt"
    amp: bool = True
    compile: bool = False
    device: Optional[str] = None  # "cuda", "cpu" or None for auto
    blank_index: Optional[int] = None  # if None, auto-detect; if -1, use last class


#Utilities functions
# load model checkpoint and fix state dict keys from model wrappers
def _load_checkpoint(path: str, model: nn.Module) -> None:
    """
    Load model weights from checkpoint and handle wrapper prefixes.
    Removes prefixes from torch.compile (_orig_mod.) and DataParallel (module.)
    """
    
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model", ckpt)

    # Normalize possible wrappers from torch. compile and DataParallel
    if isinstance(state, dict):
        keys = list(state.keys())
        if any(k.startswith("_orig_mod.") for k in keys):
            state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
        if any(k.startswith("module.") for k in state.keys()):
            state = {k.replace("module.", "", 1): v for k, v in state.items()}

    # Strict load after key normalization
    model.load_state_dict(state, strict=True)

# greedy CTC decode - converts model output to text strings
# removes blanks and collapses repeated characters
def ctc_greedy_decode_to_str(
    logits: torch.Tensor,
    input_lengths: Optional[torch.Tensor],
    blank: int,
    vocab: str,
) -> List[str]:
    """
    Convert model logits to text strings using greedy CTC decoding.
    Removes blanks and collapses repeated characters according to CTC rules.
    """

    with torch.no_grad():
        # Get most likely character at each timestep (greedy decoding)
        probs = logits.argmax(dim=-1)  # stays on device
        N, T = probs.shape
        dev = probs.device

        # Handle variable sequence lengths
        if input_lengths is None:
            eff_len = torch.full((N,), T, dtype=torch.long, device=dev)
        else:
            eff_len = input_lengths.to(device=dev, dtype=torch.long).clamp_min(0).clamp_max(T)

        # Create masks for: valid positions, non-blank tokens, and character changes
        time_idx = torch.arange(T, device=dev).unsqueeze(0)            # [1, T]
        length_mask = time_idx < eff_len.unsqueeze(1)                  # [N, T]
        nonblank_mask = probs != blank                                 # [N, T]

        # Change mask: detect when character changes from previous timestep
        prev = torch.empty_like(probs)
        prev[:, 0] = -1
        if T > 1:
            prev[:, 1:] = probs[:, :-1]
        change_mask = probs != prev                                    # [N, T]

        keep = length_mask & nonblank_mask & change_mask               # [N, T]

        # Convert indices to strings using vocabulary
        vocab_list = list(vocab)
        V = len(vocab_list)

        out: List[str] = []
        #Process each sequence in a batch
        for i in range(N):
            # Get character indices that should be kept
            idx = probs[i].masked_select(keep[i]).tolist()
            # Convert indices to characters with bounds checking
            s = "".join(vocab_list[j] for j in idx if 0 <= j < V)
            out.append(s)

        return out

def evaluate(cfg: EvalConfig) -> None:
    """
    Main evaluation function: runs the model on test data and calculates accuracy metrics.
    Prints comprehensive results including CTC loss, exact match accuracy, and edit distances.
    """
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    #Load test data using same loaders as training
    test_loaders = load_val_loaders(
        provided_root= cfg.provided_root,
        synth_root=cfg.synth_root,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        max_items=cfg.max_items,
    )
    test_loader = test_loaders.get("both_concat")
    if test_loader is None:
        raise RuntimeError("No labeled test loader available. Check synth_root and dataset contents.")

    # Setup model and load trained weights
    model = MainModel().to(device)

    if cfg.compile and hasattr(torch, "compile"):
        model =  torch.compile(model, mode="reduce-overhead", fullgraph=True)

    # Load checkpoint with error handling
    if not cfg.ckpt or not os.path.exists(cfg.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {cfg.ckpt}")
    _load_checkpoint(cfg.ckpt, model)

    # Determine CTC blank token index (tries multiple methods)
    if cfg.blank_index is not None:
        blank_index = cfg.blank_index if cfg.blank_index >= 0 else (getattr(model, "vocab_size", None) or 1) - 1
    else:
       #Try to find blank index from model attributes
        blank_attr = None
        for name in ("blank_index", "ctc_blank_index", "blank_id"):
            if hasattr(model, name):
                blank_attr = int(getattr(model, name))
                break
        if blank_attr is not None:
            blank_index = blank_attr
        else:
            # Fallback: use the last vocabulary position
            vocab_size = int(getattr(model, "vocab_size", 0))
            blank_index = vocab_size - 1 if vocab_size > 0 else 0

    # Get vocabulary for decoding (model attribute or default alphanumeric)
    vocab = getattr(model, "vocabulary", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

    model.eval()
    # Setup automatic mixed precision context if enabled
    scaler_ctx = (
        torch.amp.autocast(device_type=("cuda" if device.type == "cuda" else "cpu"))
        if cfg.amp else torch.autocast(enabled=False, device_type="cpu")  # type: ignore[arg-type]
    )
    # Initialize metrics counters
    total_loss = 0.0
    total_items = 0
    exact_matches = 0
    total_ed = 0
    total_norm_ed = 0.0

    t0 = time.time()
    # Run evaluation on all test batches
    with torch.inference_mode():
        for batch in test_loader:
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            texts: Tuple[str, ...] = batch["texts"] #Ground truth strings

            # Forward pass with optional mixed precision
            with scaler_ctx:
                logits, model_input_lengths = model.logits_and_lengths(images)  # [N, T, V]
                log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)  # [T, N, V]
                loss = model.ctc_loss(log_probs, targets, model_input_lengths, target_lengths)
            # Accumulate loss
            N = images.size(0)
            total_loss += float(loss.item()) * N
            total_items += N

            # Decode predictions to strings and calculate string-level metrics
            preds = ctc_greedy_decode_to_str(logits, model_input_lengths, blank=blank_index, vocab=vocab)

            for pred, gt in zip(preds, texts):
                if pred == gt:
                    exact_matches += 1
                # Calculate edit distance (number of character errors)    
                ed = Levenshtein.distance(pred, gt)
                total_ed += ed
                # Calculate normalized edit distance (as fraction of ground truth length)
                denom = max(1, len(gt))
                total_norm_ed += ed / denom
    # Calculate final metrics
    dt = time.time() - t0

    avg_loss = total_loss / max(1, total_items)
    acc = exact_matches / max(1, total_items)
    avg_ed = total_ed / max(1, total_items)
    avg_norm_ed = total_norm_ed / max(1, total_items)
    
    # Print comprehensive results
    print("==== Test (labeled) Results ====")
    print(f"items               : {total_items}")
    print(f"ctc_loss            : {avg_loss:.4f}")
    print(f"exact_match_acc     : {acc:.2%}")
    print(f"avg_edit_distance   : {avg_ed:.3f}")
    print(f"avg_norm_edit_dist  : {avg_norm_ed:.3f}")
    print(f"time                : {dt:.1f}s")


if __name__ == "__main__":
    evaluate(EvalConfig())
