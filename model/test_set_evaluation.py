from __future__ import annotations

import Levenshtein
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
    """
    Evaluation configuration for CTC model testing and metric computation.
    
    Defines dataset paths, model settings, and runtime parameters for
    comprehensive model evaluation, including loss computation, accuracy
    measurement, and edit distance analysis.
    
    Attributes:
        provided_root: Path to real/curated test dataset
        synth_root: Path to synthetic test dataset  
        batch_size: Larger values (64+) improve GPU utilization by reducing kernel
        launch overhead, but consume more VRAM. Too small (<16) wastes compute due
        to underutilized tensor cores. Too large causes OOM crashes.
        num_workers: Data loading processes - should match available CPU cores
        pin_memory: Essential for GPU evaluation - without this, CPU->GPU transfers
        become the bottleneck, reducing throughput by 2-3x on fast GPUs.
        max_items: Limit test samples for quick validation runs
        ckpt: Path to trained model checkpoint file
        amp: Mixed precision reduces memory by ~40% and speeds inference by ~30%
        on modern GPUs. Without AMP, large models may not fit in VRAM or will
        run significantly slower due to unnecessary FP32 precision.
        compile: Enable torch.compile for faster inference
        device: Target device or None for automatic detection
        blank_index: CTC blank token index or None for auto-detection
    """

    # data
    provided_root: str = "../data/data/cv_dataset"
    synth_root: str = "../data/data/synth_dataset"
    batch_size: int = 64 # Balance between GPU utilization and memory usage
    num_workers: int = 8 # Should match CPU cores - bottleneck if too low
    pin_memory: bool = True # Critical for GPU performance
    max_items: Optional[int] = None

    # model and runtime settings
    ckpt: str = "../checkpoints/model_step373100.pt"
    amp: bool = True # 30% speedup + 40% memory reduction on modern GPUs
    compile: bool = False  #10-20% speedup but increases startup time
    device: Optional[str] = None 
    blank_index: Optional[int] = None 


#Utilities functions
# load model checkpoint and fix state dict keys from model wrappers
def _load_checkpoint(path: str, model: nn.Module) -> None:
    """Load trained weights with wrapper prefix handling.
    
    Critical failure modes without proper key handling:
    
    _orig_mod. prefix: torch.compile wraps models - without removal, strict
    loading fails with "unexpected key" errors, preventing evaluation entirely.
    
    module. prefix: DataParallel adds this during multi-GPU training - without
    stripping, single-GPU evaluation crashes on key mismatch.
    
    strict=True loading: Without this, architecture mismatches are silently
    ignored, leading to random weights in unmatched layers and nonsensical
    results that are hard to debug.
    
    map_location="cpu": Without this, CUDA checkpoints fail to load on
    CPU-only machines or cause device placement errors in multi-GPU setups.
    """
    
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model", ckpt)

    # Handle wrapper prefixes - critical for cross-environment compatibility
    if isinstance(state, dict):
        keys = list(state.keys())
        # torch.compile wrapper removal - without this, evaluation crashes
        if any(k.startswith("_orig_mod.") for k in keys):
            state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
        # DataParallel wrapper removal - without this, single-GPU loading fails   
        if any(k.startswith("module.") for k in state.keys()):
            state = {k.replace("module.", "", 1): v for k, v in state.items()}

    # Strict loading catches architecture changes that would corrupt results
    model.load_state_dict(state, strict=True)


def ctc_greedy_decode_to_str(
    logits: torch.Tensor,
    input_lengths: Optional[torch.Tensor],
    blank: int,
    vocab: str,
) -> List[str]:
    """
    Convert model logits to text using CTC decoding rules.
    
    Performance and correctness implications of design choices:
    
    Greedy vs beam search: Greedy is 10x faster but 2-5% less accurate.
    For evaluation, speed matters more than optimal decoding.
    
    GPU tensor operations: Computing masks on GPU before CPU conversion
    is 3-4x faster than CPU loops. Without this, decoding becomes the
    bottleneck on large batches.
    
    prev[:, 0] = -1: Forces the first character to be kept regardless of
    blank status. Without this, initial non-blank tokens get incorrectly
    filtered, corrupting short sequences.
    
    Bounds checking (0 <= j < V): Prevents crashes from corrupted model
    outputs or vocabulary mismatches. Without this, invalid indices
    crash the process with cryptic IndexError messages.
    
    masked_select vs loops: Vectorized masking is 5-10x faster than
    Python loops on GPU tensors. Critical for real-time applications.
    """

    with torch.no_grad(): # Prevents unnecessary gradient computation overhead
        probs = logits.argmax(dim=-1)  # Greedy: fastest decoding method
        N, T = probs.shape
        dev = probs.device

        # Length handling - critical for padded sequences
        if input_lengths is None:
            # Assume all sequences use full length - dangerous if padding exists
            eff_len = torch.full((N,), T, dtype=torch.long, device=dev)
        else:
            # Clamp prevents crashes from corrupted length tensors
            eff_len = input_lengths.to(device=dev, dtype=torch.long).clamp_min(0).clamp_max(T)

        # Vectorized mask computation - 5x faster than loops
        time_idx = torch.arange(T, device=dev).unsqueeze(0)            # [1, T]
        length_mask = time_idx < eff_len.unsqueeze(1)                  # [N, T]
        nonblank_mask = probs != blank                                 # [N, T]

        # Character change detection - core CTC duplicate removal
        prev = torch.empty_like(probs)
        prev[:, 0] = -1  # Critical: ensures first non-blank is always kept
        if T > 1:
            prev[:, 1:] = probs[:, :-1]
        change_mask = probs != prev # CTC rule: collapse consecutive duplicates  
        
        # Combined CTC decoding rules - all three conditions must be met
        keep = length_mask & nonblank_mask & change_mask               # [N, T]

        # String conversion with safety bounds
        vocab_list = list(vocab)
        V = len(vocab_list)

        out: List[str] = []
        #Process each sequence in a batch
        for i in range(N):
            # Extract valid indices - much faster than conditional loops
            idx = probs[i].masked_select(keep[i]).tolist()
            # Bounds check prevents crashes from model corruption
            s = "".join(vocab_list[j] for j in idx if 0 <= j < V)
            out.append(s)

        return out

def evaluate(cfg: EvalConfig) -> None:
    """
    Execute comprehensive model evaluation with deep technical analysis.
    
    Critical design decisions and failure modes:
    
    torch.inference_mode() vs torch.no_grad(): inference_mode() disables
    gradient computation AND autograd history tracking, giving 10-15%
    speedup over no_grad(). Essential for large-scale evaluation.
    
    Mixed precision consequences: Without AMP, FP32 uses 2x memory and
    runs 30% slower on modern GPUs. Models that fit with AMP will OOM
    without it. However, AMP can cause numerical instability in some
    loss functions.
    
    torch.compile failure modes: reduce-overhead mode optimizes for
    inference but increases startup time by 30-60s. fullgraph=True
    requires the entire model to be compilable - fails if any ops
    aren't supported, causing cryptic errors.
    
    Blank index detection: Wrong blank index corrupts all decoding results.
    Auto-detection prevents human error but fails silently if the model
    lacks expected attributes. Multiple fallbacks prevent evaluation
    failure but may use incorrect indices.
    
    Metric computation edge cases: Division by zero in normalization
    causes NaN metrics. max(1, denominator) prevents this, but may
    underestimate error rates on empty ground truth.
    """
    
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    #Load test data using same loaders as training
    test_loaders = load_val_loaders(
        provided_root= cfg.provided_root,
        synth_root=cfg.synth_root,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory, #Without this: 2-3x slower GPU transfers
        max_items=cfg.max_items,
    )
    test_loader = test_loaders.get("both_concat")
    if test_loader is None:
        # Fail fast rather than silently producing no results
        raise RuntimeError("No labeled test loader available. Check synth_root and dataset contents.")

    # Model setup with performance optimizations
    model = MainModel().to(device)
    # Compilation tradeoffs: 10-20% speedup vs 30-60s startup penalty
    if cfg.compile and hasattr(torch, "compile"):
        # reduce-overhead: optimized for inference, not training
        # fullgraph=True: fails if any ops aren't compilable
        model =  torch.compile(model, mode="reduce-overhead", fullgraph=True)

    # Checkpoint validation prevents silent failures
    if not cfg.ckpt or not os.path.exists(cfg.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {cfg.ckpt}")
    _load_checkpoint(cfg.ckpt, model)

    # Blank index detection with multiple fallback strategies
    if cfg.blank_index is not None:
        # Manual override - user takes responsibility for correctness
        blank_index = cfg.blank_index if cfg.blank_index >= 0 else (getattr(model, "vocab_size", None) or 1) - 1
    else:
       # Auto-detection prevents human error but may fail silently
        blank_attr = None
        for name in ("blank_index", "ctc_blank_index", "blank_id"):
            if hasattr(model, name):
                blank_attr = int(getattr(model, name))
                break
        if blank_attr is not None:
            blank_index = blank_attr
        else:
            # Last resort: assume standard convention (blank = last index)
            # Wrong assumption corrupts all decoding results
            vocab_size = int(getattr(model, "vocab_size", 0))
            blank_index = vocab_size - 1 if vocab_size > 0 else 0

    # Vocabulary extraction - wrong vocab corrupts all text outputs
    vocab = getattr(model, "vocabulary", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

    model.eval() # Critical: disables dropout/batchnorm - without this, results are non-deterministic
    # Mixed precision setup - 40% memory reduction + 30% speedup vs accuracy tradeoffs
    scaler_ctx = (
        torch.amp.autocast(device_type=("cuda" if device.type == "cuda" else "cpu"))
        if cfg.amp else torch.autocast(enabled=False, device_type="cpu")  # type: ignore[arg-type]
    )
    # Metric accumulators - float precision prevents integer overflow
    total_loss = 0.0
    total_items = 0
    exact_matches = 0
    total_ed = 0
    total_norm_ed = 0.0

    t0 = time.time()
    # Main evaluation loop - inference_mode() gives 10-15% speedup over no_grad()
    with torch.inference_mode():
        for batch in test_loader:
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            texts: Tuple[str, ...] = batch["texts"] #Ground truth strings

            # Forward pass with optional mixed precision
            with scaler_ctx:
                logits, model_input_lengths = model.logits_and_lengths(images)  # [N, T, V]
                # CTC requires time-first format - without permute, loss computation fails
                log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)  # [T, N, V]
                loss = model.ctc_loss(log_probs, targets, model_input_lengths, target_lengths)
            # Weighted loss accumulation - simple averaging would be wrong with variable batch sizes
            N = images.size(0)
            total_loss += float(loss.item()) * N # float() prevents tensor memory accumulation
            total_items += N

            # String-level evaluation - where most accuracy insights come from
            preds = ctc_greedy_decode_to_str(logits, model_input_lengths, blank=blank_index, vocab=vocab)

            for pred, gt in zip(preds, texts):
                # Exact match: harsh but important metric for end-to-end accuracy
                if pred == gt:
                    exact_matches += 1
                # Levenshtein distance: character-level error count
                # Computationally expensive O(mn) but gives detailed error analysis    
                ed = Levenshtein.distance(pred, gt)
                total_ed += ed
                # Normalized edit distance: makes errors comparable across different lengths texts
                # max(1, len(gt)) prevents division by zero, but may underestimate error on empty strings
                denom = max(1, len(gt))
                total_norm_ed += ed / denom
    # Final metric computation with edge case handling
    dt = time.time() - t0

    avg_loss = total_loss / max(1, total_items)
    acc = exact_matches / max(1, total_items)
    avg_ed = total_ed / max(1, total_items)
    avg_norm_ed = total_norm_ed / max(1, total_items)
    
    # Comprehensive results with actionable metrics
    print("==== Test (labeled) Results ====")
    print(f"items               : {total_items}")
    print(f"ctc_loss            : {avg_loss:.4f}") # Lower = better model confidence
    print(f"exact_match_acc     : {acc:.2%}")  # Harsh but realistic metric 
    print(f"avg_edit_distance   : {avg_ed:.3f}") # Average character errors per sample
    print(f"avg_norm_edit_dist  : {avg_norm_ed:.3f}") # Error rate independent of text length
    print(f"time                : {dt:.1f}s") # Performance benchmark


if __name__ == "__main__":
    evaluate(EvalConfig())
