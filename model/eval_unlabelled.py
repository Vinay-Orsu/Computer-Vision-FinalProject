"""
Evaluation script for unlabeled TEST datasets using trained CTC models.

Runs inference on unlabeled test data and exports predictions to JSON.
Decoding is delegated to the model's own decoder (e.g. MainModel.greedy_decode_to_str)
instead of re-implementing CTC decoding here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional

from dotenv import load_dotenv

load_dotenv()

import torch
from torch.utils.data import DataLoader

from data.export_predictions_to_json import export_predictions_json
from data.pytorch_loader import load_test_loaders_unlabeled_provided
from model.main_model import MainModel


# Inference configuration
@dataclass
class EvalCfg:
    """
    Configuration for the inference pipeline on unlabeled TEST data.

    Attributes:
        provided_root: Root directory containing unlabeled test datasets.
        batch_size: Samples per batch. Larger => better GPU util, more VRAM.
        num_workers: Data loading workers (match CPU cores for throughput).
        pin_memory: Use pinned memory for faster CPU→GPU (enable on CUDA).
        max_items: Max items per dataset (None = full dataset).
        ckpt_path: Path to the trained model checkpoint file.
        out_dir: Directory where JSON predictions are written.
    """

    provided_root: str = os.getenv("PROVIDED_ROOT", "./data/cv_dataset")
    batch_size: int = 64
    num_workers: int = 8
    pin_memory: bool = True
    max_items: Optional[int] = None

    # paths
    ckpt_path: str = str(Path(os.getenv("CHECKPOINT_ROOT", "../checkpoints")) / "model_step472500.pt")
    out_dir: str = "../exports"


CFG = EvalCfg()


# Utilities
def _ensure_dir(p: str | Path) -> Path:
    """Create directory path if it doesn't exist (parents included)."""
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load_model(device: torch.device) -> MainModel:
    """
    Load the trained model from a checkpoint and prepare it for inference.

    Supports both structured checkpoints {"model": state_dict} and raw state_dicts.
    """
    ckpt_path = Path(CFG.ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model = MainModel().to(device)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, Mapping):
        raise KeyError("Checkpoint is not a mapping/dict-like object.")

    state = ckpt.get("model", ckpt)
    if not isinstance(state, Mapping):
        raise KeyError("Checkpoint 'model' key missing or invalid.")

    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def make_model_decode_fn(
    model: MainModel,
) -> Callable[[torch.Tensor, int], str]:
    """
    Adapter that exposes a per-sample decode function for export_predictions_json,
    while delegating all decoding to model.greedy_decode_to_str.

    The export util is expected to pass raw logits shaped [B, T, V] and an
    index i. We create uniform input_lengths=[T]*B (correct for fixed-shape
    pipelines) and ask the model to decode the whole batch, then return the i-th.
    """
    if not hasattr(model, "greedy_decode_to_str") or not callable(
        model.greedy_decode_to_str
    ):
        raise AttributeError(
            "Model does not expose 'greedy_decode_to_str(logits, input_lengths)'. "
            "Please implement it on the model to use model-driven decoding."
        )

    def decode_fn(logits: torch.Tensor, i: int) -> str:
        if logits.dim() != 3:
            raise ValueError(f"Expected [B, T, V], got {tuple(logits.shape)}")
        B, T, _ = logits.shape
        if not (0 <= i < B):
            raise IndexError(f"Sample index {i} out of bounds for batch size {B}")
        sample = logits[i].unsqueeze(0)         # [1, T, V]
        input_lengths = torch.tensor([T], dtype=torch.long, device=logits.device)
        return model.greedy_decode_to_str(sample, input_lengths)[0]

    return decode_fn


def _out_path_for_key(out_dir: Path, key: str) -> Path:
    """
    Determine output JSON filename for a given test partition key.
    Falls back to using the key if not recognized.
    """
    mapping = {
        "provided_p2": "predictions_part2.json",
        "provided_p3": "predictions_part3.json",
        "provided_p4": "predictions_part4.json",
        "both_concat": "predictions_provided_all.json",
    }
    fname = mapping.get(key, f"predictions_{key}.json")
    return out_dir / fname


# Main
def main() -> None:
    """
    Run inference over all available unlabeled TEST dataset partitions
    and export predictions to JSON files, decoding via the model's decoder.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Enable pinned memory only if using CUDA
    pin_memory = bool(CFG.pin_memory and device.type == "cuda")

    # Load unlabeled TEST dataloaders
    test_loaders: Dict[str, DataLoader] = load_test_loaders_unlabeled_provided(
        provided_root=CFG.provided_root,
        batch_size=CFG.batch_size,
        num_workers=CFG.num_workers,
        pin_memory=pin_memory,
    )

    if not test_loaders:
        print("[warn] No test loaders found. Nothing to do.")
        return

    # Load model
    model = _load_model(device)

    # Build decode adapter that delegates to the model's greedy decoder
    decode_fn = make_model_decode_fn(model)

    # Prepare output directory
    out_dir = _ensure_dir(CFG.out_dir)

    # Iterate loaders and export predictions
    with torch.inference_mode():
        for key, loader in test_loaders.items():
            if (
                not isinstance(loader, DataLoader)
                or len(getattr(loader, "dataset", [])) == 0
            ):
                print(f"[skip] Empty or invalid loader for key: {key!r}")
                continue

            out_path = _out_path_for_key(out_dir, key)
            print(f"[export] {key} -> {out_path}")

            export_predictions_json(
                test_loader=loader,  # parameter name kept for compatibility
                model=model,
                device=device,
                out_json=str(out_path),
                decode_fn=decode_fn,
                detect_fn=None,
                max_items=CFG.max_items,
            )

    print("Done.")


if __name__ == "__main__":
    main()
