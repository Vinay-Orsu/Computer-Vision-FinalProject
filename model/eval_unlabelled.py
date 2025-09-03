"""
Evaluation script for unlabeled TEST datasets using trained CTC models.

Runs inference on unlabeled test data, performs greedy CTC decoding,
and exports predictions to JSON. Supports batch processing and basic
performance/memory tuning via a config dataclass.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional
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


def make_ctc_decode_fn(
    blank_index: int, vocabulary: List[str]
) -> Callable[[torch.Tensor, int], str]:
    """Create a greedy CTC decoder that converts logits text for a single sample."""
    V = len(vocabulary)

    def decode_fn(logits: torch.Tensor, i: int) -> str:
        """
        Args:
            logits: [B, T, V] raw logits (pre-softmax) for a batch
            i: index of the sample within the batch
        """
        # Most likely token per timestep
        path = logits[i].argmax(dim=-1)  # [T]

        # Collapse consecutive duplicates
        collapsed = torch.unique_consecutive(path)

        # Remove blanks and map to characters
        tokens = [
            t for t in collapsed.tolist() if t != blank_index and 0 <= t < V
        ]
        return "".join(vocabulary[t] for t in tokens)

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
    and export predictions to JSON files.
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

    # Build CTC decoder from model config
    try:
        blank_index = int(model.blank_index)
        vocabulary = list(model.vocabulary)
    except Exception as e:
        raise AttributeError(
            "Model must expose 'blank_index' and 'vocabulary' for CTC decoding."
        ) from e

    decode_fn = make_ctc_decode_fn(
        blank_index=blank_index, vocabulary=vocabulary
    )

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
