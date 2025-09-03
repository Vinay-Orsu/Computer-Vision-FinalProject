"""
Evaluation script for (unlabeled) validation datasets using trained CTC models.

This module runs inference on unlabeled validation data, performs CTC decoding,
and exports predictions to JSON for submission or analysis. It supports batch
processing with configurable memory/performance settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional
import inspect

import torch
from torch.utils.data import DataLoader

from data.export_predictions_to_json import export_predictions_json
from data import pytorch_loader as pl
from model.main_model import MainModel


# Inference configuration
@dataclass
class EvalCfg:
    """
    Configuration for the inference pipeline on unlabeled validation data.

    Attributes:
        data_root: Root directory containing (unlabeled) validation datasets.
        batch_size: Samples per batch. Larger => better GPU util, more VRAM usage.
        num_workers: Parallel data loading workers.
        pin_memory: Pinned memory for faster CPU→GPU transfers (CUDA recommended).
        max_items: Max items to process per dataset (None = full dataset).
        ckpt_path: Path to trained model checkpoint file with weights.
        out_dir: Directory to write JSON prediction files.
    """

    data_root: str = "cv_dataset"
    batch_size: int = 64
    num_workers: int = 8
    pin_memory: bool = True
    max_items: Optional[int] = None

    # paths
    ckpt_path: str = "checkpoints/model_step472500.pt"  # best checkpoint
    out_dir: str = "exports"  # JSON output directory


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

    Handles both structured checkpoints {"model": state_dict} and raw state_dicts.
    """
    ckpt_path = Path(CFG.ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Initialize architecture (optimizer params irrelevant for inference)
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
    """
    Create a greedy CTC decoder that converts logits → text for a single sample.
    """
    V = len(vocabulary)

    def decode_fn(logits: torch.Tensor, i: int) -> str:
        """
        Args:
            logits: [B, T, V] raw logits (pre-softmax) for a batch
            i: index of the sample within the batch

        Returns:
            Decoded string after greedy CTC collapse and blank removal.
        """
        # [T]
        path = logits[i].argmax(dim=-1)

        # Collapse consecutive duplicates
        collapsed = torch.unique_consecutive(path)

        # Remove blanks + map to chars
        tokens = collapsed[collapsed != blank_index].tolist()
        tokens = [t for t in tokens if 0 <= t < V]
        return "".join(vocabulary[t] for t in tokens)

    return decode_fn


def _get_val_loaders(
    *,
    data_root: str,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> Dict[str, DataLoader]:
    """
    Retrieve validation loaders from data.pytorch_loader.

    Tries a few common function names so the script works across codebases:
      - load_val_loaders_unlabeled_provided
      - load_val_loaders_unlabeled
      - load_val_loaders
      - load_valid_loaders_unlabeled_provided
      - load_valid_loaders

    Raises:
        AttributeError if no suitable function is found.
        TypeError if the returned object is not a mapping of DataLoader.
    """
    candidate_names = [
        "load_val_loaders_unlabeled_provided",
        "load_val_loaders_unlabeled",
        "load_val_loaders",
        "load_valid_loaders_unlabeled_provided",
        "load_valid_loaders",
    ]
    last_err: Optional[Exception] = None
    for name in candidate_names:
        fn = getattr(pl, name, None)
        if fn is None or not callable(fn):
            continue
        try:
            # Build kwargs according to the function signature
            sig = inspect.signature(fn)
            params = sig.parameters.keys()
            kwargs = {}

            # Root/data directory argument
            if "provided_root" in params:
                kwargs["provided_root"] = data_root
            elif "data_root" in params:
                kwargs["data_root"] = data_root
            elif "root" in params:
                kwargs["root"] = data_root
            # Optional common args
            if "batch_size" in params:
                kwargs["batch_size"] = batch_size
            if "num_workers" in params:
                kwargs["num_workers"] = num_workers
            if "pin_memory" in params:
                kwargs["pin_memory"] = pin_memory

            # Prefer kwargs call; if no named root param, try positional fallback
            if kwargs:
                loaders = fn(**kwargs)
            else:
                loaders = fn(data_root)

            if not isinstance(loaders, Mapping):
                raise TypeError(f"{name} did not return a mapping.")
            # quick sanity check that values look like DataLoaders
            if not all(isinstance(v, DataLoader) for v in loaders.values()):
                raise TypeError(
                    f"{name} return contains non-DataLoader values."
                )
            return dict(loaders)
        except Exception as e:  # keep trying other candidates
            last_err = e
            continue
            continue

    hint = (
        f"Last error: {last_err}"
        if last_err
        else "No candidate functions found."
    )
    raise AttributeError(
        "Could not find a validation loader function in data.pytorch_loader. "
        "Expected one of: " + ", ".join(candidate_names) + f". {hint}"
    )


def _derive_out_path(out_dir: Path, key: str) -> Path:
    """
    Create an output JSON filename for a given loader key.

    Known remaps are handled for nicer names; otherwise default to the key.
    """
    remap = {
        # common validation partitions
        "val_p2": "predictions_val_part2.json",
        "val_p3": "predictions_val_part3.json",
        "val_p4": "predictions_val_part4.json",
        "val_all": "predictions_val_all.json",
        "both_concat": "predictions_val_all.json",
        # sometimes people reuse 'provided_*' even for val splits
        "provided_p2": "predictions_val_part2.json",
        "provided_p3": "predictions_val_part3.json",
        "provided_p4": "predictions_val_part4.json",
    }
    fname = remap.get(key, f"predictions_{key}.json")
    return out_dir / fname


if __name__ == "__main__":
    # Run inference over all available validation dataset partitions and
    # export predictions to JSON files.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Prefer enabling pinned memory only if CUDA is available
    pin_memory = bool(CFG.pin_memory and device.type == "cuda")

    # Load validation dataloaders
    val_loaders = _get_val_loaders(
        data_root=CFG.data_root,
        batch_size=CFG.batch_size,
        num_workers=CFG.num_workers,
        pin_memory=pin_memory,
    )

    if not val_loaders:
        print("[warn] No validation loaders found. Nothing to do.")
        exit()

    # Load model
    model = _load_model(device)

    # Build CTC decoder from model config
    try:
        blank_index = int(model.blank_index)  # type: ignore[attr-defined]
        vocabulary = list(model.vocabulary)  # type: ignore[attr-defined]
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
        for key, loader in val_loaders.items():
            if (
                not isinstance(loader, DataLoader)
                or len(getattr(loader, "dataset", [])) == 0
            ):
                print(f"[skip] Empty or invalid loader for key: {key!r}")
                continue

            out_path = _derive_out_path(out_dir, key)
            print(f"[export] {key} -> {out_path}")

            export_predictions_json(
                test_loader=loader,  # keeping param name for compatibility
                model=model,
                device=device,
                out_json=str(out_path),
                decode_fn=decode_fn,
                detect_fn=None,
                max_items=CFG.max_items,
            )

    print("Done.")
