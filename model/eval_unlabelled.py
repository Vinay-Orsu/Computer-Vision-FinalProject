# eval_unlabelled.py
from __future__ import annotations

from pathlib import Path
from typing import List, Callable

import torch
from torch.utils.data import DataLoader

from data.export_predictions_to_json import export_predictions_json
from data.pytorch_loader import load_test_loaders_unlabeled_provided
from model.main_model import MainModel


# =========================
# Inference config
# =========================
class EvalCfg:
    provided_root: str = "cv_dataset"
    batch_size: int = 64
    num_workers: int = 8
    pin_memory: bool = True
    max_items: int | None = None  # None runs full set

    # paths
    ckpt_path: str = "checkpoints/model_final.pt"  # fill with your best checkpoint
    out_dir: str = "exports"                       # where JSONs will be written


CFG = EvalCfg()


# =========================
# Utilities
# =========================
def _ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load_model(device: torch.device) -> MainModel:
    """
    Instantiate MainModel, load weights, move to eval mode.
    Optimizer hyperparams in MainModel.__init__ are irrelevant for inference,
    so we just construct with defaults that match the architecture.
    """
    model = MainModel().to(device)
    ckpt = torch.load(CFG.ckpt_path, map_location="cpu")

    # Accept either a plain state_dict or a dict with key "model"
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def make_ctc_decode_fn(blank_index: int, vocabulary: List[str]) -> Callable[[torch.Tensor, int], str]:
    """
    Build a decode function compatible with export_predictions_json:
      decode_fn(logits, i) -> string
    Uses simple greedy CTC collapse with the model's blank_index and vocabulary.
    """
    V = len(vocabulary)

    def decode_fn(logits: torch.Tensor, i: int) -> str:
        # logits: [N, T, C]; pick sample i -> [T, C]
        # Use argmax path and collapse repeats, removing blanks.
        path = logits[i].argmax(dim=-1)  # [T]
        collapsed = torch.unique_consecutive(path)
        keep = collapsed != blank_index
        tokens = collapsed[keep].tolist()
        # Clamp to vocab range and map to chars
        tokens = [t for t in tokens if 0 <= t < V]
        return "".join(vocabulary[t] for t in tokens)

    return decode_fn


# =========================
# Main
# =========================
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build provided unlabeled test loaders
    test_loaders = load_test_loaders_unlabeled_provided(
        provided_root=CFG.provided_root,
        batch_size=CFG.batch_size,
        num_workers=CFG.num_workers,
        pin_memory=CFG.pin_memory,
        max_items=CFG.max_items,
    )

    # Load model; we will call it directly since MainModel.forward returns logits [N, T, C]
    model = _load_model(device)

    # Decoder is derived from the loaded model to avoid hardcoding anything
    decode_fn = make_ctc_decode_fn(blank_index=model.blank_index, vocabulary=model.vocabulary)

    out_dir = _ensure_dir(CFG.out_dir)

    # Export per part if present
    per_key_out = {
        "provided_p2": out_dir / "predictions_part2.json",
        "provided_p3": out_dir / "predictions_part3.json",
        "provided_p4": out_dir / "predictions_part4.json",
        "both_concat": out_dir / "predictions_provided_all.json",
    }

    for key, loader in test_loaders.items():
        if not isinstance(loader, DataLoader) or len(loader.dataset) == 0:
            continue
        out_path = per_key_out.get(key)
        if out_path is None:
            continue

        print(f"[export] {key} -> {out_path}")
        export_predictions_json(
            test_loader=loader,
            model=model,           # MainModel: images -> logits [N, T, C]
            device=device,
            out_json=str(out_path),
            decode_fn=decode_fn,   # uses model.blank_index and model.vocabulary
            detect_fn=None,        # add a detector if you have one
            max_items=CFG.max_items,
        )

    print("Done.")


if __name__ == "__main__":
    main()
