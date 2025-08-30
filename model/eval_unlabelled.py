# eval_unlabeled_provided.py
from __future__ import annotations

from pathlib import Path
from typing import List

import torch
from torch.utils.data import DataLoader

from data.export_predictions_to_json import export_predictions_json
from data.pytorch_loader import load_test_loaders_unlabeled_provided
from model.main_model import MainModel


# =========================
# Hardcoded inference config
# =========================
class EvalCfg:
    provided_root: str = "cv_dataset"
    batch_size: int = 64
    num_workers: int = 8
    pin_memory: bool = True
    max_items: int | None = None  # None to run full set

    # model hyperparams must match training
    lr: float = 5e-5
    total_epochs: int = 500
    warmup_epochs: int = 5
    weight_decay: float = 0.025
    alpha: float = 50.0
    betas: tuple[float, float] = (0.9, 0.999)

    # paths
    ckpt_path: str = "checkpoints/model_final.pt"  # fill with your best checkpoint
    out_dir: str = "exports"                      # where JSONs will be written


CFG = EvalCfg()


# =========================
# Greedy CTC decode
# =========================
@torch.no_grad()
def ctc_greedy_decode(logits: torch.Tensor, i: int, blank_id: int | None = None, vocab: str | None = None) -> str:
    """
    logits: [N, T, V]
    returns a string for sample i using simple CTC collapse.
    """
    # Pick class ids
    probs = logits[i].softmax(dim=-1)           # [T, V]
    path = probs.argmax(dim=-1).tolist()        # [T]

    # Default blank: last index if not given
    V = logits.size(-1)
    blank = V - 1 if blank_id is None else int(blank_id)

    # Collapse repeats and remove blanks
    tokens: List[int] = []
    prev = None
    for p in path:
        if p != blank and p != prev:
            tokens.append(p)
        prev = p

    # If vocab is provided, map tokens to chars
    if vocab is None:
        # Fallback to numeric ids for debugging
        return "".join(str(t) for t in tokens)

    # Clamp to vocab range
    tokens = [t for t in tokens if 0 <= t < len(vocab)]
    return "".join(vocab[t] for t in tokens)


# =========================
# Wrapper to get logits
# =========================
class InferenceModel(torch.nn.Module):
    """
    Wrap MainModel to provide forward -> logits [N, T, V] for export_predictions_json.
    """
    def __init__(self, base: MainModel):
        super().__init__()
        self.base = base

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # base.logits_and_lengths returns (logits, input_lengths)
        logits, _ = self.base.logits_and_lengths(images, None)
        return logits  # [N, T, V]


def _load_model(device: torch.device) -> MainModel:
    m = MainModel(
        lr=CFG.lr,
        total_epochs=CFG.total_epochs,
        warmup_epochs=CFG.warmup_epochs,
        weight_decay=CFG.weight_decay,
        alpha=CFG.alpha,
        betas=CFG.betas,
    ).to(device)
    ckpt = torch.load(CFG.ckpt_path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    m.load_state_dict(state)
    m.eval()
    return m


def _ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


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

    # Load model and wrap for logits export
    base_model = _load_model(device)
    model = InferenceModel(base_model).to(device)

    # Vocabulary should match datasets
    vocabulary = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    decode_fn = lambda logits, i: ctc_greedy_decode(logits, i, blank_id=len(vocabulary), vocab=vocabulary)
    # Note: if your blank id is not len(vocabulary), update blank_id accordingly.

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
            model=model,
            device=device,
            out_json=str(out_path),
            decode_fn=decode_fn,
            detect_fn=None,          # add a detector if you have one
            max_items=CFG.max_items,
        )

    print("Done.")


if __name__ == "__main__":
    main()
