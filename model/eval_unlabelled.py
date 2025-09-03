"""Run inference on unlabeled TEST data with a trained CTC model and export JSON predictions."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from model.val_set_evaluation import _load_checkpoint
import torch
from torch.utils.data import DataLoader
from dotenv import load_dotenv

from data.export_predictions_to_json import export_predictions_json
from data.pytorch_loader import load_test_loaders_unlabeled_provided
from model.main_model import MainModel

load_dotenv()


# Config
@dataclass
class EvalCfg:
    provided_root: str = os.getenv("PROVIDED_ROOT", "./data/cv_dataset")
    batch_size: int = int(os.getenv("EVAL_BATCH_SIZE", 64))
    num_workers: int = int(os.getenv("EVAL_NUM_WORKERS", 8))
    pin_memory: bool = True
    max_items: Optional[int] = None
    ckpt_path: str = str(
        Path(os.getenv("CKPT_DIR", "./checkpoints")) / "model_step472500.pt"
    )
    out_dir: str = os.getenv("EVAL_OUT_DIR", "../exports")


def _get_env_int(name: str) -> Optional[int]:
    v = os.getenv(name)
    try:
        return int(v) if v is not None else None
    except Exception:
        return None


CFG = EvalCfg()
CFG.max_items = _get_env_int("EVAL_MAX_ITEMS") or CFG.max_items


# Utilities
def _ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _out_path_for_key(out_dir: Path, key: str) -> Path:
    mapping = {
        "provided_p2": "predictions_part2.json",
        "provided_p3": "predictions_part3.json",
        "provided_p4": "predictions_part4.json",
        "both_concat": "predictions_provided_all.json",
    }
    return out_dir / mapping.get(key, f"predictions_{key}.json")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = bool(CFG.pin_memory and device.type == "cuda")

    # Load test loaders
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
    model = MainModel().to(device)
    _load_checkpoint(CFG.ckpt_path, model, device)
    model.eval()

    # Decode adapter
    def decode_fn(logits: torch.Tensor, i: int) -> str:
        return model.greedy_decode_to_str(logits)[i]

    out_dir = _ensure_dir(CFG.out_dir)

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
                test_loader=loader,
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
