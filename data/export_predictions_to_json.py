# export_predictions_to_json.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch.utils.data import ConcatDataset, DataLoader


# ------------------------
# Helpers to get image_id
# ------------------------
def _get_image_id_from_dataset(ds, global_index: int) -> str:
    """
    Return the image_id string stored by your underlying labeled dataset.
    Works for ConcatDataset of those datasets as well.

    Assumes each underlying dataset has:
        ds.samples[local_index] == (image_id, text)  # as in CAPTCHADatasetLabeled
    """
    if isinstance(ds, ConcatDataset):
        # Map global index -> local (dataset_i, idx_i)
        cum = ds.cumulative_sizes
        datasets = ds.datasets
        # Find which sub-dataset this index belongs to
        for di, end in enumerate(cum):
            start = 0 if di == 0 else cum[di - 1]
            if start <= global_index < end:
                local_idx = global_index - start
                sub = datasets[di]
                image_id, _ = sub.samples[local_idx]
                return str(image_id)
        # Fallback: last dataset, last index
        image_id, _ = datasets[-1].samples[-1]
        return str(image_id)
    else:
        image_id, _ = ds.samples[global_index]
        return str(image_id)


# ------------------------
# JSON entry builder
# ------------------------
def _norm_box(x: Sequence[float], want_len: int) -> List[float]:
    if x is None:
        return []
    xs = [float(v) for v in x]
    if len(xs) != want_len:
        raise ValueError(f"Expected list length {want_len}, got {len(xs)}")
    return xs

def make_json_entry(
    *,
    height: int,
    width: int,
    image_id_stem: str,        # e.g. "019065"
    captcha_string: str,       # your decoded prediction
    annotations: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Build ONE entry matching your required schema:
    {
        "height": H,
        "width":  W,
        "image_id": "<stem>",
        "captcha_string": "<pred_text>",
        "annotations": [
            {"bbox": [x1,y1,x2,y2], "oriented_bbox": [x1,y1,...,x4,y4], "category_id": int},
            ...
        ]
    }
    """
    anns_out: List[Dict[str, Any]] = []
    for ann in (annotations or []):
        out: Dict[str, Any] = {}
        if "bbox" in ann and ann["bbox"] is not None:
            out["bbox"] = _norm_box(ann["bbox"], 4)
        if "oriented_bbox" in ann and ann["oriented_bbox"] is not None:
            out["oriented_bbox"] = _norm_box(ann["oriented_bbox"], 8)
        if "category_id" in ann and ann["category_id"] is not None:
            out["category_id"] = int(ann["category_id"])
        if out:
            anns_out.append(out)

    return {
        "height": int(height),
        "width": int(width),
        "image_id": image_id_stem,         # NOTE: stem only (no extension)
        "captcha_string": str(captcha_string),
        "annotations": anns_out,
    }

def save_entries_to_json(entries: List[Dict[str, Any]], out_path: Union[str, Path]) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=4)


# ------------------------
# Main export function
# ------------------------
@torch.no_grad()
def export_predictions_json(
    *,
    test_loader: DataLoader,
    model: torch.nn.Module,
    device: torch.device,
    out_json: Union[str, Path],
    decode_fn,                         # required: (logits, i) -> str
    detect_fn=None,                    # optional: (images_tensor) -> List[List[ann_dict]]
    max_items: Optional[int] = None,   # optional: stop early for dry runs
) -> None:
    """
    Iterate the test_loader (should use shuffle=False), run model->decode,
    (optionally) run detection to get boxes, and write a single JSON file
    in the requested format.

    - decode_fn(logits, i) -> string for sample i in the batch
    - detect_fn(images)    -> list of length N, each item is a list of {bbox, oriented_bbox, category_id}
    """
    model.eval().to(device)
    entries: List[Dict[str, Any]] = []
    ds = test_loader.dataset

    seen = 0
    global_index = 0  # counts across all batches in order

    for batch in test_loader:
        images = batch["images"].to(device)  # [N, C, H, W]
        N, _, H, W = images.shape

        # forward + decode
        logits = model(images)               # shape depends on your model
        pred_texts = [decode_fn(logits, i) for i in range(N)]

        # optional detection
        if detect_fn is not None:
            pred_anns = detect_fn(images)    # List[List[dict]], length N
            if not isinstance(pred_anns, list) or len(pred_anns) != N:
                raise ValueError("detect_fn must return a list of length N (per image), each a list of annotation dicts.")
        else:
            pred_anns = [[] for _ in range(N)]

        # build entries
        for j in range(N):
            image_id = _get_image_id_from_dataset(ds, global_index + j)
            image_id_stem = Path(image_id).stem  # "019065.png" -> "019065"

            entry = make_json_entry(
                height=int(H),
                width=int(W),
                image_id_stem=image_id_stem,
                captcha_string=pred_texts[j],
                annotations=pred_anns[j],
            )
            entries.append(entry)

        global_index += N
        seen += N
        if max_items is not None and seen >= max_items:
            break

    save_entries_to_json(entries, out_json)


# ------------------------
# Example usage (fill in your model + decoders)
# ------------------------
if __name__ == "__main__":
    # Example only — replace with your real model/loader
    # from pytorch_loader import create_dataloaders
    # _, _, test_loader = create_dataloaders(provided_root="cv_dataset", part="part2",
    #                                        dataset_source="provided", batch_size=64)
    class DummyModel(torch.nn.Module):
        def forward(self, x):  # x: [N,C,H,W]
            # produce dummy logits; replace with your real forward
            N = x.size(0)
            return torch.randn(N, 10, 36, device=x.device)  # [N, T, vocab] example

    def dummy_decode_fn(logits, i: int) -> str:
        # Replace with your CTC greedy/beam decode
        return "ABC"

    def dummy_detect_fn(images) -> List[List[Dict[str, Any]]]:
        # Return no boxes by default; or fill with your detector’s outputs
        N = images.size(0)
        return [[] for _ in range(N)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DummyModel().to(device)

    # test_loader = ...  # build with your loader code (shuffle=False recommended)
    # export_predictions_json(
    #     test_loader=test_loader,
    #     model=model,
    #     device=device,
    #     out_json="predictions.json",
    #     decode_fn=dummy_decode_fn,
    #     detect_fn=dummy_detect_fn,  # or None
    #     max_items=None,
    # )
    pass
