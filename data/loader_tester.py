# loader_tester.py — verbose tester for updated pytorch_loader API
"""
What this checks now (VERBOSE):

1) TRAIN (labeled): provided/part2 (train), synthetic/part4 (train), and their both_concat
2) VAL   (labeled): provided/part2 (val),   synthetic/part4 (val),   and their both_concat
3) TEST  (labeled): synthetic/part4 (test) ONLY   <-- (provided/part2 test moved out; no labels)
4) TEST  (unlabeled provided): provided parts 2, 3, 4 (image-only), plus their concat

For labeled loaders:
  - DataLoader builds
  - One-batch iteration (shapes/ranges)
  - Dataset size == #label rows whose image exists
  - Dataset text matches labels.json for image_id (first --max-check items)
  - Batch 'targets' == encode('texts') and lengths match

For unlabeled provided tests:
  - DataLoader builds
  - One-batch iteration (shapes/ranges)
  - Dataset size == #images on disk
  - Batch has empty labels (targets.numel()==0 and sum(target_lengths)==0)
"""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import ConcatDataset, DataLoader

from pytorch_loader import (
    load_train_loaders,
    load_val_loaders,
    load_test_loaders_labeled,              # ONLY synthetic/part4 now
    load_test_loaders_unlabeled_provided,   # provided p2/p3/p4 as image-only
)
from util import load_labels, resolve_image_path, labels_path, images_dir

# ---------- Pretty output ----------
class Color:
    G = "\033[92m"; Y = "\033[93m"; R = "\033[91m"; B = "\033[94m"; N = "\033[0m"
def tick(ok: bool, warn: bool = False) -> str:
    return f"{Color.G}✓{Color.N}" if ok else (f"{Color.Y}!{Color.N}" if warn else f"{Color.R}✘{Color.N}")

# ---------- FS helpers ----------
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif"}

def _count_valid_label_rows(root: Path, part: str, split: str) -> int:
    lp = labels_path(root, part, split)
    if not lp.exists():
        return 0
    rows = load_labels(lp)
    img_dir = images_dir(root, part, split)
    cnt = 0
    for r in rows:
        img_id = str(r.get("image_id", "")).strip()
        if not img_id:
            continue
        try:
            _ = resolve_image_path(img_dir, img_id)
            cnt += 1
        except FileNotFoundError:
            pass
    return cnt

def _count_images(root: Path, part: str, split: str) -> int:
    img_dir = images_dir(root, part, split)
    if not img_dir.exists():
        return 0
    return sum(1 for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)

def _read_label_map(root: Path, part: str, split: str) -> Dict[str, str]:
    lp = labels_path(root, part, split)
    rows = load_labels(lp) if lp.exists() else []
    m: Dict[str, str] = {}
    for r in rows:
        img_id = str(r.get("image_id", "")).strip()
        txt    = str(r.get("captcha_string", "")).strip()
        if not img_id:
            continue
        m[img_id] = txt
        stem = Path(img_id).stem
        if stem and stem not in m: m[stem] = txt
        if Path(img_id).suffix == "" and (stem + ".png") not in m: m[stem + ".png"] = txt
    return m

# ---------- DS helpers ----------
def _is_concat(ds) -> bool:
    return isinstance(ds, ConcatDataset)

def _len_dataset(ds) -> int:
    if ds is None: return 0
    if _is_concat(ds): return sum(len(x) for x in ds.datasets)
    return len(ds)

def _iter_first_k(ds, k: int):
    if not _is_concat(ds):
        for i in range(min(k, len(ds))):
            yield ds, i
        return
    remaining = k
    for sub in ds.datasets:
        n = min(remaining, len(sub))
        for i in range(n):
            yield sub, i
        remaining -= n
        if remaining <= 0:
            break

def _get_char_to_idx(ds) -> Dict[str, int]:
    base = ds.datasets[0] if _is_concat(ds) else ds
    return getattr(base, "char_to_idx", {})

# ---------- Batch checks ----------
def check_batch_shapes_and_ranges(batch: Dict[str, Any]) -> Tuple[bool, str]:
    for k in ["images", "targets", "target_lengths", "input_lengths", "texts"]:
        if k not in batch:
            return False, f"missing key '{k}'"
    imgs = batch["images"]
    if not isinstance(imgs, torch.Tensor): return False, "images is not a torch.Tensor"
    if imgs.ndim != 4: return False, f"images must be [N,C,H,W], got {tuple(imgs.shape)}"
    if imgs.shape[1] not in (1,3,4): return False, f"unexpected channels: {imgs.shape[1]}"
    mn, mx = float(imgs.min()), float(imgs.max())
    if mn < -1e-6 or mx > 1.0 + 1e-6:
        return False, f"image values out of [0,1]: min={mn:.3f}, max={mx:.3f}"
    width = imgs.shape[-1]
    expected_steps = max(1, width // 8)
    in_lens = batch["input_lengths"]
    if in_lens.dtype != torch.long: return False, "input_lengths must be LongTensor"
    if not all(int(x) == expected_steps for x in in_lens.tolist()):
        return False, f"input_lengths != width//8 (expected {expected_steps})"
    return True, "ok"

def check_batch_labels_consistency_labeled(batch: Dict[str, Any], char_to_idx: Dict[str, int]) -> Tuple[bool, str]:
    texts = batch["texts"]
    tgt = batch["targets"]
    tlen = batch["target_lengths"]
    if not isinstance(tgt, torch.Tensor) or tgt.dtype != torch.long:
        return False, "targets must be LongTensor"
    if not isinstance(tlen, torch.Tensor) or tlen.dtype != torch.long:
        return False, "target_lengths must be LongTensor"
    def enc(s: str) -> List[int]:
        return [char_to_idx[c] for c in s if c in char_to_idx]
    expected = []
    exp_lens = []
    for s in texts:
        e = enc(s)
        expected.extend(e)
        exp_lens.append(len(e))
    if sum(exp_lens) <= 0:
        return False, "no labels in batch (sum target_lengths == 0)"
    if tgt.numel() != sum(exp_lens):
        return False, f"len(targets) != sum(target_lengths) ({tgt.numel()} vs {sum(exp_lens)})"
    if tgt.numel() > 0:
        exp_tensor = torch.tensor(expected, dtype=torch.long)
        if not torch.equal(tgt.cpu(), exp_tensor):
            return False, "targets do not equal encoded(texts)"
    if tlen.tolist() != exp_lens:
        return False, f"target_lengths mismatch: {tlen.tolist()} vs {exp_lens}"
    return True, "ok"

def check_batch_labels_empty_unlabeled(batch: Dict[str, Any]) -> Tuple[bool, str]:
    tgt = batch["targets"]
    tlen = batch["target_lengths"]
    if tgt.numel() != 0:
        return False, f"expected empty targets, got {tgt.numel()}"
    if int(tlen.sum().item()) != 0:
        return False, f"expected sum(target_lengths)==0, got {int(tlen.sum().item())}"
    return True, "ok"

# ---------- Dataset-level checks ----------
def check_dataset_label_alignment_labeled(ds, split: str, max_check: int = 50) -> Tuple[bool, str]:
    for sub, i in _iter_first_k(ds, max_check if not _is_concat(ds) else max_check):
        root: Path = Path(getattr(sub, "root"))
        part: str = getattr(sub, "part")
        lbl = _read_label_map(root, part, split)
        img_dir = images_dir(root, part, split)

        image_id, text = sub.samples[i][0], sub.samples[i][1]
        try:
            _ = resolve_image_path(img_dir, image_id)
        except FileNotFoundError:
            return False, f"image not found for '{image_id}'"
        exp_text = lbl.get(image_id) or lbl.get(Path(image_id).stem)
        if exp_text is None:
            return False, f"label not found in labels.json for '{image_id}'"
        if text != exp_text:
            return False, f"text mismatch for '{image_id}': dataset='{text}' vs labels.json='{exp_text}'"
    return True, "ok"

def expected_size_labeled_for_ds(ds, split: str) -> int:
    def count_one(sub) -> int:
        root: Path = Path(getattr(sub, "root"))
        part: str = getattr(sub, "part")
        return _count_valid_label_rows(root, part, split)
    if not _is_concat(ds):
        return count_one(ds)
    return sum(count_one(s) for s in ds.datasets)

def expected_size_unlabeled_for_ds(ds, split: str) -> int:
    def count_one(sub) -> int:
        root: Path = Path(getattr(sub, "root"))
        part: str = getattr(sub, "part")
        return _count_images(root, part, split)
    if not _is_concat(ds):
        return count_one(ds)
    return sum(count_one(s) for s in ds.datasets)

# ---------- One-batch helper ----------
def try_one_batch(dl: DataLoader) -> Tuple[bool, str, Dict[str, Any]]:
    try:
        batch = next(iter(dl))
        return True, "", batch
    except Exception as e:
        return False, f"iteration failed: {e}", {}

# ---------- Size summaries (verbose like before) ----------
def _safe_len_dl(dl: Optional[DataLoader]) -> int:
    if dl is None: return 0
    ds = dl.dataset
    return _len_dataset(ds)

def print_size_summary(train_dls, val_dls, test_lab_dls, test_unlab_dls):
    print("\n=== Sizes Summary ===")
    # TRAIN
    print("[train:labeled]")
    print(f"  provided/part2/train:   {_safe_len_dl(train_dls.get('provided_p2'))}")
    print(f"  synthetic/part4/train:  {_safe_len_dl(train_dls.get('synthetic_p4'))}")
    print(f"  both_concat/train:      {_safe_len_dl(train_dls.get('both_concat'))}")
    # VAL
    print("[val:labeled]")
    print(f"  provided/part2/val:     {_safe_len_dl(val_dls.get('provided_p2'))}")
    print(f"  synthetic/part4/val:    {_safe_len_dl(val_dls.get('synthetic_p4'))}")
    print(f"  both_concat/val:        {_safe_len_dl(val_dls.get('both_concat'))}")
    # TEST labeled
    print("[test:labeled]")
    print(f"  synthetic/part4/test:   {_safe_len_dl(test_lab_dls.get('synthetic_p4'))}")
    print(f"  both_concat/test:       {_safe_len_dl(test_lab_dls.get('both_concat'))}")  # expected 0 / None
    # TEST unlabeled provided
    print("[test:unlabeled-provided]")
    print(f"  provided/part2/test:    {_safe_len_dl(test_unlab_dls.get('provided_p2'))}")
    print(f"  provided/part3/test:    {_safe_len_dl(test_unlab_dls.get('provided_p3'))}")
    print(f"  provided/part4/test:    {_safe_len_dl(test_unlab_dls.get('provided_p4'))}")
    print(f"  both_concat/test:       {_safe_len_dl(test_unlab_dls.get('both_concat'))}")
    print("======================\n")

# ---------- Section runners ----------
def run_section_labeled(title: str, dls: Dict[str, Optional[DataLoader]], names: Sequence[str], split: str, max_check: int) -> List[str]:
    print(f"\n{Color.B}=== {title} (labeled) ==={Color.N}")
    fails: List[str] = []
    header = f"{'name':<14} {'loader':<7} {'1-batch':<8} {'size_ok':<8} {'labels_ok':<10} {'batch_lbls_ok':<13} reason"
    print(header); print("-"*len(header))

    for name in names:
        dl = dls.get(name)
        if dl is None:
            print(f"{name:<14} {tick(False):<7} {tick(False):<8} {tick(False):<8} {tick(False):<10} {tick(False):<13} DataLoader is None")
            fails.append(f"{title}/{name}: DataLoader is None")
            continue

        ok_iter, why_iter, batch = try_one_batch(dl)
        if not ok_iter:
            print(f"{name:<14} {tick(True):<7} {tick(False):<8} {tick(False):<8} {tick(False):<10} {tick(False):<13} {why_iter}")
            fails.append(f"{title}/{name}: {why_iter}")
            continue

        ok_shapes, why_shapes = check_batch_shapes_and_ranges(batch)
        if not ok_shapes:
            print(f"{name:<14} {tick(True):<7} {tick(False):<8} {tick(False):<8} {tick(False):<10} {tick(False):<13} {why_shapes}")
            fails.append(f"{title}/{name}: {why_shapes}")
            continue

        ds = dl.dataset
        exp_size = expected_size_labeled_for_ds(ds, split)
        act_size = _len_dataset(ds)
        ok_size = (exp_size == act_size)

        ok_align, why_align = check_dataset_label_alignment_labeled(ds, split, max_check=max_check)

        ok_batch_lbl, why_batch_lbl = check_batch_labels_consistency_labeled(batch, _get_char_to_idx(ds))

        print(f"{name:<14} {tick(True):<7} {tick(True):<8} {tick(ok_size):<8} {tick(ok_align):<10} {tick(ok_batch_lbl):<13} " +
              ("" if (ok_size and ok_align and ok_batch_lbl) else
               f"size exp/act={exp_size}/{act_size}; " +
               ("" if ok_align else why_align) + " " +
               ("" if ok_batch_lbl else why_batch_lbl)))

        if not ok_size:      fails.append(f"{title}/{name}: size mismatch {exp_size}!={act_size}")
        if not ok_align:     fails.append(f"{title}/{name}: dataset label mismatch ({why_align})")
        if not ok_batch_lbl: fails.append(f"{title}/{name}: batch labels mismatch ({why_batch_lbl})")

    return fails

def run_section_unlabeled_provided(title: str, dls: Dict[str, Optional[DataLoader]], names: Sequence[str], split: str) -> List[str]:
    print(f"\n{Color.B}=== {title} (unlabeled provided) ==={Color.N}")
    fails: List[str] = []
    header = f"{'name':<14} {'loader':<7} {'1-batch':<8} {'size_ok':<8} {'empty_labels':<13} reason"
    print(header); print("-"*len(header))

    for name in names:
        dl = dls.get(name)
        if dl is None:
            print(f"{name:<14} {tick(False):<7} {tick(False):<8} {tick(False):<8} {tick(False):<13} DataLoader is None")
            fails.append(f"{title}/{name}: DataLoader is None")
            continue

        ok_iter, why_iter, batch = try_one_batch(dl)
        if not ok_iter:
            print(f"{name:<14} {tick(True):<7} {tick(False):<8} {tick(False):<8} {tick(False):<13} {why_iter}")
            fails.append(f"{title}/{name}: {why_iter}")
            continue

        ok_shapes, why_shapes = check_batch_shapes_and_ranges(batch)
        if not ok_shapes:
            print(f"{name:<14} {tick(True):<7} {tick(False):<8} {tick(False):<8} {tick(False):<13} {why_shapes}")
            fails.append(f"{title}/{name}: {why_shapes}")
            continue

        ds = dl.dataset
        exp_size = expected_size_unlabeled_for_ds(ds, split)
        act_size = _len_dataset(ds)
        ok_size = (exp_size == act_size)

        ok_empty, why_empty = check_batch_labels_empty_unlabeled(batch)

        print(f"{name:<14} {tick(True):<7} {tick(True):<8} {tick(ok_size):<8} {tick(ok_empty):<13} " +
              ("" if (ok_size and ok_empty) else f"size exp/act={exp_size}/{act_size}; " + ("" if ok_empty else why_empty)))

        if not ok_size:  fails.append(f"{title}/{name}: size mismatch {exp_size}!={act_size}")
        if not ok_empty: fails.append(f"{title}/{name}: labels not empty ({why_empty})")

    return fails

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(description="Verbose tester for updated pytorch_loader (train/val labeled; test labeled=synthetic; test unlabeled=provided p2/p3/p4)")
    ap.add_argument("--provided-root", type=str, default="cv_dataset")
    ap.add_argument("--synth-root",    type=str, default="data/synth_dataset")
    ap.add_argument("--batch-size",    type=int, default=2)
    ap.add_argument("--num-workers",   type=int, default=0)
    ap.add_argument("--max-check",     type=int, default=50, help="per-split dataset label alignment (first K items)")
    args = ap.parse_args()

    pr = Path(args.provided_root); sr = Path(args.synth_root)
    print(f"{Color.B}Loader Tester Report (updated, VERBOSE){Color.N}")
    print(f" provided_root = {pr.resolve()}")
    print(f" synth_root    = {sr.resolve()}")
    print(" sections      = ['train(labeled)', 'val(labeled)', 'test(labeled: synthetic p4 only)', 'test(unlabeled: provided p2/p3/p4)']\n")

    failures: List[str] = []

    # Build all loaders first
    train_dls = load_train_loaders(
        provided_root=str(pr),
        synth_root=str(sr),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=False,
    )
    val_dls = load_val_loaders(
        provided_root=str(pr),
        synth_root=str(sr),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=False,
    )
    test_lab_dls = load_test_loaders_labeled(
        provided_root=str(pr),
        synth_root=str(sr),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=False,
    )
    test_unlab_dls = load_test_loaders_unlabeled_provided(
        provided_root=str(pr),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=False,
    )

    # Print a sizes summary like the older tester
    print_size_summary(train_dls, val_dls, test_lab_dls, test_unlab_dls)

    # Run detailed checks
    failures += run_section_labeled("TRAIN", train_dls, names=("provided_p2", "synthetic_p4", "both_concat"), split="train", max_check=args.max_check)
    failures += run_section_labeled("VAL",   val_dls,   names=("provided_p2", "synthetic_p4", "both_concat"), split="val",   max_check=args.max_check)
    failures += run_section_labeled("TEST-LABELED", test_lab_dls, names=("synthetic_p4",), split="test", max_check=args.max_check)
    failures += run_section_unlabeled_provided("TEST-UNLABELED-PROVIDED", test_unlab_dls, names=("provided_p2", "provided_p3", "provided_p4", "both_concat"), split="test")

    # Summary
    print(f"\n{Color.B}=== SUMMARY ==={Color.N}")
    if failures:
        print(f"{Color.R}Failures:{Color.N}")
        for f in failures:
            print(f"  - {f}")
        import sys; sys.exit(1)
    else:
        print(f"{Color.G}All sections passed!{Color.N}")

if __name__ == "__main__":
    main()
