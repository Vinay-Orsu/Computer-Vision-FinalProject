# loader_tester.py
"""
Report for multi-part loading.

- Provided parts: 2, 3, 4   (image-only fallback if labels are missing)
- Synthetic parts: 4
- Both-concat: intersection (here: part4)

It builds loaders via create_dataloaders_for_parts, pulls one batch per split
(where data is expected), and prints a clear pass/fail report.
"""

import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple

import torch
from pytorch_loader import create_dataloaders_for_parts

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}

# ----- pretty output -----
class Color:
    G = "\033[92m"  # green
    Y = "\033[93m"  # yellow
    R = "\033[91m"  # red
    B = "\033[94m"  # blue
    N = "\033[0m"   # reset

def tick(ok: bool, warn: bool = False) -> str:
    if ok:
        return f"{Color.G}✓{Color.N}"
    if warn:
        return f"{Color.Y}!{Color.N}"
    return f"{Color.R}✘{Color.N}"

# ----- filesystem expectations -----
def labels_path(root: Path, part: str, split: str) -> Path:
    return root / part / split / "labels.json"

def images_dir(root: Path, part: str, split: str) -> Path:
    return root / part / split / "images"

def has_labels(root: Path, part: str, split: str) -> bool:
    return labels_path(root, part, split).exists()

def has_images(root: Path, part: str, split: str) -> bool:
    d = images_dir(root, part, split)
    return d.exists() and any(p.is_file() and p.suffix.lower() in IMG_EXTS for p in d.iterdir())

def expected_for_mode(mode: str, provided_root: Path, synth_root: Path, part: str, split: str) -> bool:
    """
    What *should* exist for this split, based on folders:
      - provided: expect data if labels.json exists OR images exist (image-only fallback)
      - synthetic: expect data only if labels.json exists
      - both_concat: expect data if EITHER side has data
    """
    prov_has = has_labels(provided_root, part, split) or has_images(provided_root, part, split)
    synth_has = has_labels(synth_root, part, split)
    if mode == "provided":
        return prov_has
    if mode == "synthetic":
        return synth_has
    return prov_has or synth_has  # both_concat

# ----- batch validation -----
def check_batch(batch: Dict[str, Any]) -> Tuple[bool, str]:
    # required keys
    for k in ["images", "targets", "target_lengths", "input_lengths", "texts"]:
        if k not in batch:
            return False, f"missing key '{k}'"

    imgs = batch["images"]
    if not isinstance(imgs, torch.Tensor):
        return False, "images is not a torch.Tensor"
    if imgs.ndim != 4:
        return False, f"images must be [N,C,H,W], got {tuple(imgs.shape)}"
    if imgs.shape[1] not in (1, 3, 4):
        return False, f"unexpected channel count: {imgs.shape[1]}"

    # value range: no transforms → [0,1]
    mn, mx = float(imgs.min()), float(imgs.max())
    if mn < -1e-6 or mx > 1.0 + 1e-6:
        return False, f"image values out of [0,1] (min={mn:.3f}, max={mx:.3f})"

    # input_lengths should be width // 8 (clamped to >=1 in collate)
    width = imgs.shape[-1]
    expected_steps = max(1, width // 8)
    in_lens = batch["input_lengths"]
    if in_lens.dtype != torch.long:
        return False, "input_lengths must be torch.long"
    if not all(int(x) == expected_steps for x in in_lens.tolist()):
        return False, f"input_lengths != width//8 (expected {expected_steps}, got {in_lens.tolist()[:5]}...)"

    return True, "ok"

def try_one_batch(dl) -> Tuple[bool, str]:
    try:
        batch = next(iter(dl))
    except Exception as e:
        return False, f"iteration failed: {e}"
    ok, why = check_batch(batch)
    return ok, ("" if ok else why)

# ----- main report -----
def main():
    ap = argparse.ArgumentParser(description="Multi-part loader tester")
    ap.add_argument("--provided-root", default="cv_dataset", type=str)
    ap.add_argument("--synth-root", default="data/synth_dataset", type=str)
    ap.add_argument("--provided-parts", nargs="*", default=["part2", "part3", "part4"])
    ap.add_argument("--synthetic-parts", nargs="*", default=["part4"])
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    pr = Path(args.provided_root)
    sr = Path(args.synth_root)

    print(f"{Color.B}Loader Tester Report (multi-part){Color.N}")
    print(f" provided_root  = {pr.resolve()}")
    print(f" synth_root     = {sr.resolve()}")
    print(f" provided_parts = {args.provided_parts}")
    print(f" synthetic_parts= {args.synthetic_parts}\n")

    loaders = create_dataloaders_for_parts(
        provided_root=str(pr),
        synth_root=str(sr),
        provided_parts=args.provided_parts,
        synthetic_parts=args.synthetic_parts,
        include_both_concat=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=False,  # CPU-friendly
    )

    modes = ["provided", "synthetic", "both_concat"]
    splits = ["train", "val", "test"]

    # Per-mode report
    for mode in modes:
        if not loaders.get(mode):
            continue
        print(f"\n{Color.B}=== MODE: {mode} ==={Color.N}")
        for part, part_splits in loaders[mode].items():
            header = f"{part:<8} {'split':<6} {'expected':<9} {'loader':<7} {'1-batch':<8} reason"
            print(header)
            print("-" * len(header))
            for split in splits:
                dl = part_splits.get(split)
                exp = expected_for_mode(mode, pr, sr, part, split)
                if not exp:
                    # we didn't expect data on disk for this split
                    print(f"{'':<8} {split:<6} {tick(False, warn=True):<9} {tick(dl is not None):<7} {tick(False):<8} N/A")
                    continue
                if dl is None:
                    print(f"{'':<8} {split:<6} {tick(True):<9} {tick(False):<7} {tick(False):<8} DataLoader is None")
                    continue
                ok, why = try_one_batch(dl)
                print(f"{'':<8} {split:<6} {tick(True):<9} {tick(True):<7} {tick(ok):<8} {why}")

    # Summary
    total_expected = total_dl = total_iter = 0
    failures: List[str] = []

    for mode in modes:
        for part, part_splits in loaders.get(mode, {}).items():
            for split in splits:
                exp = expected_for_mode(mode, pr, sr, part, split)
                if not exp:
                    continue
                total_expected += 1
                dl = part_splits.get(split)
                if dl is None:
                    failures.append(f"{mode}/{part}/{split}: expected data but DataLoader is None")
                    continue
                total_dl += 1
                ok, why = try_one_batch(dl)
                if not ok:
                    failures.append(f"{mode}/{part}/{split}: batch invalid ({why})")
                else:
                    total_iter += 1

    print(f"\n{Color.B}=== SUMMARY ==={Color.N}")
    print(f" splits with data expected:  {total_expected}")
    print(f" loaders successfully built: {total_dl}/{total_expected} {tick(total_dl == total_expected)}")
    print(f" 1-batch iterations passed:  {total_iter}/{total_expected} {tick(total_iter == total_expected)}")

    if failures:
        print(f"\n{Color.R}Failures:{Color.N}")
        for f in failures:
            print(f"  - {f}")

    # exit non-zero if any expected split failed (useful in CI)
    import sys
    if failures:
        sys.exit(1)

if __name__ == "__main__":
    main()
