# pytorch_loader.py
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, Literal, Iterable, Union

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset

# util.py must define:
#   load_labels(Path) -> List[Dict[str, Any]]
#   resolve_image_path(images_dir: Path, image_id: str) -> Path
#   labels_path(root: Path, part: str, split: str) -> Path
#   images_dir(root: Path, part: str, split: str) -> Path
from util import load_labels, resolve_image_path, labels_path, images_dir


# =========================
# Labeled-only dataset (train/val/test where labels.json exists)
# =========================
class CAPTCHADatasetLabeled(Dataset):
    def __init__(
        self,
        root: str,
        part: str,
        split: str,
        vocabulary: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        max_items: Optional[int] = None,
        max_items_per_split: Optional[Dict[str, int]] = None,
        seed: int = 123,
        strict_missing: bool = True,
        drop_missing_images: bool = True,
    ):
        self.root = Path(root)
        self.part = part
        self.split = split
        self.vocabulary = vocabulary
        self.char_to_idx = {c: i for i, c in enumerate(vocabulary)}

        self._img_dir = images_dir(self.root, self.part, self.split)
        self._labels_file = labels_path(self.root, self.part, self.split)

        if not self._labels_file.exists():
            msg = f"[labeled-only] Missing labels.json at {self._labels_file}"
            if strict_missing:
                raise FileNotFoundError(msg)
            else:
                print("Warning:", msg)

        rows = load_labels(self._labels_file) if self._labels_file.exists() else []
        samples: List[Tuple[str, str]] = []  # (image_id, text)

        for row in rows:
            image_id = str(row.get("image_id", "")).strip()
            text     = str(row.get("captcha_string", "")).strip()
            if not image_id:
                continue
            try:
                _ = resolve_image_path(self._img_dir, image_id)
                samples.append((image_id, text))
            except FileNotFoundError:
                if drop_missing_images:
                    continue
                else:
                    raise

        cap = None
        if max_items_per_split and self.split in max_items_per_split:
            cap = int(max_items_per_split[self.split])
        elif max_items is not None:
            cap = int(max_items)
        if cap is not None and cap >= 0 and len(samples) > cap:
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(samples))[:cap]
            samples = [samples[i] for i in idx]
            print(f"[labeled-only] Capped {self.part}/{self.split} to {len(samples)} items")

        self.samples = samples
        print(f"[labeled-only] Loaded {len(self.samples)} labeled samples from {self.root}/{self.part}/{self.split}")

    def __len__(self) -> int:
        return len(self.samples)

    def _encode(self, text: str) -> List[int]:
        return [self.char_to_idx[c] for c in text if c in self.char_to_idx]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, List[int], str]:
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of range (size {len(self)})")
        image_id, text = self.samples[idx]
        img_path = resolve_image_path(self._img_dir, image_id)
        img = Image.open(img_path).convert("RGB")
        encoded = self._encode(text)
        return img, encoded, text


# =========================
# Test dataset (labeled if labels.json exists; else image-only)
#  -> used for provided parts (2/3/4) where tests may be unlabeled, and also fine for labeled tests
# =========================
class CAPTCHADatasetTest(Dataset):
    IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif"}

    def __init__(
        self,
        root: str,
        part: str,
        vocabulary: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        max_items: Optional[int] = None,
        seed: int = 123,
    ):
        self.root = Path(root)
        self.part = part
        self.split = "test"
        self.vocabulary = vocabulary
        self.char_to_idx = {c: i for i, c in enumerate(vocabulary)}

        self._img_dir = images_dir(self.root, self.part, self.split)
        self._labels_file = labels_path(self.root, self.part, self.split)

        self.samples: List[Tuple[str, str, str]] = []  # (mode, image_id, text)

        if self._labels_file.exists():
            rows = load_labels(self._labels_file)
            for row in rows:
                img_id = str(row.get("image_id", "")).strip()
                text   = str(row.get("captcha_string", "")).strip()
                if not img_id:
                    continue
                try:
                    _ = resolve_image_path(self._img_dir, img_id)
                    self.samples.append(("labeled", img_id, text))
                except FileNotFoundError:
                    continue
            print(f"[test:labeled] {self.root}/{self.part}/test -> {len(self.samples)} samples")
        else:
            if not self._img_dir.exists():
                print(f"Warning: images folder not found: {self._img_dir}")
            else:
                paths = [p for p in self._img_dir.iterdir() if p.is_file() and p.suffix.lower() in self.IMG_EXTS]
                for p in sorted(paths):
                    self.samples.append(("image_only", p.name, ""))
            print(f"[test:images-only] {self.root}/{self.part}/test -> {len(self.samples)} images")

        if max_items is not None and len(self.samples) > max_items:
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(self.samples))[:max_items]
            self.samples = [self.samples[i] for i in idx]
            print(f"[test] capped {self.part}/test to {len(self.samples)} items")

    def __len__(self) -> int:
        return len(self.samples)

    def _encode(self, text: str) -> List[int]:
        return [self.char_to_idx[c] for c in text if c in self.char_to_idx]

    def __getitem__(self, idx: int):
        mode, image_id, text = self.samples[idx]
        img_path = resolve_image_path(self._img_dir, image_id)
        img = Image.open(img_path).convert("RGB")
        encoded = self._encode(text) if mode == "labeled" else []
        return img, encoded, text


# =========================
# Collate (no transforms)
# =========================
def captcha_collate_fn(batch):
    images, encoded_texts, texts = zip(*batch)

    tensor_list = []
    for img in images:
        if isinstance(img, torch.Tensor):
            t = img.float()
            if t.max() > 1.0:
                t = t / 255.0
            if t.ndim == 3 and t.shape[0] not in (1, 3, 4):
                t = t.permute(2, 0, 1)
        else:
            arr = np.array(img, copy=True)
            if arr.ndim == 2:
                arr = arr[..., None]
            t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        tensor_list.append(t)
    images = torch.stack(tensor_list, 0)

    target_lengths = [len(seq) for seq in encoded_texts]
    flat_targets: List[int] = []
    for seq in encoded_texts:
        flat_targets.extend(seq)

    width = images.size(3)
    steps = max(1, width // 8)
    input_lengths = torch.full((len(images),), steps, dtype=torch.long)

    return {
        "images": images,
        "targets": (
            torch.tensor(flattened := flat_targets, dtype=torch.long)
            if flat_targets else torch.empty(0, dtype=torch.long)
        ),
        "target_lengths": torch.tensor(target_lengths, dtype=torch.long),
        "input_lengths": input_lengths,
        "texts": texts,
    }


# =========================
# Internal helpers
# =========================
def _make_loader(ds, *, batch_size: int, num_workers: int, pin_memory: bool, shuffle: bool):
    if ds is None or len(ds) == 0:
        return None
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=captcha_collate_fn,
        pin_memory=pin_memory,
    )

def _safe_len(ds):
    try:
        if ds is None:
            return 0
        if isinstance(ds, ConcatDataset):
            return sum(len(x) for x in ds.datasets)
        return len(ds)
    except Exception:
        return 0


# =========================
# 1) TRAIN: provided part2 (train) + synthetic part4 (train)
# =========================
def load_train_loaders(
    *,
    provided_root: str = "cv_dataset",
    synth_root: str = "data/synth_dataset",
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = False,
    max_items: Optional[int] = None,
    max_items_per_split: Optional[Dict[str, int]] = None,
    seed: int = 123,
) -> Dict[str, Optional[DataLoader]]:
    """Returns separate train loaders and a concatenated one (if both exist)."""
    p2_train = CAPTCHADatasetLabeled(
        root=provided_root, part="part2", split="train",
        max_items=max_items, max_items_per_split=max_items_per_split,
        seed=seed, strict_missing=True,
    )
    s4_train = CAPTCHADatasetLabeled(
        root=synth_root, part="part4", split="train",
        max_items=max_items, max_items_per_split=max_items_per_split,
        seed=seed, strict_missing=True,
    )
    dl_p2 = _make_loader(p2_train, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=True)
    dl_s4 = _make_loader(s4_train, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=True)

    both = None
    if dl_p2 is not None and dl_s4 is not None:
        both_ds = ConcatDataset([p2_train, s4_train])
        both = _make_loader(both_ds, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=True)

    print(f"[train] provided/part2/train={_safe_len(p2_train)}  synthetic/part4/train={_safe_len(s4_train)}  both={_safe_len(both.dataset) if both else 0}")
    return {"provided_p2": dl_p2, "synthetic_p4": dl_s4, "both_concat": both}


# =========================
# 2) VAL: provided part2 (val) + synthetic part4 (val)
# =========================
def load_val_loaders(
    *,
    provided_root: str = "cv_dataset",
    synth_root: str = "data/synth_dataset",
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = False,
    max_items: Optional[int] = None,
    max_items_per_split: Optional[Dict[str, int]] = None,
    seed: int = 123,
) -> Dict[str, Optional[DataLoader]]:
    p2_val = CAPTCHADatasetLabeled(
        root=provided_root, part="part2", split="val",
        max_items=max_items, max_items_per_split=max_items_per_split,
        seed=seed, strict_missing=True,
    )
    s4_val = CAPTCHADatasetLabeled(
        root=synth_root, part="part4", split="val",
        max_items=max_items, max_items_per_split=max_items_per_split,
        seed=seed, strict_missing=True,
    )
    dl_p2 = _make_loader(p2_val, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False)
    dl_s4 = _make_loader(s4_val, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False)

    both = None
    if dl_p2 is not None and dl_s4 is not None:
        both_ds = ConcatDataset([p2_val, s4_val])
        both = _make_loader(both_ds, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False)

    print(f"[val] provided/part2/val={_safe_len(p2_val)}  synthetic/part4/val={_safe_len(s4_val)}  both={_safe_len(both.dataset) if both else 0}")
    return {"provided_p2": dl_p2, "synthetic_p4": dl_s4, "both_concat": both}


# =========================
# 3) TEST (labeled): ONLY synthetic part4 (test)
#    (provided/part2 test has NO labels → moved to unlabeled function below)
# =========================
def load_test_loaders_labeled(
    *,
    provided_root: str = "cv_dataset",   # kept for signature consistency
    synth_root: str = "data/synth_dataset",
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = False,
    max_items: Optional[int] = None,
    max_items_per_split: Optional[Dict[str, int]] = None,
    seed: int = 123,
) -> Dict[str, Optional[DataLoader]]:
    s4_test = CAPTCHADatasetLabeled(
        root=synth_root, part="part4", split="test",
        max_items=max_items, max_items_per_split=max_items_per_split,
        seed=seed, strict_missing=True,
    )
    dl_s4 = _make_loader(s4_test, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False)

    print(f"[test:labeled] synthetic/part4/test={_safe_len(s4_test)}")
    # For backward-compatibility you can keep 'provided_p2': None as a key if you want:
    return {"synthetic_p4": dl_s4, "both_concat": None}


# =========================
# 4) TEST (unlabeled provided): provided parts 2, 3 & 4 (image-only if no labels)
# =========================
def load_test_loaders_unlabeled_provided(
    *,
    provided_root: str = "cv_dataset",
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = False,
    max_items: Optional[int] = None,
    seed: int = 123,
) -> Dict[str, Optional[DataLoader]]:
    p2_test = CAPTCHADatasetTest(root=provided_root, part="part2", max_items=max_items, seed=seed)
    p3_test = CAPTCHADatasetTest(root=provided_root, part="part3", max_items=max_items, seed=seed)
    p4_test = CAPTCHADatasetTest(root=provided_root, part="part4", max_items=max_items, seed=seed)

    dl_p2 = _make_loader(p2_test, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False)
    dl_p3 = _make_loader(p3_test, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False)
    dl_p4 = _make_loader(p4_test, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False)

    both = None
    ds_list = [ds for ds in (p2_test, p3_test, p4_test) if len(ds) > 0]
    if ds_list:
        both_ds = ConcatDataset(ds_list)
        both = _make_loader(both_ds, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False)

    print(
        f"[test:provided-unlabeled] part2/test={_safe_len(p2_test)}  "
        f"part3/test={_safe_len(p3_test)}  part4/test={_safe_len(p4_test)}  "
        f"both={_safe_len(both.dataset) if both else 0}"
    )
    return {"provided_p2": dl_p2, "provided_p3": dl_p3, "provided_p4": dl_p4, "both_concat": both}


# =========================
# (optional) quick CLI smoke-test
# =========================
if __name__ == "__main__":
    # Train loaders
    train = load_train_loaders(provided_root="cv_dataset", synth_root="data/synth_dataset", batch_size=2)
    # Val loaders
    val = load_val_loaders(provided_root="cv_dataset", synth_root="data/synth_dataset", batch_size=2)
    # Labeled test (now ONLY synthetic part4)
    test_lab = load_test_loaders_labeled(provided_root="cv_dataset", synth_root="data/synth_dataset", batch_size=2)
    # Unlabeled provided test (now parts 2, 3 & 4)
    test_unlab = load_test_loaders_unlabeled_provided(provided_root="cv_dataset", batch_size=2)
