"""PyTorch DataLoader for CAPTCHA dataset (unified, image-only fallback, caps, multi-part)

Features
- ONE unified Dataset class for both provided & synthetic roots
- Uses labels.json if present; otherwise image-only fallback (no targets)
- No transforms (PIL -> Tensor [0,1] in collate)
- Fast-prototyping caps: max_items / per-split caps
- Factories:
    - create_dataloaders(...)            # single part, choose 'provided' | 'synthetic' | 'both_concat'
    - create_dataloaders_for_parts(...)  # multi-part loader (e.g., provided parts 2/3/4 & synthetic part 4)
"""

from pathlib import Path
<<<<<<< HEAD
from typing import List, Tuple, Dict, Any, Optional, Literal, Iterable
=======
from typing import List, Tuple, Dict, Any, Callable, Optional
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset
import torchvision.transforms as transforms
from PIL import Image
>>>>>>> cdcb2f09fff292f38201e9503645dce1a67b5b83

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset

# Your util.py must define:
# - load_labels(labels_file: Path) -> List[Dict[str, Any]]
# - resolve_image_path(images_dir: Path, image_id: str) -> Path
# - labels_path(dataset_root: Path, part: str, split: str) -> Path
# - images_dir(dataset_root: Path, part: str, split: str) -> Path
from util import load_labels, resolve_image_path, labels_path, images_dir


<<<<<<< HEAD
# =========================
# Unified dataset (works for provided & synthetic)
# =========================
class CAPTCHADatasetUnified(Dataset):
    """
    Unified dataset:
      - If <root>/<part>/<split>/labels.json exists -> labeled mode
      - Else -> image-only mode (no targets; text="")

    Optional caps for quick prototyping:
      - max_items: int | None -> apply to all splits
      - max_items_per_split: {"train": X, "val": Y, "test": Z}  (overrides max_items for that split)
      - seed: for reproducible subsampling
    """

    IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}

    def __init__(
        self,
        root: str,
        part: str,
        split: str,
        vocabulary: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        max_items: Optional[int] = None,
        max_items_per_split: Optional[Dict[str, int]] = None,
        seed: int = 123,
    ):
        self.root = Path(root)
        self.part = part
        self.split = split
        self.vocabulary = vocabulary
        self.char_to_idx = {c: i for i, c in enumerate(vocabulary)}

        self._img_dir = images_dir(self.root, self.part, self.split)
        self._labels_file = labels_path(self.root, self.part, self.split)

        self.samples: List[Tuple[str, str, str]] = []  # (mode, image_id, text)
        if self._labels_file.exists():
            # Labeled mode
            rows = load_labels(self._labels_file)
            for row in rows:
                # expect fields: image_id, captcha_string
                self.samples.append(("labeled", row["image_id"], row.get("captcha_string", "")))
            print(f"[unified:labeled] Loaded {len(self.samples)} from {self.part}/{self.split} @ {self.root}")
        else:
            # Image-only mode
            if not self._img_dir.exists():
                print(f"Warning: images folder not found at {self._img_dir}")
                print(f"[unified:images-only] Found 0 images in {self.part}/{self.split} @ {self.root}")
            else:
                paths = [p for p in self._img_dir.iterdir() if p.is_file() and p.suffix.lower() in self.IMG_EXTS]
                for p in sorted(paths):
                    self.samples.append(("image_only", p.name, ""))
                print(f"[unified:images-only] Found {len(self.samples)} images in {self.part}/{self.split} @ {self.root}")

        # Apply caps (subsample deterministically)
        cap = None
        if max_items_per_split and self.split in max_items_per_split:
            cap = int(max_items_per_split[self.split])
        elif max_items is not None:
            cap = int(max_items)

        if cap is not None and cap >= 0 and len(self.samples) > cap:
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(self.samples))[:cap]
            self.samples = [self.samples[i] for i in idx]
            print(f"[unified] Capped {self.part}/{self.split} to {len(self.samples)} items")
=======
class CAPTCHADataset(Dataset):
    """Single dataset class for loading labeled CAPTCHA data from one root."""

    def __init__(
        self,
        dataset_root: str,
        part: str = "part1",
        split: str = "train",
        vocabulary: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    ):
        self.vocabulary = vocabulary
        self.char_to_idx = {char: idx for idx, char in enumerate(vocabulary)}
        self.idx_to_char = {idx: char for idx, char in enumerate(vocabulary)}

        self.dataset_root = Path(dataset_root)
        self.part = part
        self.split = split

        self.transform: Callable[[Image.Image], torch.Tensor] = (
            transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )
        )

        # Paths & loading
        self._labels_file = labels_path(
            self.dataset_root, self.part, self.split
        )
        self._images_dir = images_dir(self.dataset_root, self.part, self.split)

        if not self._labels_file.exists():
            # Defer handling to the builder; this dataset is effectively empty.
            self.samples: List[Dict[str, Any]] = []
            print(
                f"Warning: No labels file at {self._labels_file} "
                f"(skipping {self.dataset_root} -> {self.part}/{self.split})"
            )
        else:
            self.samples = load_labels(self._labels_file)

        if not self._images_dir.exists():
            print(f"Warning: No images directory found at {self._images_dir}")

        print(
            "Loaded "
            f"{len(self.samples)} samples from {self.dataset_root} "
            f"-> {part}/{split}"
        )

    def encode_text(self, text: str) -> List[int]:
        """Convert text to list of character indices."""
        return [
            self.char_to_idx[char] for char in text if char in self.char_to_idx
        ]
>>>>>>> cdcb2f09fff292f38201e9503645dce1a67b5b83

    def __len__(self) -> int:
        return len(self.samples)

<<<<<<< HEAD
    def _encode(self, text: str) -> List[int]:
        return [self.char_to_idx[c] for c in text if c in self.char_to_idx]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, List[int], str]:
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of range (size {len(self)})")
        mode, image_id, text = self.samples[idx]
        img_path = resolve_image_path(self._img_dir, image_id)
        img = Image.open(img_path).convert("RGB")
        encoded = self._encode(text) if mode == "labeled" else []
        return img, encoded, text
=======
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, List[int], str]:
        num_samples = len(self.samples)
        if idx >= num_samples:
            raise IndexError(
                f"Index {idx} out of range for dataset of size {num_samples}"
            )

        sample_data = self.samples[idx]

        # Load image
        image_path = resolve_image_path(
            self._images_dir, sample_data["image_id"]
        )
        pil_image = Image.open(image_path).convert("RGB")

        # Apply transforms
        img_tensor: torch.Tensor = self.transform(pil_image)

        # Encode target
        text: str = sample_data["captcha_string"]
        encoded_text = self.encode_text(text)

        return img_tensor, encoded_text, text
>>>>>>> cdcb2f09fff292f38201e9503645dce1a67b5b83


# =========================
# Collate (no normalization/augmentations)
# =========================
def captcha_collate_fn(batch):
    """
    Collate items for CTC-style models.
    - Converts PIL -> Tensor in [0,1]
    - Makes CHW
    - Prepares targets, target_lengths
    """
    images, encoded_texts, texts = zip(*batch)

    tensor_list = []
    for img in images:
        if isinstance(img, torch.Tensor):
            t = img.float()
            if t.max() > 1.0:
                t = t / 255.0
            if t.ndim == 3 and t.shape[0] not in (1, 3, 4):  # likely HWC
                t = t.permute(2, 0, 1)
        else:
            # writable array to avoid numpy warning
            arr = np.array(img, copy=True)
            if arr.ndim == 2:  # grayscale
                arr = arr[..., None]
            t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        tensor_list.append(t)
    images = torch.stack(tensor_list, 0)

    target_lengths = [len(seq) for seq in encoded_texts]
    flat_targets: List[int] = []
    for seq in encoded_texts:
        flat_targets.extend(seq)

    # heuristic for CNN feature time-steps: width // 8 (clamped to >=1)
    width = images.size(3)
    steps = max(1, width // 8)
    input_lengths = torch.full((len(images),), steps, dtype=torch.long)

    return {
        "images": images,
        "targets": (
            torch.tensor(flat_targets, dtype=torch.long)
            if flat_targets
            else torch.empty(0, dtype=torch.long)
        ),
        "target_lengths": torch.tensor(target_lengths, dtype=torch.long),
        "input_lengths": input_lengths,
        "texts": texts,
    }


<<<<<<< HEAD
# =========================
# Single-part factory
# =========================
def create_dataloaders(
    *,
    provided_root: str = "cv_dataset",
    synth_root: str = "data/synth_dataset",
    part: str = "part4",
    dataset_source: Literal["provided", "synthetic", "both_concat"] = "provided",
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = False,  # CPU default; set True if you run with GPU
    max_items: Optional[int] = None,
    max_items_per_split: Optional[Dict[str, int]] = None,  # e.g., {"train": 1000, "val": 200, "test": 200}
    seed: int = 123,
):
    """
    Build train/val/test DataLoaders from:
      - 'provided'   -> provided_root/<part>/train|val|test
          * labeled if labels.json exists
          * else image-only (no targets)
      - 'synthetic'  -> synth_root/<part>/train|val|test (same unified dataset)
      - 'both_concat'-> concatenates provided (+fallback) + synthetic per split

    Caps:
      - max_items applies to all splits unless overridden by max_items_per_split[split]
    """
    print(f"create_dataloaders(source={dataset_source}, part={part})")

    def build_unified(root: str, split: str) -> Optional[CAPTCHADatasetUnified]:
        ds = CAPTCHADatasetUnified(
            root=root,
            part=part,
            split=split,
            max_items=max_items,
            max_items_per_split=max_items_per_split,
            seed=seed,
        )
        return ds if len(ds) > 0 else None

    def build_split(split: str):
        ds_list = []
        if dataset_source in ("provided", "both_concat"):
            ds_p = build_unified(provided_root, split)
            if ds_p is not None:
                ds_list.append(ds_p)
        if dataset_source in ("synthetic", "both_concat"):
            ds_s = build_unified(synth_root, split)
            if ds_s is not None:
                ds_list.append(ds_s)
        if not ds_list:
            return None
        return ds_list[0] if len(ds_list) == 1 else ConcatDataset(ds_list)

    train_ds = build_split("train")
    val_ds   = build_split("val")
    test_ds  = build_split("test")

    def make_loader(ds, shuffle=False):
        if ds is None:
            return None
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=captcha_collate_fn,
            pin_memory=pin_memory,
        )

    train_loader = make_loader(train_ds, shuffle=True)
    val_loader   = make_loader(val_ds,   shuffle=False)
    test_loader  = make_loader(test_ds,  shuffle=False)

    # size reporting
    def _safe_len(ds):
        try:
            if ds is None:
                return 0
            if isinstance(ds, ConcatDataset):
                return sum(len(x) for x in ds.datasets)
            return len(ds)
        except Exception:
            return 0

    print(
        "Dataset sizes:\n"
        f"  train: {_safe_len(train_ds)}\n"
        f"  val:   {_safe_len(val_ds)}\n"
        f"  test:  {_safe_len(test_ds)}"
    )

    return train_loader, val_loader, test_loader


# =========================
# Multi-part factory (e.g., provided parts 2/3/4 and synthetic part 4)
# =========================
def _build_dataset_for_split(
    *,
    source: str,  # 'provided' | 'synthetic' | 'both_concat'
    provided_root: str,
    synth_root: str,
    part: str,
    split: str,
    max_items: Optional[int],
    max_items_per_split: Optional[Dict[str, int]],
    seed: int,
) -> Optional[Dataset]:
    def build_unified(root: str) -> Optional[CAPTCHADatasetUnified]:
        ds = CAPTCHADatasetUnified(
            root=root,
            part=part,
            split=split,
            max_items=max_items,
            max_items_per_split=max_items_per_split,
            seed=seed,
        )
        return ds if len(ds) > 0 else None

    ds_list = []
    if source in ("provided", "both_concat"):
        ds_p = build_unified(provided_root)
        if ds_p is not None:
            ds_list.append(ds_p)
    if source in ("synthetic", "both_concat"):
        ds_s = build_unified(synth_root)
        if ds_s is not None:
            ds_list.append(ds_s)
    if not ds_list:
        return None
    return ds_list[0] if len(ds_list) == 1 else ConcatDataset(ds_list)


def _make_loader(ds, *, batch_size: int, num_workers: int, pin_memory: bool, shuffle: bool):
    if ds is None:
        return None
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=captcha_collate_fn,
        pin_memory=pin_memory,
    )


def create_dataloaders_for_parts(
    *,
    provided_root: str = "cv_dataset",
    synth_root: str = "data/synth_dataset",
    provided_parts: Iterable[str] = ("part2", "part3", "part4"),
    synthetic_parts: Iterable[str] = ("part4",),
    include_both_concat: bool = True,  # concat only for overlapping parts
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = False,
    max_items: Optional[int] = None,
    max_items_per_split: Optional[Dict[str, int]] = None,
    seed: int = 123,
) -> Dict[str, Dict[str, Dict[str, Optional[DataLoader]]]]:
    """
    Build DataLoaders for multiple parts at once.

    Returns:
    {
      "provided": {
        "part2": {"train": DL|None, "val": DL|None, "test": DL|None},
        "part3": {...},
        "part4": {...},
      },
      "synthetic": {
        "part4": {...}
      },
      "both_concat": {
        "part4": {...}   # only parts present in BOTH provided_parts & synthetic_parts
      }
    }
    """
    provided_parts = [str(p) for p in provided_parts]
    synthetic_parts = [str(p) for p in synthetic_parts]
    both_parts = sorted(set(provided_parts).intersection(synthetic_parts)) if include_both_concat else []

    result: Dict[str, Dict[str, Dict[str, Optional[DataLoader]]]] = {
        "provided": {},
        "synthetic": {},
        "both_concat": {},
    }

    def build_all_for_part(part: str, source: str):
        ds_train = _build_dataset_for_split(
            source=source, provided_root=provided_root, synth_root=synth_root,
            part=part, split="train",
            max_items=max_items, max_items_per_split=max_items_per_split, seed=seed
        )
        ds_val = _build_dataset_for_split(
            source=source, provided_root=provided_root, synth_root=synth_root,
            part=part, split="val",
            max_items=max_items, max_items_per_split=max_items_per_split, seed=seed
        )
        ds_test = _build_dataset_for_split(
            source=source, provided_root=provided_root, synth_root=synth_root,
            part=part, split="test",
            max_items=max_items, max_items_per_split=max_items_per_split, seed=seed
        )
        return {
            "train": _make_loader(ds_train, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=True),
            "val":   _make_loader(ds_val,   batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False),
            "test":  _make_loader(ds_test,  batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False),
        }

    # provided parts
    for p in provided_parts:
        print(f"create_dataloaders_for_parts: building PROVIDED for {p}")
        result["provided"][p] = build_all_for_part(p, "provided")

    # synthetic parts
    for p in synthetic_parts:
        print(f"create_dataloaders_for_parts: building SYNTHETIC for {p}")
        result["synthetic"][p] = build_all_for_part(p, "synthetic")

    # both_concat parts (only overlaps)
    for p in both_parts:
        print(f"create_dataloaders_for_parts: building BOTH_CONCAT for {p}")
        result["both_concat"][p] = build_all_for_part(p, "both_concat")

    # sizes summary
    def safe_len(ds):
        try:
            if ds is None:
                return 0
            if isinstance(ds, ConcatDataset):
                return sum(len(x) for x in ds.datasets)
            return len(ds)
        except Exception:
            return 0

    print("\n=== Multi-part sizes ===")
    for mode in ("provided", "synthetic", "both_concat"):
        if not result[mode]:
            continue
        print(f"[{mode}]")
        for p, splits in result[mode].items():
            t = safe_len(getattr(splits["train"], "dataset", None)) if isinstance(splits["train"], DataLoader) else 0
            v = safe_len(getattr(splits["val"], "dataset", None)) if isinstance(splits["val"], DataLoader) else 0
            te = safe_len(getattr(splits["test"], "dataset", None)) if isinstance(splits["test"], DataLoader) else 0
            print(f"  {p}: train={t}, val={v}, test={te}")
    print("========================\n")

    return result


# =========================
# CLI quick check (optional)
# =========================
if __name__ == "__main__":
    # Example: build multi-part loaders for provided (parts 2/3/4) and synthetic (part 4)
    loaders = create_dataloaders_for_parts(
        provided_root="cv_dataset",
        synth_root="data/synth_dataset",
        provided_parts=("part2", "part3", "part4"),
        synthetic_parts=("part4",),
        include_both_concat=True,
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        # caps for fast prototyping (uncomment as needed):
        # max_items=1000,
        # max_items_per_split={"train": 1000, "val": 200, "test": 200},
        seed=123,
    )

    # Single-part example (both_concat on part4; capped to 200 items per split)
    _ = create_dataloaders(
        provided_root="cv_dataset",
        synth_root="data/synth_dataset",
        part="part4",
        dataset_source="both_concat",
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        # max_items=200,
        # max_items_per_split={"train": 200, "val": 200, "test": 200},
        seed=123,
    )
=======
def _build_split_dataset(roots: List[str], part: str, split: str) -> Dataset:
    """Build dataset by adding all sources that contain labels."""
    candidates: List[Dataset] = []
    for r in roots:
        if r is None:
            continue

        labels_file = labels_path(Path(r), part, split)
        imgs_dir = images_dir(Path(r), part, split)

        if not labels_file.exists():
            print(f"Skipping {r} -> {part}/{split}: no labels at {labels_file}")
            continue
        if not imgs_dir.exists():
            print(f"Skipping {r} -> {part}/{split}: no data at {imgs_dir}")
            continue

        ds = CAPTCHADataset(r, part=part, split=split)
        if len(ds) == 0:
            print(f"Skipping {r} -> {part}/{split}: labels file is empty.")
            continue

        candidates.append(ds)

    if len(candidates) == 0:
        # No data available for this split across all roots.
        raise FileNotFoundError(
            f"No data available for split '{split}' in part '{part}'. "
            f"Tried roots: {roots}. Ensure labels.json and images/ exist."
        )

    if len(candidates) == 1:
        return candidates[0]

    return ConcatDataset(candidates)


def create_dataloaders(
    *,
    part: str = "part4",
    batch_size: int = 256,
    num_workers: int = 4,
    provided_root: Optional[str] = None,
    synth_root: Optional[str] = None,
    max_samples: Optional[int] = None
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create DataLoaders by mixing any available data from the given roots.

    Args:
        part: Which part (part1, part2, part3, part4)
        batch_size: Batch size for training
        num_workers: Number of worker processes
        provided_root: Path to provided data directory (optional)
        synth_root: Path to synthetic data directory (optional)
        max_samples: If set, cap each split to this

    Returns:
        train_loader, test_loader, val_loader
    """
    print(f"Creating DataLoaders for {part}")

    roots: List[str] = [r for r in [provided_root, synth_root] if r]
    if not roots:
        raise ValueError("create_dataloaders requires at least one root.")

    # Build datasets per split (concatenate sources that exist)
    train_data = _build_split_dataset(roots, part=part, split="train")
    val_data = _build_split_dataset(roots, part=part, split="val")
    test_data = _build_split_dataset(roots, part=part, split="test")

    # Optionally cap dataset sizes for quick experiments/debugging
    if isinstance(max_samples, int) and max_samples > 0:
        def cap(ds):
            n = min(max_samples, len(ds))
            return Subset(ds, range(n))

        train_data = cap(train_data)
        val_data = cap(val_data)
        test_data = cap(test_data)

    # DataLoaders
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,  # shuffle across concatenated sources
        num_workers=num_workers,
        collate_fn=captcha_collate_fn,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=captcha_collate_fn,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=captcha_collate_fn,
        pin_memory=True,
    )

    return train_loader, test_loader, val_loader


if __name__ == "__main__":
    train, test, val = create_dataloaders(
        provided_root="./data/cv_dataset",
        synth_root="./data/synth_dataset",
        part="part4",
        batch_size=256,
        num_workers=4,
        max_samples=2
    )

    print("DataLoaders created successfully.")
>>>>>>> cdcb2f09fff292f38201e9503645dce1a67b5b83
