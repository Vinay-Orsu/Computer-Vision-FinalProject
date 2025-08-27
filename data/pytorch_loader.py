"""PyTorch DataLoader for CAPTCHA dataset"""

from pathlib import Path
from typing import List, Tuple, Dict, Any, Callable, Optional
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset
import torchvision.transforms as transforms
from PIL import Image

from util import load_labels, resolve_image_path, labels_path, images_dir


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

    def __len__(self) -> int:
        return len(self.samples)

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


def captcha_collate_fn(batch):
    """Custom collate function for CTC loss"""
    images, encoded_texts, texts = zip(*batch)

    # Stack images
    images = torch.stack(images, 0)

    # Handle variable length sequences for CTC
    target_lengths = [len(seq) for seq in encoded_texts]

    # Create flattened targets for CTC loss
    flattened_targets = []
    for seq in encoded_texts:
        flattened_targets.extend(seq)

    # Input lengths after backbone processing (W//8 due to 8x downsampling)
    input_lengths = torch.full(
        (len(images),), images.size(3) // 8, dtype=torch.long
    )

    return {
        "images": images,
        "targets": (
            torch.tensor(flattened_targets, dtype=torch.long)
            if flattened_targets
            else torch.empty(0, dtype=torch.long)
        ),
        "target_lengths": torch.tensor(target_lengths, dtype=torch.long),
        "input_lengths": input_lengths,
        "texts": texts,
    }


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
    # summary of entries per loader
    for name, loader in zip(["train", "test", "val"], [train, test, val]):
        print(f"{name.capitalize()} DataLoader:")
        print(f"  Number of batches: {len(loader)}")
        print(f"  Batch size: {loader.batch_size}")
        print(f"  Number of workers: {loader.num_workers}")

    print("DataLoaders created successfully.")
