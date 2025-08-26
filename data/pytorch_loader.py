"""PyTorch DataLoader for CAPTCHA dataset"""

from pathlib import Path
from typing import List, Tuple, Dict, Any
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image

from util import load_labels, resolve_image_path, labels_path, images_dir


class CAPTCHADataset(Dataset):
    """Base CAPTCHA Dataset class for loading existing data"""

    def __init__(
        self, vocabulary: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    ):
        self.vocabulary = vocabulary
        self.char_to_idx = {char: idx for idx, char in enumerate(vocabulary)}
        self.idx_to_char = {idx: char for idx, char in enumerate(vocabulary)}

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    def encode_text(self, text: str) -> List[int]:
        """Convert text to list of character indices"""
        return [
            self.char_to_idx[char] for char in text if char in self.char_to_idx
        ]

    def __len__(self) -> int:
        """Length is undefined for the base dataset; use a subclass."""
        raise NotImplementedError("CAPTCHADataset is an abstract base-")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, List[int], str]:
        """Item retrieval is undefined for the base dataset; use a subclass."""
        raise NotImplementedError("CAPTCHADataset is an abstract base.")


class ProvidedCAPTCHADataset(CAPTCHADataset):
    """Dataset for loading existing CAPTCHA data from generator output"""

    def __init__(
        self,
        dataset_root: str,
        part: str = "part1",  # part1, part2, part3, part4
        split: str = "train",
    ):  # train, val, test

        super().__init__()
        self.dataset_root = Path(dataset_root)
        self.part = part
        self.split = split

        # Load all samples from labels.json
        self.samples = self._load_all_samples()
        print(f"Loaded {len(self.samples)} samples from {part}/{split}")

    def _load_all_samples(self) -> List[Dict[str, Any]]:
        """Load all samples from the labels.json file"""
        labels_file = labels_path(self.dataset_root, self.part, self.split)

        if not labels_file.exists():
            print(f"Warning: No labels file found at {labels_file}")
            return []

        return load_labels(labels_file)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, List[int], str]:
        num_samples = len(self.samples)
        if idx >= num_samples:
            raise IndexError(
                f"Index {idx} out of range for dataset of size {num_samples}"
            )

        sample_data = self.samples[idx]

        # Get image path and load image
        images_dir_path = images_dir(self.dataset_root, self.part, self.split)
        image_path = resolve_image_path(
            images_dir_path, sample_data["image_id"]
        )
        image = Image.open(image_path).convert("RGB")

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        # Get text and encode it
        text = sample_data["captcha_string"]
        encoded_text = self.encode_text(text)

        return image, encoded_text, text


class SyntheticCAPTCHADataset(CAPTCHADataset):
    """Dataset for loading pre-generated synthetic CAPTCHA data"""

    def __init__(
        self, dataset_root: str, part: str = "part1", split: str = "train"
    ):

        super().__init__()
        self.dataset_root = Path(dataset_root)
        self.part = part
        self.split = split

        # Load all synthetic samples
        self.samples = self._load_all_samples()
        print(
            f"Loaded {len(self.samples)} synthetic samples from {part}/{split}"
        )

    def _load_all_samples(self) -> List[Dict[str, Any]]:
        """Load synthetic data (same format as provided data)"""
        labels_file = labels_path(self.dataset_root, self.part, self.split)

        if not labels_file.exists():
            print(f"Warning: No synthetic labels file found at {labels_file}")
            return []

        return load_labels(labels_file)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, List[int], str]:
        sample_data = self.samples[idx]

        # Load synthetic image
        images_dir_path = images_dir(self.dataset_root, self.part, self.split)
        image_path = resolve_image_path(
            images_dir_path, sample_data["image_id"]
        )
        image = Image.open(image_path).convert("RGB")

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        # Get text and encode
        text = sample_data["captcha_string"]
        encoded_text = self.encode_text(text)

        return image, encoded_text, text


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


def create_dataloaders(
    dataset_root: str = "./data/synth_dataset",
    part: str = "part1",
    batch_size: int = 256,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    """
    Create DataLoaders for existing synthetic and provided data

    Args:
        dataset_root: Path to data directory
        part: Which part (part1, part2, part3, part4)
        batch_size: Batch size for training
        num_workers: Number of worker processes

    Returns:
        synthetic_train_loader, provided_train_loader, val_loader, test_loader
    """

    print(f"Creating DataLoaders for {part}")

    # Synthetic data loaders (if available)
    synthetic_train_dataset = SyntheticCAPTCHADataset(
        dataset_root, part, "train"
    )

    # Provided data loaders
    provided_train_dataset = ProvidedCAPTCHADataset(dataset_root, part, "train")
    val_dataset = ProvidedCAPTCHADataset(dataset_root, part, "val")
    test_dataset = ProvidedCAPTCHADataset(dataset_root, part, "test")

    # Create DataLoaders
    synthetic_train_loader = (
        DataLoader(
            synthetic_train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=captcha_collate_fn,
            pin_memory=True,
        )
        if len(synthetic_train_dataset) > 0
        else None
    )

    provided_train_loader = (
        DataLoader(
            provided_train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=captcha_collate_fn,
            pin_memory=True,
        )
        if len(provided_train_dataset) > 0
        else None
    )

    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=captcha_collate_fn,
            pin_memory=True,
        )
        if len(val_dataset) > 0
        else None
    )

    test_loader = (
        DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=captcha_collate_fn,
            pin_memory=True,
        )
        if len(test_dataset) > 0
        else None
    )

    # Print summary
    print("DataLoader Summary:")
    if synthetic_train_loader:
        print(f"  - Synthetic train: {len(synthetic_train_dataset)} samples")
    if provided_train_loader:
        print(f"  - Provided train: {len(provided_train_dataset)} samples")
    if val_loader:
        print(f"  - Validation: {len(val_dataset)} samples")
    if test_loader:
        print(f"  - Test: {len(test_dataset)} samples")

    return (
        synthetic_train_loader,
        provided_train_loader,
        val_loader,
        test_loader,
    )
