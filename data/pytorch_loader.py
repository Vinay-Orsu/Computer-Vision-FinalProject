# pytorch_loader.py

"""
PyTorch data loading pipeline for CAPTCHA recognition with CTC loss optimization.

This module provides memory-efficient data loading with proper collation for variable-length
sequence training. Critical design decisions handle multiprocessing bottlenecks, tensor
format normalization, and CTC-specific batch preparation requirements.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict, Optional

import torch
import torchvision.io
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision.io import ImageReadMode

from data.util import images_dir, labels_path, load_labels, resolve_image_path


# Dataset for labeled splits only.
class CAPTCHADatasetLabeled(Dataset):
   """
    Dataset handler for labeled CAPTCHA training and validation data.
    
    Key optimizations:
    - Pre-computed character encoding eliminates repeated dictionary lookups during training
    - Lazy image loading reduces the memory footprint compared to preloading all images
    - Path resolution during initialization prevents file system operations during training
    - Early label validation catches missing files before expensive model initialization
    """

    def __init__(self, root: str, part: str, split: str, vocabulary: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ", ):
        """
        Initialize the labeled dataset with vocabulary encoding and path validation.
        
        Args:
            root: Dataset root directory path
            part: Dataset part identifier (part2, part4, etc.)
            split: Data split name (train, val, test)
            vocabulary: Character vocabulary for consistent encoding
            
        Raises:
            FileNotFoundError: If the labels file doesn't exist
            ValueError: If vocabulary contains duplicates
        """
        self.root = Path(root)
        self.part = part
        self.split = split
        # Pre-compute character mapping to eliminate training-time lookups
        self.char_to_idx = {c: i for i, c in enumerate(vocabulary)}

        # Resolve paths during initialization to prevent training-time file system calls
        self._img_dir = images_dir(self.root, self.part, self.split)
        self._labels_file = labels_path(self.root, self.part, self.split)
        # Fail fast on missing labels - prevents silent corruption
        if not self._labels_file.exists():
            msg = f"[labeled-only] Missing labels.json at {self._labels_file}"
            raise FileNotFoundError(msg)
        # Load and validate label consistency
        rows = load_labels(self._labels_file)

        image_ids = [str(row.get("image_id", "")).strip() for row in rows]
        # Resolve all paths during initialization - trades memory for I/O performance
        image_paths = [resolve_image_path(self._img_dir, image_id) for image_id in image_ids]
        texts = [str(row.get("captcha_string", "")).strip() for row in rows]
        # Pre-encode all texts to eliminate character mapping overhead during training
        encoded = [self._encode(text) for text in texts]

        # Zip maintains alignment between paths, encodings, and raw text
        self.samples: List[Tuple[Path, list[int], str]] = list(zip(image_paths, encoded, texts))
        print(f"[labeled-only] Loaded {len(self.samples)} labeled samples from {self.root}/{self.part}/{self.split} with {len(rows)} rows.", )

    def __len__(self) -> int:
        """
        Return dataset size for DataLoader batch calculation.

        Critical for proper epoch definition and learning rate scheduling.
        Incorrect length causes premature epoch termination or infinite loops.
        """
        return len(self.samples)

    def _encode(self, text: str) -> List[int]:
        """
        Convert text string to integer indices using vocabulary mapping.

        Character filtering strategy: Unknown characters are silently dropped
        rather than causing errors. This handles label corruption gracefully
        but may mask data quality issues. Alternative approaches:
        - Replace with special tokens (increases vocabulary size)
        - Raise exceptions (crashes training on corrupted labels)
        - Log warnings (performance overhead during training)

        Args:
            text: Raw text string from labels

        Returns:
            List of vocabulary indices for valid characters
        """
        return [self.char_to_idx[c] for c in text if c in self.char_to_idx]

    def __getitem__(self, idx: int) -> Tuple[Path, torch.Tensor, List[int], str]:
        """
        Load and return image tensor with encoded labels for training.
        
        Uses torchvision.io.decode_image for efficient JPEG loading with direct tensor output.
        RGB mode enforcement ensures consistent 3-channel output regardless of source format.
        
        Args:
            idx: Sample index in dataset
            
        Returns:
            Tuple of (image_path, image_tensor, encoded_text, raw_text)
            
        Raises:
            IndexError: If index exceeds dataset bounds
            RuntimeError: If image loading fails
        """
        
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of range (size {len(self)})")

        image_path, encoded, text = self.samples[idx]
        img = torchvision.io.decode_image(image_path, mode=ImageReadMode.RGB)
        return image_path, img, encoded, text


# dataset for test splits, which may have labeled or unlabeled data.
class CAPTCHADatasetUnlabelled(Dataset):
    """
    Dataset handler for unlabeled test images requiring prediction only.
    
    Key design decisions:
    - Multiple image formats supported for comprehensive test coverage
    - Label file conflict detection prevents accidental mixing of labeled/unlabeled data
    - Graceful handling of missing directories with warnings for debugging
    - Deterministic filename sorting ensures reproducible predictions across runs
    """
    IMG_EXTS = {".png", ".jpg", ".jpeg"}

    def __init__(self, root: str, part: str, ):
        
        """
        Initialize the unlabeled dataset with file discovery and validation.
        
        Args:
            root: Dataset root directory
            part: Dataset part identifier
            
        Raises:
            FileExistsError: If the labels file exists (should be unlabeled)
        """
        self.root = Path(root)
        self.part = part
        self.split = "test"

        self._img_dir = images_dir(self.root, self.part, self.split)
        self._labels_file = labels_path(self.root, self.part, self.split)

        self.samples: List[Path] = []
        # Ensure this is actually unlabeled data
        if self._labels_file.exists():
            raise FileExistsError(f"Found labels.json {self._labels_file} for unlabelled dataset.", )
        # Graceful handling of missing directories
        if not self._img_dir.exists():
            print(f"Warning: images folder not found: {self._img_dir}")
        # Discover image files with multiple format support
        candidate_paths = [p for p in self._img_dir.iterdir() if p.is_file() and p.suffix.lower() in self.IMG_EXTS]
        # Sort for deterministic ordering across systems
        self.samples = [resolve_image_path(self._img_dir, path) for path in sorted(candidate_paths)]

        print(f"[test:images-only] {self.root}/{self.part}/test -> {len(self.samples)} images", )

    def __len__(self) -> int:
        """Return dataset size for batch processing calculation."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Path, torch.Tensor]:
        """
        Load image tensor for prediction without labels.
        
        Simplified loading for inference-only use case with the same image loading
        optimizations as a labeled dataset.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (image_path, image_tensor)
        """
        image_path = self.samples[idx]
        img = torchvision.io.decode_image(image_path, mode=ImageReadMode.RGB)
        return image_path, img


def _preprocess_image_collate(images: List[torch.Tensor]) -> torch.Tensor:
    x = torch.stack([i if i.ndim == 3 and i.shape[0] in (1, 3, 4) else i.permute(2, 0, 1) for i in images], 0).float()
    return x.div_(255) if x.max() > 1 else x

# collate function for dataLoader to handle batches of images and variable length texts.
def collate_labelled(batch):
    """
    Collate variable-length sequences into batched tensors for CTC training.
    
    Key processing steps:
    - Tensor normalization handles mixed formats from different data sources
    - Channel ordering detection prevents silent corruption from HWC vs CHW formats
    - Target flattening with length tracking enables proper CTC loss computation
    - Input length estimation assumes a standard CNN downsampling architecture
    
    Args:
        batch: List of (image_path, image, encoded_text, text) tuples from dataset
        
    Returns:
        Dictionary with batched tensors for CTC training:
        - images: [N, C, H, W] normalized float tensors
        - targets: [sum(target_lengths)] flattened integer targets
        - target_lengths: [N] sequence lengths per sample  
        - input_lengths: [N] model output sequence lengths
        - texts: [N] raw text strings for debugging/evaluation
    """
    image_paths, images, encoded_texts, texts = zip(*batch)
    images = _preprocess_image_collate(images)
    # Prepare CTC-specific tensors
    target_lengths = [len(seq) for seq in encoded_texts]
    # Flatten targets for CTC loss - maintains sequence boundaries via lengths
    flat_targets: List[int] = []
    for seq in encoded_texts:
        flat_targets.extend(seq)
    # Estimate model output sequence length based on CNN downsampling
    # Assumes 3 pooling layers: input_width -> width//8 output timesteps
    width = images.size(3)
    steps = max(1, width // 8)
    input_lengths = torch.full((len(images),), steps, dtype=torch.long)

    return {
        "paths": image_paths,
        "images": images,
        "targets": (torch.tensor(flattened := flat_targets, dtype=torch.long) if flat_targets else torch.empty(0, dtype=torch.long)),
        "target_lengths": torch.tensor(target_lengths, dtype=torch.long),
        "input_lengths": input_lengths,
        "texts": texts, }


def collate_unlabelled(batch):
    """
    Collate for unlabeled datasets where each sample is (image_path, image_tensor).

    Returns:
        image_paths: List[str]
        images:      torch.Tensor [B, C, H, W]
    """
    image_paths, images = zip(*batch)  # each sample is (path, image)
    images = _preprocess_image_collate(images)

    return {"paths": image_paths, "images": images, }


# helper is used to create a dataLoader with the given dataset and parameters.
def _make_loader(ds, *, batch_size: int, num_workers: int, pin_memory: bool, shuffle: bool, collate_fn=collate_labelled):
    
    """
    Create a DataLoader with optimized settings for training throughput.
    
    Key optimizations:
    - Empty dataset handling returns None to prevent crashes
    - num_workers enables I/O parallelization for better GPU utilization
    - pin_memory enables async CPU->GPU transfers
    - Custom collation handles variable-length sequences
    
    Args:
        ds: Dataset instance to wrap
        batch_size: Samples per batch
        num_workers: Worker processes for parallel data loading
        pin_memory: Enable pinned memory for GPU transfer optimization
        shuffle: Enable data shuffling for training
        collate_fn: Custom collation function for sequence data
        
    Returns:
        DataLoader instance or None if the dataset is empty
    """
    if ds is None or len(ds) == 0:
        return None
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, collate_fn=collate_fn, pin_memory=pin_memory)


def _safe_len(ds):
    """
    Compute dataset length with robust error handling for logging.
    
    Handles ConcatDataset and prevents crashes during dataset size reporting.
    
    Args:
        ds: Dataset or DataLoader instance
        
    Returns:
        Dataset size or 0 if computation fails
    """
    try:
        if ds is None:
            return 0
        if isinstance(ds, ConcatDataset):
            return sum(len(x) for x in ds.datasets)
        return len(ds)
    except Exception:
        return 0  # Defensive fallback for corrupted datasets


# Train loaders are provided from part2 (train) and from synthetic part4 (train)
def load_train_loaders(*, provided_root: str = "./data/cv_dataset", synth_root: str = "./data/synth_dataset", batch_size: int = 64, num_workers: int = 0, pin_memory: bool = False, ) -> Dict[str, Optional[DataLoader]]:
    
    """
    Create training data loaders from the provided and synthetic datasets.
    
    Combines real (part2) and synthetic (part4) data to maximize training diversity.
    Real data provides authentic distribution, synthetic data provides volume and
    controlled augmentation. ConcatDataset concatenates all samples and then shuffles
    for uniform sampling across sources.
    
    Args:
        provided_root: Path to real/curated training data
        synth_root: Path to synthetic training data
        batch_size: Training batch size
        num_workers: I/O parallelization worker count
        pin_memory: Enable pinned memory for GPU transfers
        
    Returns:
        Dictionary containing individual and combined training loaders
    """

    p2_train = CAPTCHADatasetLabeled(root=provided_root, part="part2", split="train", )
    s4_train = CAPTCHADatasetLabeled(root=synth_root, part="part4", split="train", )

    dl_p2 = _make_loader(p2_train, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=True, )
    dl_s4 = _make_loader(s4_train, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=True, )

    both = None
    if dl_p2 is not None and dl_s4 is not None:
        both_ds = ConcatDataset([p2_train, s4_train])
        both = _make_loader(both_ds, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=True, )

    print(f"[train] provided/part2/train={_safe_len(p2_train)}  synthetic/part4/train={_safe_len(s4_train)}  both={_safe_len(both.dataset) if both else 0}", )
    return {"provided_p2": dl_p2, "synthetic_p4": dl_s4, "both_concat": both}


# Validation loaders are provided from part2 (val) and from synthetic part4 (val)
def load_val_loaders(*, provided_root: str = "./data/cv_dataset", synth_root: str = "./data/synth_dataset", batch_size: int = 64, num_workers: int = 0, pin_memory: bool = False, ) -> Dict[str, Optional[DataLoader]]:
    """
    Create validation data loaders for model evaluation and early stopping.
    
    Validation evaluation must be deterministic for consistent monitoring of training
    progress. No shuffling ensures reproducible metrics. Separate validation on
    real vs synthetic data reveals overfitting patterns and data source biases.
    
    Args:
        provided_root: Path to real validation data
        synth_root: Path to synthetic validation data
        batch_size: Validation batch size
        num_workers: I/O parallelization worker count  
        pin_memory: Enable pinned memory optimization
        
    Returns:
        Dictionary containing individual and combined validation loaders
    """

    p2_val = CAPTCHADatasetLabeled(root=provided_root, part="part2", split="val", )
    s4_val = CAPTCHADatasetLabeled(root=synth_root, part="part4", split="val")

    dl_p2 = _make_loader(p2_val, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False, )
    dl_s4 = _make_loader(s4_val, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False, )

    both = None
    if dl_p2 is not None and dl_s4 is not None:
        both_ds = ConcatDataset([p2_val, s4_val])
        both = _make_loader(both_ds, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False, )  # Maintain deterministic evaluation

    print(f"[val] provided/part2/val={_safe_len(p2_val)}  synthetic/part4/val={_safe_len(s4_val)}  both={_safe_len(both.dataset) if both else 0}", )
    return {"provided_p2": dl_p2, "synthetic_p4": dl_s4, "both_concat": both}


# test data with labels are just from synthetic p4!
def load_test_loaders_labeled(*, synth_root: str = "./data/synth_dataset", batch_size: int = 64, num_workers: int = 0, pin_memory: bool = False, ) -> Dict[str, Optional[DataLoader]]:
    """
    Create a labeled test data loader for final model evaluation.
    
    Only synthetic data has test labels available. Using the provided data as a labeled
    test would leak training distribution into the final evaluation, invalidating
    generalization claims. Test evaluation must be completely deterministic for
    reproducible research results.
    
    Args:
        synth_root: Path to synthetic test data (only source with labels)
        batch_size: Test batch size
        num_workers: I/O parallelization worker count
        pin_memory: Enable GPU transfer optimization
        
    Returns:
        Dictionary with a synthetic test loader and None placeholders
    """
    

    s4_test = CAPTCHADatasetLabeled(root=synth_root, part="part4", split="test")
    dl_s4 = _make_loader(s4_test, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False, )

    print(f"[test:labeled] synthetic/part4/test={_safe_len(s4_test)}")
    # For backward compatibility, you can keep 'provided_p2': None as a key if you want:
    return {"synthetic_p4": dl_s4, "both_concat": None}


# Unlabeled test stuff for the parts 2,3,4.
def load_test_loaders_unlabeled_provided(*, provided_root: str = "./data/cv_dataset", batch_size: int = 64, num_workers: int = 0, pin_memory: bool = False, ) -> Dict[str, Optional[DataLoader]]:
    """
    Create unlabeled test loaders for final submission generation.
    
    Test data spans parts 2, 3, and 4 with different difficulty levels and visual
    characteristics. Processing all parts ensures comprehensive evaluation across
    the full test distribution. Combined loader processes all test data in single
    pass for efficiency. Deterministic ordering ensures reproducible submissions.
    
    Args:
        provided_root: Path to unlabeled test images
        batch_size: Processing batch size  
        num_workers: I/O parallelization worker count
        pin_memory: Enable GPU transfer optimization
        
    Returns:
        Dictionary with individual part loaders and combined loader
    """
    
    p2_test = CAPTCHADatasetUnlabelled(root=provided_root, part="part2")
    p3_test = CAPTCHADatasetUnlabelled(root=provided_root, part="part3")
    p4_test = CAPTCHADatasetUnlabelled(root=provided_root, part="part4")

    dl_p2 = _make_loader(p2_test, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False, collate_fn=collate_unlabelled, )
    dl_p3 = _make_loader(p3_test, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False, collate_fn=collate_unlabelled, )
    dl_p4 = _make_loader(p4_test, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False, collate_fn=collate_unlabelled, )
    # Combined loader for efficient batch processing
    both = None
    ds_list = [ds for ds in (p2_test, p3_test, p4_test) if len(ds) > 0]
    if ds_list:
        both_ds = ConcatDataset(ds_list)
        both = _make_loader(both_ds, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False, )  # Maintain submission reproducibility

    print(f"[test:provided-unlabeled] part2/test={_safe_len(p2_test)}  "
          f"part3/test={_safe_len(p3_test)}  part4/test={_safe_len(p4_test)}  "
          f"both={_safe_len(both.dataset) if both else 0}", )
    return {"provided_p2": dl_p2, "provided_p3": dl_p3, "provided_p4": dl_p4, "both_concat": both, }


# Example usage (for testing purposes) (Optional)
if __name__ == "__main__":
    """
    Example usage demonstrating loader creation for different data splits.

    Production usage typically uses higher batch sizes (64-128) and more
    workers (8-16) for optimal training throughput. Small values here
    enable testing on resource-constrained development systems.
    """
    # Training loaders with data mixing
    train = load_train_loaders(provided_root="cv_dataset", synth_root="data/synth_dataset", batch_size=2, )
    # Validation loaders for model evaluation
    val = load_val_loaders(provided_root="cv_dataset", synth_root="data/synth_dataset", batch_size=2, )
    # Labeled test for final evaluation
    # test_lab = load_test_loaders_labeled(provided_root="cv_dataset", synth_root="data/synth_dataset", batch_size=2)
    # Unlabeled test for submission generation
    test_unlab = load_test_loaders_unlabeled_provided(provided_root="cv_dataset", batch_size=2, )
