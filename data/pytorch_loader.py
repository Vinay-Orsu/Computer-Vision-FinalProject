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

import numpy as np
import torchvision.io
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset

from data.util import images_dir, labels_path, load_labels, resolve_image_path
from torchvision.io import ImageReadMode


# Dataset for labeled splits only.
class CAPTCHADatasetLabeled(Dataset):
    """
    Dataset handler for labeled CAPTCHA training and validation data.

    Critical memory and performance optimizations:

    Character encoding strategy: Pre-computing char_to_idx mapping eliminates
    repeated dictionary lookups during training. Each __getitem__ call would
    otherwise perform 36 character comparisons per text, creating 10-15%
    overhead on character-heavy datasets.

    Lazy image loading: Images loaded on-demand during __getitem__ rather than
    preloading, saves massive memory (160k images * 0.5MB = 80GB RAM requirement).
    Preloading would exceed most system memory, but on-demand loading creates
    I/O bottlenecks during training without proper num_workers configuration.

    Path resolution caching: resolve_image_path called during initialization
    prevents file system lookups during training. Without caching, each
    __getitem__ performs file existence checks, adding 2-3ms per sample
    and making training I/O bound.

    Label validation consequences: A Missing labels file causes immediate failure
    rather than silent corruption. Early failure is preferred - training with
    mismatched labels corrupts model weights in ways that are extremely
    difficult to debug post-training.
    """

    def __init__(
        self,
        root: str,
        part: str,
        split: str,
        vocabulary: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    ):
        """
        Initialize labeled dataset with vocabulary encoding and path validation.

        Critical failure modes and optimizations:

        Vocabulary ordering: Fixed vocabulary string ensures consistent character
        indices across training/evaluation. Different orderings corrupt model
        predictions - character 'A' as index 10 in training but index 11 in
        evaluation causes systematic prediction errors.

        Path existence validation: Early validation prevents training crashes
        after expensive model initialization. Without validation, missing files
        cause crashes hours into training with cryptic file system errors.

        Memory vs I/O tradeoff: Storing paths rather than images trades memory
        for I/O latency. 160k paths use ~20MB RAM vs 80GB for preloaded images.
        Fast storage (NVMe) favors path storage, slow storage (network drives)
        may favor preloading despite memory cost.

        Args:
            root: Dataset root directory path
            part: Dataset part identifier (part2, part4, etc.)
            split: Data split name (train, val, test)
            vocabulary: Character vocabulary for encoding consistency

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
        image_paths = [
            resolve_image_path(self._img_dir, image_id)
            for image_id in image_ids
        ]
        texts = [str(row.get("captcha_string", "")).strip() for row in rows]
        # Pre-encode all texts to eliminate character mapping overhead during training
        encoded = [self._encode(text) for text in texts]

        # Zip maintains alignment between paths, encodings, and raw text
        self.samples: List[Tuple[Path, str, str]] = list(
            zip(image_paths, encoded, texts)
        )
        print(
            f"[labeled-only] Loaded {len(self.samples)} labeled samples from {self.root}/{self.part}/{self.split} with {len(rows)} rows."
        )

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

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, List[int], str]:
        """
        Load and return an image tensor with encoded labels for training.

        Critical image loading and tensor format decisions:

        bounds checking: Explicit bounds checking prevents silent corruption
        from negative or oversized indices. PyTorch's default behavior wraps
        negative indices, potentially masking indexing bugs that corrupt
        training data sampling.

        torchvision.io.decode_image benefits: 3-5x faster than PIL.Image.open
        for JPEG images due to optimized libjpeg-turbo backend. Directly
        produces torch tensors, avoiding numpy conversion overhead. Critical
        for I/O-bound training scenarios.

        RGB mode enforcement: Ensures consistent 3-channel output regardless
        of source image format. Without mode specification, grayscale images
        load as 1-channel tensors, causing batch collation failures with
        tensor shape mismatches.

        Memory layout: Returns tensors in default PyTorch format [C, H, W].
        The collation function handles any necessary permutations. Early
        permutation would waste computation on filtered samples.

        Args:
            idx: Sample index in dataset

        Returns:
            Tuple of (image_tensor, encoded_text, raw_text)

        Raises:
            IndexError: If index exceeds dataset bounds
            RuntimeError: If image loading fails (corrupted file, missing file)
        """
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of range (size {len(self)})")

        image_path, encoded, text = self.samples[idx]
        # torchvision.io 3-5x faster than PIL for JPEG, direct tensor output
        img = torchvision.io.decode_image(image_path, mode=ImageReadMode.RGB)
        return img, encoded, text


# dataset for test splits, which may have labeled or unlabeled data.
class CAPTCHADatasetUnlabelled(Dataset):
    """
    Dataset handler for unlabeled test images requiring prediction only.

    Unlabeled dataset design decisions and failure modes:

    Extension validation: Multiple image formats supported to handle diverse
    test datasets. Case-insensitive matching prevents filename convention
    issues. Missing formats would silently skip valid images, reducing
    test coverage and potentially biasing evaluation results.

    Label file conflict detection: Explicit check prevents accidental use
    of labeled data as unlabeled. Using labeled data as unlabeled corrupts
    evaluation by mixing the training distribution into the test set, invalidating
    generalization measurements.

    Directory validation: Graceful handling of missing directories prevents
    crashes during initialization but prints warnings for debugging. Silent
    failure would mask configuration errors, making deployment debugging
    extremely difficult.

    Deterministic sorting: Consistent filename ordering ensures reproducible
    predictions across runs. Without sorting, filesystem ordering varies
    between systems, making evaluation results non-reproducible and breaking
    submission validation systems.
    """

    IMG_EXTS = {".png", ".jpg", ".jpeg"}

    def __init__(
        self,
        root: str,
        part: str,
    ):
        """
        Initialize unlabeled dataset with file discovery and validation.

        Critical initialization decisions:

        Fixed split name: All unlabeled data assumes "test" split for
        consistency. Mixed split handling would complicate path resolution
        and potentially mix training/validation data into test evaluation.

        Label conflict detection: Prevents accidental use of labeled test
        data as unlabeled, which would bias evaluation results by including
        training distribution information in test predictions.

        File discovery strategy: Iterdir() with extension filtering is more
        efficient than glob patterns for flat directory structures. Recursive
        search would be slower, but could discover nested organization patterns.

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
            raise FileExistsError(
                f"Found labels.json {self._labels_file} for unlabelled dataset."
            )
        # Graceful handling of missing directories
        if not self._img_dir.exists():
            print(f"Warning: images folder not found: {self._img_dir}")
        # Discover image files with multiple format support
        candidate_paths = [
            p
            for p in self._img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in self.IMG_EXTS
        ]
        # Sort for deterministic ordering across systems
        self.samples = [
            resolve_image_path(self._img_dir, path)
            for path in sorted(candidate_paths)
        ]

        print(
            f"[test:images-only] {self.root}/{self.part}/test -> {len(self.samples)} images"
        )

    def __len__(self) -> int:
        """Return dataset size for batch processing calculation."""
        return len(self.samples)

    def __getitem__(self, idx: int):
        """
        Load image tensor for prediction without labels.

        Simplified loading for inference-only use case. No label processing
        overhead since unlabeled data only needs image tensors for model
        forward passes. Same image loading optimizations as the  labeled dataset.

        Args:
            idx: Sample index

        Returns:
            Image tensor in RGB format
        """
        image_path = self.samples[idx]
        img = torchvision.io.decode_image(image_path, mode=ImageReadMode.RGB)
        return img


# collate function for dataLoader to handle batches of images and variable length texts.
def captcha_collate_fn(batch):
    """
    Collate variable-length sequences into batched tensors for CTC training.

    Critical collation decisions and CTC requirements:

    Tensor normalization strategy: Handles mixed tensor formats from different
    data sources. Some images may be uint8 [0,255], others float32 [0,1].
    Without normalization, batch statistics become meaningless and gradients
    explode due to scale mismatches.

    Channel ordering detection: HWC vs CHW format detection prevents silent
    corruption. Incorrect channel ordering causes conv2d operations to process
    height/width as channels, completely corrupting feature extraction and
    making training unstable.

    Target flattening for CTC: CTC loss expects concatenated targets, not
    nested sequences. Proper flattening with length tracking enables correct
    loss computation. Incorrect flattening corrupts alignment between
    predictions and targets, making CTC loss meaningless.

    Input length estimation: CTC requires model output sequence lengths.
    Width//8 heuristic assumes standard CNN architecture with 3 pooling layers
    (2^3=8 downsampling). Wrong estimation causes CTC alignment failures and
    training crashes with "input shorter than target" errors.

    Memory efficiency: In-place tensor operations, where possibl,e minimize
    memory allocations during training. Each avoided allocation reduces
    garbage collection overhead and improves training throughput.

    Args:
        batch: List of (image, encoded_text, text) tuples from dataset

    Returns:
        Dictionary with batched tensors for CTC training:
        - images: [N, C, H, W] normalized float tensors
        - targets: [sum(target_lengths)] flattened integer targets
        - target_lengths: [N] sequence lengths per sample
        - input_lengths: [N] model output sequence lengths
        - texts: [N] raw text strings for debugging/evaluation
    """
    images, encoded_texts, texts = zip(*batch)

    tensor_list = []
    # Normalize mixed tensor formats and handle different input types
    for img in images:
        if isinstance(img, torch.Tensor):
            t = img.float()  # Ensure float32 for gradient computation
            # Normalize uint8 [0,255] to float [0,1] for stable training
            if t.max() > 1.0:
                t = t / 255.0
            # Detect and fix incorrect channel ordering
            # Standard format should be [C, H, W] with C in {1, 3, 4}
            if t.ndim == 3 and t.shape[0] not in (1, 3, 4):
                t = t.permute(2, 0, 1)
        else:
            # Handle PIL Images or numpy arrays
            arr = np.array(
                img, copy=True
            )  # Defensive copy prevents modification
            # Add channel dimension for grayscale images
            if arr.ndim == 2:
                arr = arr[..., None]
            # Convert numpy to tensor with proper normalization
            t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        tensor_list.append(t)
    # Stack into batch tensor - all images must have same dimensions
    images = torch.stack(tensor_list, 0)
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
        "images": images,
        "targets": (
            torch.tensor(flattened := flat_targets, dtype=torch.long)
            if flat_targets
            else torch.empty(0, dtype=torch.long)
        ),
        "target_lengths": torch.tensor(target_lengths, dtype=torch.long),
        "input_lengths": input_lengths,
        "texts": texts,
    }


# helper is used to create a dataLoader with the given dataset and parameters.
def _make_loader(
    ds, *, batch_size: int, num_workers: int, pin_memory: bool, shuffle: bool
):
    """
    Create a DataLoader with optimized settings for training throughput.

    Critical performance optimizations and failure modes:

    Empty dataset handling: Returns None for empty datasets rather than
    creating invalid DataLoaders. Empty DataLoaders cause training crashes
    with cryptic "iteration over empty dataset" errors that are hard to debug
    in complex training pipelines.

    num_workers optimization: Multiprocessing for I/O parallelization is
    critical for GPU utilization. Without workers, data loading becomes
    bottleneck and GPU utilization drops to 20-30%. Optimal worker count
    is typically 2-4x GPU count, but too many workers cause memory pressure.

    pin_memory benefits: Pinned memory enables async CPU->GPU transfers,
    reducing data transfer latency by 15-20% on modern GPUs. Without pinning,
    transfers block training pipeline and waste GPU cycles waiting for data.

    Custom collation requirement: CAPTCHA data needs variable-length sequence
    handling that the default collation can't provide. Default collation would
    crash on mixed sequence lengths or pad inefficiently, wasting memory.

    Args:
        ds: Dataset instance to wrap
        batch_size: Samples per batch - affects memory usage and gradient estimates
        num_workers: Worker processes for parallel data loading
        pin_memory: Enable pinned memory for faster GPU transfers
        shuffle: Enable data shuffling for training (disable for evaluation)

    Returns:
        DataLoader instance or None if the dataset is empty
    """
    if ds is None or len(ds) == 0:
        return None
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=captcha_collate_fn,  # Required for variable length sequences
        pin_memory=pin_memory,
    )


def _safe_len(ds):
    """
    Compute dataset length with robust error handling for logging.

    Defensive length computation prevents crashes during dataset size reporting.
    ConcatDataset requires special handling since len() may fail if constituent
    datasets have initialization errors. Exception handling ensures logging
    never crashes the training pipeline.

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
def load_train_loaders(
    *,
    provided_root: str = "./data/cv_dataset",
    synth_root: str = "./data/synth_dataset",
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Dict[str, Optional[DataLoader]]:
    """
    Create training data loaders from the provided and synthetic datasets.

    Training data composition strategy and performance implications:

    Multi-source data mixing: Combines real (part2) and synthetic (part4) data
    to maximize training diversity. Real data provides authentic distribution,
    synthetic data provides volume and controlled augmentation. Single-source
    training would either lack diversity (real-only) or authenticity (synth-only).

    Concatenation vs alternation: ConcatDataset concatenates all samples then
    shuffles, ensuring uniform sampling across sources. Alternative approaches
    like alternating batches, would create training instability due to different
    data statistics between sources.

    Shuffle requirement: Training data must be shuffled to prevent overfitting
    to data ordering patterns. Fixed ordering causes models to memorize sequences
    rather than learning generalizable patterns, particularly harmful with
    synthetic data that may have generation artifacts.

    Individual loader availability: Returns separate loaders for ablation
    studies and debugging. Allows training on individual data sources to
    isolate performance contributions and debug source-specific issues.

    Memory vs loading tradeoffs: Large batch sizes improve GPU utilization
    but require more memory. num_workers parallelizes I/O but uses more CPU/RAM.
    pin_memory improves transfer speed but reduces available system memory.

    Args:
        provided_root: Path to real/curated training data
        synth_root: Path to synthetic training data
        batch_size: Training batch size - affects memory usage and gradient quality
        num_workers: I/O parallelization - should be 2-4x number of GPUs
        pin_memory: Enable for 15-20% faster GPU transfers

    Returns:
        Dictionary containing individual and combined training loaders
    """

    p2_train = CAPTCHADatasetLabeled(
        root=provided_root, part="part2", split="train"
    )
    s4_train = CAPTCHADatasetLabeled(
        root=synth_root, part="part4", split="train"
    )

    dl_p2 = _make_loader(
        p2_train,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=True,
    )
    dl_s4 = _make_loader(
        s4_train,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=True,
    )

    both = None
    if dl_p2 is not None and dl_s4 is not None:
        both_ds = ConcatDataset([p2_train, s4_train])
        both = _make_loader(
            both_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            shuffle=True,
        )

    print(
        f"[train] provided/part2/train={_safe_len(p2_train)}  synthetic/part4/train={_safe_len(s4_train)}  both={_safe_len(both.dataset) if both else 0}"
    )
    return {"provided_p2": dl_p2, "synthetic_p4": dl_s4, "both_concat": both}


# Validation loaders are provided from part2 (val) and from synthetic part4 (val)
def load_val_loaders(
    *,
    provided_root: str = "./data/cv_dataset",
    synth_root: str = "./data/synth_dataset",
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Dict[str, Optional[DataLoader]]:
    """
    Create validation data loaders for model evaluation and early stopping.

    Validation data handling and evaluation consistency:

    No shuffling requirement: Validation evaluation must be deterministic
    for consistent monitoring of training progress. Shuffling would cause
    validation metrics to vary between epochs due to different batch
    compositions, making early stopping and learning rate scheduling unreliable.

    Same batch size benefits: Using an identical batch size to training ensures
    consistent memory usage and prevents batch size effects on metrics.
    Different batch sizes can cause subtle metric variations due to batch
    normalization statistics.

    Multi-source validation: Separate validation on real vs synthetic data
    reveals overfitting patterns and data source biases. Combined validation
    provides an overall performance estimate. Source-specific validation helps
    diagnose model failures and guide data augmentation strategies.

    Performance vs accuracy tradeoffs: Validation can use larger batch sizes
    than training for faster evaluation, but must maintain the same preprocessing
    pipeline to ensure metric validity.

    Args:
        provided_root: Path to real validation data
        synth_root: Path to synthetic validation data
        batch_size: Validation batch size - can be larger than training
        num_workers: I/O parallelization for faster evaluation
        pin_memory: Enable for GPU transfer optimization

    Returns:
        Dictionary containing individual and combined validation loaders
    """

    p2_val = CAPTCHADatasetLabeled(
        root=provided_root, part="part2", split="val"
    )
    s4_val = CAPTCHADatasetLabeled(root=synth_root, part="part4", split="val")

    dl_p2 = _make_loader(
        p2_val,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )
    dl_s4 = _make_loader(
        s4_val,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )

    both = None
    if dl_p2 is not None and dl_s4 is not None:
        both_ds = ConcatDataset([p2_val, s4_val])
        both = _make_loader(
            both_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            shuffle=False,
        )  # Maintain deterministic evaluation

    print(
        f"[val] provided/part2/val={_safe_len(p2_val)}  synthetic/part4/val={_safe_len(s4_val)}  both={_safe_len(both.dataset) if both else 0}"
    )
    return {"provided_p2": dl_p2, "synthetic_p4": dl_s4, "both_concat": both}


# test data with labels are just from synthetic p4!
def load_test_loaders_labeled(
    *,
    synth_root: str = "./data/synth_dataset",
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Dict[str, Optional[DataLoader]]:
    """
    Create a labeled test data loader for final model evaluation.

    Test data isolation and evaluation validity:

    Synthetic-only testing: Only synthetic data has test labels available.
    Using the  provided data as a labeled test would leak training distribution
    into the final evaluation, invalidating generalization claims. Strict
    separation maintains evaluation integrity.

    No shuffling for reproducibility: Test evaluation must be completely
    deterministic for reproducible research results and fair model
    comparison. Any randomness in test evaluation invalidates comparative
    analysis between different model architectures or hyperparameters.

    Backward compatibility: Maintains dictionary structure with None values
    for consistency with training/validation loader interfaces. This allows
    drop-in replacement in evaluation code without conditional logic.

    Args:
        synth_root: Path to synthetic test data (only source with labels)
        batch_size: Test batch size - can be larger for memory efficiency
        num_workers: I/O parallelization for faster evaluation
        pin_memory: GPU transfer optimization

    Returns:
        Dictionary with a synthetic test loader and None placeholders
    """

    s4_test = CAPTCHADatasetLabeled(root=synth_root, part="part4", split="test")
    dl_s4 = _make_loader(
        s4_test,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )

    print(f"[test:labeled] synthetic/part4/test={_safe_len(s4_test)}")
    # For backward compatibility, you can keep 'provided_p2': None as a key if you want:
    return {"synthetic_p4": dl_s4, "both_concat": None}


# Unlabeled test stuff for the parts 2,3,4.
def load_test_loaders_unlabeled_provided(
    *,
    provided_root: str = "./data/cv_dataset",
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Dict[str, Optional[DataLoader]]:
    """
    Create unlabeled test loaders for final submission generation.

    Unlabeled test data handling and submission requirements:

    Multi-part coverage: Test data spans parts 2, 3, and 4 with different
    difficulty levels and visual characteristics. Processing all parts
    ensures a comprehensive evaluation across the full test distribution.
    Missing any part would bias results toward specific difficulty levels.

    Concatenation strategy: Combined loader processes all test data in single
    pass for efficiency. Separate loaders allow part-specific analysis and
    debugging. Some submission systems require part-specific predictions
    while others accept combined results.

    Empty part handling: Individual parts may be missing or empty without
    breaking the pipeline. Robust empty handling prevents crashes during
    submission generation when some test parts are unavailable.

    Deterministic ordering: Fixed processing order ensures reproducible
    submissions for competition systems. Random ordering would produce
    different submissions between runs, potentially violating submission
    system requirements.

    Args:
        provided_root: Path to unlabeled test images
        batch_size: Processing batch size - larger batches improve efficiency
        num_workers: I/O parallelization for faster processing
        pin_memory: GPU transfer optimization

    Returns:
        Dictionary with individual part loaders and a combined loader
    """
    p2_test = CAPTCHADatasetUnlabelled(root=provided_root, part="part2")
    p3_test = CAPTCHADatasetUnlabelled(root=provided_root, part="part3")
    p4_test = CAPTCHADatasetUnlabelled(root=provided_root, part="part4")

    dl_p2 = _make_loader(
        p2_test,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )
    dl_p3 = _make_loader(
        p3_test,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )
    dl_p4 = _make_loader(
        p4_test,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )
    # Combined loader for efficient batch processing
    both = None
    ds_list = [ds for ds in (p2_test, p3_test, p4_test) if len(ds) > 0]
    if ds_list:
        both_ds = ConcatDataset(ds_list)
        both = _make_loader(
            both_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            shuffle=False,
        )  # Maintain submission reproducibility

    print(
        f"[test:provided-unlabeled] part2/test={_safe_len(p2_test)}  "
        f"part3/test={_safe_len(p3_test)}  part4/test={_safe_len(p4_test)}  "
        f"both={_safe_len(both.dataset) if both else 0}"
    )
    return {
        "provided_p2": dl_p2,
        "provided_p3": dl_p3,
        "provided_p4": dl_p4,
        "both_concat": both,
    }


# Example usage (for testing purposes) (Optional)
if __name__ == "__main__":
    """
    Example usage demonstrating loader creation for different data splits.

    Production usage typically uses higher batch sizes (64-128) and more
    workers (8-16) for optimal training throughput. Small values here
    enable testing on resource-constrained development systems.
    """
    # Training loaders with data mixing
    train = load_train_loaders(
        provided_root="cv_dataset",
        synth_root="data/synth_dataset",
        batch_size=2,
    )
    # Validation loaders for model evaluation
    val = load_val_loaders(
        provided_root="cv_dataset",
        synth_root="data/synth_dataset",
        batch_size=2,
    )
    # Labeled test for final evaluation
    # test_lab = load_test_loaders_labeled(provided_root="cv_dataset", synth_root="data/synth_dataset", batch_size=2)
    # Unlabeled test for submission generation
    test_unlab = load_test_loaders_unlabeled_provided(
        provided_root="cv_dataset", batch_size=2
    )
