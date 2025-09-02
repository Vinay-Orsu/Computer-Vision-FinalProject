# trainer_module.py=

"""
Distributed training module for CTC-based sequence recognition models.

This module provides a complete training pipeline with support for:
- Multi-GPU distributed training with NCCL backend
- Mixed precision training (AMP) with automatic dtype selection
- Early stopping and checkpointing
- Configurable learning rates for backbone vs. head components
- Gradient clipping and model compilation optimizations
"""
from __future__ import annotations
import datetime
import math
import os
import time
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple, Dict
from dotenv import load_dotenv

from model.early_stopper import EarlyStopper

load_dotenv()

import torch
from torch import nn
from torch.optim.lr_scheduler import LRScheduler
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
torch.backends.cudnn.benchmark = True

from data.pytorch_loader import load_train_loaders, load_val_loaders
from model import lr_schedulers
from model.main_model import MainModel
from model.rlion_optimizer import RLion

# Suppress transformer nested tensor warnings that clutter logs without actionable info
warnings.filterwarnings(
    "ignore",
    message=".*enable_nested_tensor is True, but self.use_nested_tensor is False.*",
    category=UserWarning,
    module="torch.nn.modules.transformer",
)
#training congfiguration with the environment variable support
@dataclass(frozen=True)
class TrainConfig:
        """Training configuration for CTC model with environment variable overrides.
    
    Centralizes all training hyperparameters and paths. Environment variables
    take precedence over defaults for deployment flexibility.
    
    Attributes:
        provided_root: Root directory containing real/curated training data
        synth_root: Root directory containing synthetic training data  
        batch_size: Number of samples per GPU. Memory usage scales linearly with this value.
                    Larger batches improve gradient estimates but require more VRAM.
        num_workers: Parallel processes for data loading. Should be 2-4x number of GPUs.
                     Higher values reduce data loading bottlenecks but consume more CPU/memory.
        pin_memory: Enables pinned memory allocation for faster CPU->GPU transfers.
                    Increases memory usage but reduces data transfer latency.
        epochs: Maximum training iterations. Training may stop earlier via early stopping.
        warmup_epochs: Linear learning rate ramp-up period. Prevents training instability
                      with large learning rates by gradually increasing from 0.
        early_stopping_patience: Number of consecutive epochs without validation improvement
                                 before terminating training. Prevents overfitting.
        early_stopping_delta: Minimum validation loss improvement to reset patience counter.
                              Set to 0.0 for any improvement, >0 to require significant gains.
        lr_backbone: Learning rate for backbone (feature extraction) parameters. Lower rates
                    preserve pretrained features. Typical range: 1e-5 to 1e-3.
        lr_encoder_head: Learning rate for classification head parameters. Higher rates enable
                        faster adaptation to new tasks. Typical range: 1e-4 to 1e-2.
        weight_decay: L2 regularization coefficient. Higher values prevent overfitting but
                     may hurt performance. Typical range: 1e-4 to 1e-2.
        alpha: RLion optimizer trust ratio parameter. Controls step size relative to gradient
               magnitude. Higher values take larger steps but risk instability. Range: 10-100.
        betas: RLion momentum parameters (beta1, beta2). Beta1 controls gradient momentum,
              beta2 controls second moment estimation. Standard values: (0.9, 0.999).
        grad_clip: Maximum gradient norm before clipping. Prevents exploding gradients.
                  Set to 0.0 to disable. Typical values: 0.5-2.0.
        amp: Enables automatic mixed precision to reduce memory usage and increase speed.
             Uses float16/bfloat16 for forward pass, float32 for gradient computation.
        compile: Enables PyTorch compilation for faster execution. May increase startup time
                but provides 10-30% speedup during training.
        min_lr_ratio: Final learning rate as fraction of initial rate after cosine decay.
                     0.01 means LR decays to 1% of initial value. Prevents complete stagnation.
        log_interval: Training steps between progress updates. Lower values provide more
                     frequent feedback but may slow training due to logging overhead.
        ckpt_dir: Directory for saving model checkpoints. Created automatically if missing.
        resume_path: Path to checkpoint file for resuming interrupted training. Set to None
                    to start from scratch.
    """
    # Data configuration
    provided_root: str = os.getenv("PROVIDED_ROOT", "./data/cv_dataset")
    synth_root: str = os.getenv("SYNTH_ROOT", "./data/synth_dataset")
    batch_size: int = int(os.getenv("BATCH_SIZE", "80"))
    num_workers: int = int(os.getenv("NUM_WORKERS", "8"))
    pin_memory: bool = True

    #Training hyperparameters
    epochs: int = 150
    warmup_epochs: int = 10
    #Early stopping configuration
    early_stopping_patience: int = 10
    early_stopping_delta: float = 0.0

    # Optimizer configuration - differential learning rates
    lr_backbone: float = 3e-4
    lr_encoder_head: float = 1e-3
    weight_decay: float = 0.0025
    alpha: float = 50.0
    betas: Tuple[float, float] = (0.9, 0.999)
    grad_clip: float = 1.0
    amp: bool = True
    compile: bool = True
    min_lr_ratio: float = 0.1

    # logging and checkpointing
    log_interval: int = int(os.getenv("LOG_INTERVAL", "200"))
    ckpt_dir: str = os.getenv("CKPT_DIR", "./checkpoints")
    resume_path: Optional[str] = ckpt_dir + "/model_step5625.pt"


CFG = TrainConfig()

# checkpoint utilities
def _save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, step: int, path: str) -> None:
    """Save model and optimizer state to disk for training resumption.
    
    Persists complete training state including model weights, optimizer buffers,
    and step counter. Directory structure is created automatically.
    
    Args:
        model: Model instance to serialize
        optimizer: Optimizer with accumulated momentum/variance estimates
        step: Current training step for resumption tracking
        path: Full filesystem path for checkpoint file
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)


def _load_checkpoint(path: str, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> int:
    """Load model and optimizer state from checkpoint file.
    
    Loads model weights and attempts to restore optimizer state. If optimizer
    loading fails (e.g., due to configuration changes), training continues
    with a fresh optimizer state while preserving model weights.
    
    Args:
        path: Filesystem path to checkpoint file
        model: Model instance to restore weights into
        optimizer: Optional optimizer to attempt state restoration
        
    Returns:
        Training step number from checkpoint for resumption
        
    Raises:
        FileNotFoundError: If checkpoint file doesn't exist
        KeyError: If checkpoint format is corrupted or invalid
    """
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except Exception as e:
            # Continue training without optimizer state if loading fails 
            # this allows resuming when optimizer config has changed
            print(f"Warning: could not load optimizer state from checkpoint due to: {e}")
    return int(ckpt.get("step", 0))


def _build_scheduler(optimizer: torch.optim.Optimizer, steps_per_epoch: int, cfg: TrainConfig) -> LRScheduler:
    """
    Construct learning rate scheduler with warmup followed by cosine decay.
    
    Creates a two-phase schedule: linear warmup from 0 to initial LR over
    warmup_epochs, then cosine annealing to min_lr_ratio * initial_lr.
    Warmup prevents early training instability from large learning rates.
    
    Args:
        optimizer: Optimizer instance to schedule
        steps_per_epoch: Number of parameter updates per training epoch
        cfg: Configuration containing schedule parameters
        
    Returns:
        Step-wise learning rate scheduler
    """
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = max(0, steps_per_epoch * cfg.warmup_epochs)
    return lr_schedulers.warmup_cosine_scheduler(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr_ratio=cfg.min_lr_ratio,
    )

#distributed training helpers
def _dist_is_initialized() -> bool:
    """Check if distributed training backend is active."""
    return dist.is_available() and dist.is_initialized()


def _get_rank() -> int:
    """Get current process rank in distributed training group."""
    return dist.get_rank() if _dist_is_initialized() else 0


def _is_main_process() -> bool:
    """Check if current process handles logging and checkpointing (rank 0)."""
    return _get_rank() == 0

# main trainer class which handles model training, with validation and checkpointing
class Trainer:
     """
     Complete training pipeline for CTC-based sequence recognition models.
    
    Handles the full training lifecycle, including data loading, model optimization,
    distributed synchronization, and checkpointing. Automatically detects multi-GPU
    environments and configures distributed training with NCCL backend.
    
    Key features:
    - Differential learning rates for backbone vs. head components
    - Mixed precision training with device-appropriate dtypes
    - Gradient clipping and optional model compilation
    - Early stopping based on validation loss plateaus
    - Comprehensive logging with throughput metrics
    
    The trainer uses DistributedDataParallel for multi-GPU training, with proper
    gradient synchronization and batch normalization handling. Data loading is
    distributed across processes with DistributedSampler to ensure each GPU
    sees different samples.
    
    Args:
        cfg: Training configuration containing hyperparameters and paths
    """
    def __init__(self, cfg: TrainConfig = CFG) -> None:
        """
        Initialize trainer and configure distributed training environment.
        
        Sets up model, data loaders, optimizer, and distributed training based
        on detected hardware configuration. Loads checkpoint if resume path exists.
        
        Args:
            cfg: Training configuration with hyperparameters and paths
        """
        self.cfg = cfg

        # Detect distributed environment from WORLD_SIZE env var set by torchrun
        self.distributed = False
        world_size_env = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size_env > 1:
            # 24-hour timeout prevents indefinite hangs in long training jobs
            dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=24))
            self.distributed = True
            self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(self.local_rank)
        else:
            self.local_rank = 0
         # Set device - must happen after distributed init sets CUDA device
        if torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device("cuda", self.local_rank)
        else:
            self.device = torch.device("cpu")

        # Load datasets from both provided and synthetic data sources
        train_loaders = load_train_loaders(
            provided_root=cfg.provided_root,
            synth_root=cfg.synth_root,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
        )
        val_loaders = load_val_loaders(
            provided_root=cfg.provided_root,
            synth_root=cfg.synth_root,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
        )

        # Prefer concatenated datasets to maximize data diversity
        base_train_loader = train_loaders.get("both_concat")
        base_val_loader = val_loaders.get("both_concat")

        if base_train_loader is None:
            raise RuntimeError("No training data loader available. Check dataset roots and content.")

        if base_val_loader is None:
            raise RuntimeError("No validation data loader available. Check dataset roots and content.")

        # Configure distributed samplers to partition data across GPUs
        if self.distributed:
            # drop_last=True ensures all GPUs have same batch count for sync operations
            train_sampler = DistributedSampler(base_train_loader.dataset, shuffle=True, drop_last=True)
            val_sampler = DistributedSampler(base_val_loader.dataset, shuffle=False, drop_last=False)
        else:
            train_sampler = None
            val_sampler = None

        # Reconstruct data loaders with distributed samplers while preserving settings
        train_collate = getattr(base_train_loader, "collate_fn", None)
        val_collate = getattr(base_val_loader, "collate_fn", None)

        self.train_loader = DataLoader(
            base_train_loader.dataset,
            batch_size=cfg.batch_size,
            sampler=train_sampler,
            # Only shuffle if no distributed sampler (sampler handles shuffling)
            shuffle=(train_sampler is None and getattr(base_train_loader, "shuffle", False)),
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
            drop_last=True, # Consistent batch sizes across GPUs
            collate_fn=train_collate,
            persistent_workers=True, # Reuse worker processes between epochs
            prefetch_factor=4, # Prefetch batches to reduce GPU idle time
        )
        self.val_loader = DataLoader(
            base_val_loader.dataset,
            batch_size=cfg.batch_size,
            sampler=val_sampler,
            shuffle=False, # No shuffling needed for validation
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
            drop_last=False,  # Use all validation samples
            collate_fn=val_collate,
            persistent_workers=True,
            prefetch_factor=4,
        )

        # Initialize model and prepare for distributed training
        raw_model = MainModel().to(self.device)

        if self.distributed:
            # SyncBatchNorm ensures consistent statistics across GPUs
            raw_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)

        # Compile for performance - disabled in distributed mode due to DDP conflicts
        if cfg.compile and hasattr(torch, "compile") and not self.distributed:
            raw_model = torch.compile(raw_model, mode="max-autotune", fullgraph=False, dynamic=False)

        if self.distributed:
            # DDP wraps model for gradient synchronization across GPUs
            self.model = torch.nn.parallel.DistributedDataParallel(
                raw_model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                broadcast_buffers=False,  # SyncBN handles buffer synchronization
                find_unused_parameters=False, # All parameters used - enables optimization
            )
            self.model_without_ddp = self.model.module
        else:
            self.model = raw_model
            self.model_without_ddp = raw_model
        # channels_last memory layout improves tensor core utilization on modern GPUs
        self.model_without_ddp = self.model_without_ddp.to(memory_format=torch.channels_last)

        if _is_main_process():
            print(f"Trainable params: {sum(p.numel() for p in self.model_without_ddp.parameters() if p.requires_grad) :,}")

        # Configure optimizer with separate parameter groups for backbone and head
        # Lower backbone LR preserves pretrained features, higher head LR enables adaptation
        param_groups = [
            {
                "params": self.model_without_ddp.backbone.parameters(),
                "lr": cfg.lr_backbone,
                "weight_decay": cfg.weight_decay,
                "alpha": cfg.alpha,
                "betas": cfg.betas,
            },
            {
                "params": self.model_without_ddp.head.parameters(),
                "lr": cfg.lr_encoder_head,
                "weight_decay": cfg.weight_decay,
                "alpha": cfg.alpha,
                "betas": cfg.betas,
            },
        ]
        self.optimizer = RLion(param_groups)

        # Set up learning rate scheduling with warmup
        self.scheduler = _build_scheduler(self.optimizer, steps_per_epoch=len(self.train_loader), cfg=cfg)
        #mixed precision scaler for cuda
        self.scaler = (torch.amp.GradScaler("cuda") if (cfg.amp and self.device.type == "cuda") else None)

        # Initialize training state and attempt checkpoint resumption
        self.step = 0
        if cfg.resume_path:
            try:
                self.step = _load_checkpoint(cfg.resume_path, self.model_without_ddp, self.optimizer)
                if _is_main_process():
                    print(f"Resumed from {cfg.resume_path} at step {self.step}")
            except Exception as e:
                if _is_main_process():
                    print(f"Failed to load checkpoint: {e}")
        # Ensure all processes start from same state after checkpoint loading
        if self.distributed:
            # Keep ranks in sync after potential resume
            dist.barrier()

    def _train_one_epoch(self, epoch_idx: int) -> None:
         """
         Execute one complete training epoch with gradient updates.
        
        Iterates through all training batches, computing CTC loss and updating
        model parameters. Handles mixed precision, gradient clipping, and 
        learning rate scheduling. Provides detailed progress logging including
        throughput metrics and ETA estimates.
        
        In distributed mode, ensures each GPU processes different data by
        setting the epoch for DistributedSampler to control shuffling.
        
        Args:
            epoch_idx: Current epoch number (0-based indexing)
        """
        
        if self.distributed and isinstance(self.train_loader.sampler, DistributedSampler):
            self.train_loader.sampler.set_epoch(epoch_idx)

        self.model.train()
        running_loss = 0.0
        batch_count = 0
        num_batches = len(self.train_loader)
        epoch_start = time.time()
        last_log_time = epoch_start

        if _is_main_process():
            print(f"Epoch {epoch_idx + 1}/{self.cfg.epochs} - batches: {num_batches}")

        for bidx, batch in enumerate(self.train_loader, start=1):
            #Extract batch data collate function formats data as dict
            images = batch["images"].to(self.device, non_blocking=True, memory_format=torch.channels_last)
            targets = batch["targets"].to(self.device, non_blocking=True)              # [sum(T_i,)]
            target_lengths = batch["target_lengths"].to(self.device, non_blocking=True)  # [N]
            input_lengths = batch["input_lengths"].to(self.device, non_blocking=True)    # [N]
            batch_size = images.size(0)
            
            #validate data integrity
            assert targets.min().item() >= 0 and targets.max().item() < self.model_without_ddp.vocab_size
            assert target_lengths.sum().item() == targets.numel()
            assert (target_lengths > 0).all()
            # set_to_none=True is faster than zeroing gradients
            self.optimizer.zero_grad(set_to_none=True)
             # Mixed precision forward and backward pass
            if self.cfg.amp:
                device_type = "cuda" if self.device.type == "cuda" else "cpu"
                assert self.scaler is not None or device_type != "cuda"

                scale_before = self.scaler.get_scale() if self.scaler is not None else None

                device_type = "cuda" if self.device.type == "cuda" else "cpu"
                #choose the appropriate dtype based on the GPU capability
                if device_type == "cuda":
                    major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
                    dtype = torch.bfloat16 if major >= 8 else torch.float16
                else:
                    # CPU autocast supports bfloat16 only
                    dtype = torch.bfloat16

                with torch.amp.autocast(device_type=device_type, dtype=dtype):
                    loss = self.model_without_ddp.ctc_step((images, targets, target_lengths, input_lengths))

                if self.scaler is not None:
                    self.scaler.scale(loss).backward()

                    if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                        # Unscale before clipping to get true gradient norms
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)

                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    # Check if gradients overflowed and step was skipped
                    scale_after = self.scaler.get_scale()
                    overflowed = scale_after < scale_before if scale_before is not None else False
                    did_step = not overflowed
                else:
                    # CPU training without gradient scaling
                    loss.backward()
                    if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                    self.optimizer.step()
                    did_step = True
            else:
                # Standard precision training
                loss = self.model_without_ddp.ctc_step((images, targets, target_lengths, input_lengths))
                loss.backward()
                if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.optimizer.step()
                did_step = True

            self.step += 1
            
            # Only update LR if optimizer step succeeded (no gradient overflow)
            if self.scheduler is not None and did_step:
                self.scheduler.step()

            # Track loss and throughput for logging
            batch_loss = loss.item()
            running_loss += batch_loss * batch_size
            batch_count += batch_size
            # Log progress at configured intervals or end of epoch
            if _is_main_process() and (self.step % self.cfg.log_interval == 0 or bidx == num_batches):
                now = time.time()
                elapsed = now - last_log_time
                last_log_time = now
                lrs = [pg["lr"] for pg in self.optimizer.param_groups]
                avg_loss = running_loss / max(1, batch_count)
                it_per_sec = (self.cfg.log_interval * 1.0) / max(1e-6, elapsed) if self.step % self.cfg.log_interval == 0 else (bidx / max(1e-6, now - epoch_start))
                img_per_sec = it_per_sec * batch_size
                # Calculate ETA for remaining batches
                progress = f"{bidx}/{num_batches} ({100.0 * bidx / max(1, num_batches):.1f}%)"
                epoch_elapsed = now - epoch_start
                remaining_batches = num_batches - bidx
                eta_sec = (epoch_elapsed / max(1, bidx)) * remaining_batches

                print(f"[epoch {epoch_idx+1}] {progress} step {self.step} "
                        f"loss {batch_loss:.4f} avg {avg_loss:.4f} "
                        f"lr {lrs} {img_per_sec:.1f} img/s eta {eta_sec:.0f}s")


    @torch.inference_mode()
    def validation_loss(self) -> float:
        """
        Compute validation loss across entire validation dataset.
        
        Runs model in evaluation mode on validation set and computes average
        CTC loss. In distributed training, aggregates results across all GPUs
        to get the true validation performance over the complete dataset.
        
        Returns:
            Average CTC loss over all validation samples across all processes
        """
        self.model.eval()
        total_loss = 0.0
        total_count = 0

        for batch in self.val_loader:
            images = batch["images"].to(self.device, memory_format=torch.channels_last, non_blocking=True)
            targets = batch["targets"].to(self.device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(self.device, non_blocking=True)
            # CTC expects log probabilities in [T, N, V] format
            logits, model_input_lengths = self.model_without_ddp.logits_and_lengths(images)
            log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)  # [T, N, V]
            loss = self.model_without_ddp.ctc_loss(log_probs.float(), targets, model_input_lengths, target_lengths)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_count += batch_size
          # Sum metrics across all GPUs to get true validation performance
        if self.distributed:
            t = torch.tensor([total_loss, total_count], dtype=torch.float64, device=self.device)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            total_loss, total_count = t[0].item(), int(t[1].item())

        return total_loss / max(1, total_count)

    def fit(self) -> None:
        """
        Execute complete training loop with early stopping and checkpointing.
        
        Runs training for configured number of epochs or until early stopping
        criteria are met. Each epoch includes:
        1. Full pass through training data with parameter updates
        2. Validation loss evaluation  
        3. Learning rate scheduling
        4. Checkpoint persistence (main process only)
        5. Early stopping evaluation based on validation loss trend
        
        Training terminates early if validation loss fails to improve for
        early_stopping_patience consecutive epochs, preventing overfitting.
        """
        
        early_stopper = EarlyStopper(self.cfg.early_stopping_patience, self.cfg.early_stopping_delta)

        for epoch in range(self.cfg.epochs):
            t0 = time.time()
            # Execute training phase
            self._train_one_epoch(epoch)
           # Evaluate on validation set
            val_loss = self.validation_loss()
            early_stopper.register_epoch(val_loss)

            dt = time.time() - t0
            if _is_main_process():
                print(f" epoch {epoch+1}/{self.cfg.epochs} val_loss {val_loss:.4f} time {dt:.1f}s"
                      f" best {early_stopper.best:.4f} "
                      f" bad_epochs {early_stopper.bad_epochs}/{early_stopper.patience}")
                 # Save checkpoint after each epoch for recovery
                ckpt_path = os.path.join(self.cfg.ckpt_dir, f"model_step{self.step}.pt")
                _save_checkpoint(self.model_without_ddp, self.optimizer, self.step, ckpt_path)
            # Stop training if validation loss has plateaued 
            if early_stopper.should_stop():
                print("Early stopping activated.")
                break
         # Keep all processes synchronized between epochs
        if self.distributed:
            dist.barrier()

if __name__ == "__main__":
    """
    Main training script entry point.
    Configures PyTorch for optimal tensor core utilization, initializes
    trainer, and executes complete training pipeline. Handles distributed
    cleanup on completion.
    """
    
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("medium")

    #create the trainer and start training
    trainer = Trainer(CFG)
    trainer.fit()

    #cleanup the distributed training if active
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
