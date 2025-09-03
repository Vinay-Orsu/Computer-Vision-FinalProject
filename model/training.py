"""Minimal training driver setup."""

from __future__ import annotations

import datetime
import os
import time
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple

from dotenv import load_dotenv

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
from model.early_stopper import EarlyStopper

# Silence a known Transformer nested_tensor warning
warnings.filterwarnings(
    "ignore",
    message=".*enable_nested_tensor is True, but self.use_nested_tensor is False.*",
    category=UserWarning,
    module="torch.nn.modules.transformer",
)


# training configuration with the environment variable support
@dataclass(frozen=True)
class TrainConfig:
    """Static training hyperparameters and paths (frozen for safety)."""
    # Data configuration
    provided_root: str = os.getenv("PROVIDED_ROOT", "./data/cv_dataset")
    synth_root: str = os.getenv("SYNTH_ROOT", "./data/synth_dataset")
    batch_size: int = int(os.getenv("BATCH_SIZE", "80"))
    num_workers: int = int(os.getenv("NUM_WORKERS", "8"))
    pin_memory: bool = True

    # Training hyperparameters
    epochs: int = 150
    warmup_epochs: int = 10

    # Early stopping configuration
    early_stopping_patience: int = 10
    early_stopping_delta: float = 0.0

    # Optimizer configuration
    lr_backbone: float = 3e-4
    lr_encoder_head: float = 1e-3
    weight_decay: float = 0.0025
    alpha: float = 50.0
    betas: Tuple[float, float] = (0.9, 0.999)
    grad_clip: float = 1.0
    amp: bool = True
    compile: bool = True
    min_lr_ratio: float = 0.1

    # Logging and Checkpointing
    log_interval: int = int(os.getenv("LOG_INTERVAL", "200"))
    ckpt_dir: str = os.getenv("CKPT_DIR", "./checkpoints")
    resume_path: Optional[str] = ckpt_dir + "/model_step472500.pt"


CFG = TrainConfig()


def _save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, step: int, path: str) -> None:
    """Persist model/optimizer state and step to disk.
    
    Args:
        model: Model instance to serialize
        optimizer: Optimizer with accumulated momentum/variance estimates
        step: Current training step for resumption tracking
        path: Full filesystem path for checkpoint file
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)


def _load_checkpoint(path: str, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> int:
    """Load weights (and optimizer if present); return saved step.
    
    Args:
        path: Filesystem path to checkpoint file
        model: Model instance to restore weights into
        optimizer: Optional optimizer to attempt state restoration
        
    Returns:
        Training step number from checkpoint for resumption
    """
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except Exception as e:
            print(f"Warning: could not load optimizer state from checkpoint due to: {e}")
    return int(ckpt.get("step", 0))


def _build_scheduler(optimizer: torch.optim.Optimizer, steps_per_epoch: int, cfg: TrainConfig) -> LRScheduler:
    """Warmup + cosine LR schedule in step space.
    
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


def _dist_is_initialized() -> bool:
    """Return True if torch.distributed is initialized."""
    return dist.is_available() and dist.is_initialized()


def _get_rank() -> int:
    """Current process rank (0 if non-distributed)."""
    return dist.get_rank() if _dist_is_initialized() else 0


def _is_main_process() -> bool:
    """True for global rank 0."""
    return _get_rank() == 0


class Trainer:
    """Set up device/distribution, data loaders, and own training loop state.

    Args:
        cfg: Training configuration
    """

    def __init__(self, cfg: TrainConfig = CFG) -> None:
        self.cfg = cfg
        self.distributed = False

        # Initialize DDP if WORLD_SIZE > 1
        world_size_env = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size_env > 1:
            dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=24))
            self.distributed = True
            self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(self.local_rank)
        else:
            self.local_rank = 0

        # Set device
        if torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device("cuda", self.local_rank)
        else:
            self.device = torch.device("cpu")

        # Build Loaders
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

        base_train_loader = train_loaders.get("both_concat")
        base_val_loader = val_loaders.get("both_concat")
        if base_train_loader is None:
            raise RuntimeError("No training data loader available. Check dataset roots and content.")
        if base_val_loader is None:
            raise RuntimeError("No validation data loader available. Check dataset roots and content.")

        # Samplers (DDP vs single-process).
        if self.distributed:
            train_sampler = DistributedSampler(base_train_loader.dataset, shuffle=True, drop_last=True)
            val_sampler = DistributedSampler(base_val_loader.dataset, shuffle=False, drop_last=False)
        else:
            train_sampler = None
            val_sampler = None

        # Collate functions from base loaders if present.
        train_collate = getattr(base_train_loader, "collate_fn", None)
        val_collate = getattr(base_val_loader, "collate_fn", None)

        # Final loaders with our own DataLoader wrapper.
        self.train_loader = DataLoader(
            base_train_loader.dataset,
            batch_size=cfg.batch_size,
            sampler=train_sampler,
            shuffle=(train_sampler is None and getattr(base_train_loader, "shuffle", False)),
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
            drop_last=True,
            collate_fn=train_collate,
            persistent_workers=True,
            prefetch_factor=4, 
        )
        self.val_loader = DataLoader(
            base_val_loader.dataset,
            batch_size=cfg.batch_size,
            sampler=val_sampler,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
            drop_last=False,
            collate_fn=val_collate,
            persistent_workers=True,
            prefetch_factor=4,
        )

        # Model + optional SyncBN/compile + DDP wrap.
        raw_model = MainModel().to(self.device)
        if self.distributed:
            raw_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)
        if cfg.compile and hasattr(torch, "compile") and not self.distributed:
            raw_model = torch.compile(raw_model, mode="max-autotune", fullgraph=True, dynamic=False)

        if self.distributed:
            # DDP wraps model for gradient synchronization across GPUs
            self.model = torch.nn.parallel.DistributedDataParallel(
                raw_model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                broadcast_buffers=False,
                find_unused_parameters=False,
            )
            self.model_without_ddp = self.model.module
        else:
            self.model = raw_model
            self.model_without_ddp = raw_model

        self.model_without_ddp = self.model_without_ddp.to(memory_format=torch.channels_last)

        # Parameter count (rank 0 only).
        if _is_main_process():
            print(f"Trainable params: {sum(p.numel() for p in self.model_without_ddp.parameters() if p.requires_grad) :,}")

        # Optimizer with param groups.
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

        # Scheduler, AMP scaler, and step.
        self.scheduler = _build_scheduler(self.optimizer, steps_per_epoch=len(self.train_loader), cfg=cfg)
        self.scaler = (torch.amp.GradScaler("cuda") if (cfg.amp and self.device.type == "cuda") else None)
        self.step = 0

        # Optional resume.
        if cfg.resume_path:
            try:
                self.step = _load_checkpoint(cfg.resume_path, self.model_without_ddp, self.optimizer)
                if _is_main_process():
                    print(f"Resumed from {cfg.resume_path} at step {self.step}")
            except Exception as e:
                if _is_main_process():
                    print(f"Failed to load checkpoint: {e}")

        if self.distributed:
            dist.barrier()

    def _train_one_epoch(self, epoch_idx: int) -> None:
        """
        Run a single training epoch with logging and LR stepping.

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
            # Extract batch data collate function formats data as dict
            images = batch["images"].to(self.device, non_blocking=True, memory_format=torch.channels_last)
            targets = batch["targets"].to(self.device, non_blocking=True)  # [sum(T_i,)]
            target_lengths = batch["target_lengths"].to(self.device, non_blocking=True)  # [N]
            input_lengths = batch["input_lengths"].to(self.device, non_blocking=True)  # [N]
            batch_size = images.size(0)

            # Validate data integrity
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

                # Xhoose the appropriate dtype based on the GPU capability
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

                print(f"[epoch {epoch_idx + 1}] {progress} step {self.step} "
                      f"loss {batch_loss:.4f} avg {avg_loss:.4f} "
                      f"lr {lrs} {img_per_sec:.1f} img/s eta {eta_sec:.0f}s")

    @torch.inference_mode()
    def validation_loss(self) -> float:
        """Compute average CTC validation loss across the val set (DDP-safe).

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
        """Main training loop with early stopping and checkpointing."""

        early_stopper = EarlyStopper(self.cfg.early_stopping_patience, self.cfg.early_stopping_delta)

        for epoch in range(self.cfg.epochs):
            t0 = time.time()
            self._train_one_epoch(epoch)
            val_loss = self.validation_loss()
            early_stopper.register_epoch(val_loss)

            dt = time.time() - t0
            if _is_main_process():
                print(f" epoch {epoch + 1}/{self.cfg.epochs} val_loss {val_loss:.4f} time {dt:.1f}s"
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
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("medium")

    # Create the trainer and start training
    trainer = Trainer(CFG)
    trainer.fit()

    # Cleanup the distributed training if active
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
