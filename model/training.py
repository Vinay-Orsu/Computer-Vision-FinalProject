# trainer_module.py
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

# New imports for distributed and sampling
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
torch.backends.cudnn.benchmark = True

from data.pytorch_loader import load_train_loaders, load_val_loaders
from model import lr_schedulers
from model.main_model import MainModel
from model.rlion_optimizer import RLion

# suppress specific noisy upstream warnings (Transformer nested tensor)
warnings.filterwarnings(
    "ignore",
    message=".*enable_nested_tensor is True, but self.use_nested_tensor is False.*",
    category=UserWarning,
    module="torch.nn.modules.transformer",
)
#training congfiguration with the environment variable support
@dataclass(frozen=True)
class TrainConfig:
    # data
    provided_root: str = os.getenv("PROVIDED_ROOT", "./data/cv_dataset")
    synth_root: str = os.getenv("SYNTH_ROOT", "./data/synth_dataset")
    batch_size: int = int(os.getenv("BATCH_SIZE", "80"))
    num_workers: int = int(os.getenv("NUM_WORKERS", "8"))
    pin_memory: bool = True

    #training hyperparameters
    epochs: int = 150
    warmup_epochs: int = 10
    #early stopping configuration
    # 5 epoch early stopping patience.
    early_stopping_patience: int = 10
    # Any improvement is good.
    early_stopping_delta: float = 0.0

    # separate learning rates for both backbone vs head 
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
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)


def _load_checkpoint(path: str, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> int:
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except Exception as e:
            # Param group mismatch between old single-lr optimizer and new two-group optimizer
            print(f"Warning: could not load optimizer state from checkpoint due to: {e}")
    return int(ckpt.get("step", 0))


def _build_scheduler(optimizer: torch.optim.Optimizer, steps_per_epoch: int, cfg: TrainConfig) -> LRScheduler:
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
    return dist.is_available() and dist.is_initialized()


def _get_rank() -> int:
    return dist.get_rank() if _dist_is_initialized() else 0


def _is_main_process() -> bool:
    return _get_rank() == 0

# main trainer class which handles model training, with validation and checkpointing
class Trainer:
    def __init__(self, cfg: TrainConfig = CFG) -> None:
        self.cfg = cfg

        #setup distributed training if multiple GPUs detected
        self.distributed = False
        world_size_env = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size_env > 1:
            #initialize distributed training with NCCL backend
            dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=24))
            self.distributed = True
            self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(self.local_rank)
        else:
            self.local_rank = 0
         #setup device
        if torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device("cuda", self.local_rank)
        else:
            self.device = torch.device("cpu")

        # load training and validation datasets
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

        # Prefer concatenated loaders if both sources are available
        base_train_loader = train_loaders.get("both_concat")
        base_val_loader = val_loaders.get("both_concat")

        if base_train_loader is None:
            raise RuntimeError("No training data loader available. Check dataset roots and content.")

        if base_val_loader is None:
            raise RuntimeError("No validation data loader available. Check dataset roots and content.")

        #setup the distributed samplers if needed,
        if self.distributed:
            train_sampler = DistributedSampler(base_train_loader.dataset, shuffle=True, drop_last=True)
            val_sampler = DistributedSampler(base_val_loader.dataset, shuffle=False, drop_last=False)
        else:
            train_sampler = None
            val_sampler = None

        # Rebuild loaders to attach sampler while keeping original settings
        # Keep collate_fn if your helpers defined a custom one
        train_collate = getattr(base_train_loader, "collate_fn", None)
        val_collate = getattr(base_val_loader, "collate_fn", None)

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

        # setup model
        raw_model = MainModel().to(self.device)

        if self.distributed:
            #convert to sync batch normalization for the distributed training
            raw_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)

        # compile model for performance
        if cfg.compile and hasattr(torch, "compile") and not self.distributed:
            raw_model = torch.compile(raw_model, mode="max-autotune-no-cudagraphs", fullgraph=False, dynamic=True)

        if self.distributed:
            #wrap with the DistributedDataParallel
            self.model = torch.nn.parallel.DistributedDataParallel(
                raw_model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                broadcast_buffers=False,  # since we use SyncBN
                find_unused_parameters=False,
            )
            self.model_without_ddp = self.model.module
        else:
            self.model = raw_model
            self.model_without_ddp = raw_model
        # use channels_last memory format for better performance
        self.model_without_ddp = self.model_without_ddp.to(memory_format=torch.channels_last)

        if _is_main_process():
            print(f"Trainable params: {sum(p.numel() for p in self.model_without_ddp.parameters() if p.requires_grad) :,}")

        # Optimizer with two param groups: backbone and head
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

        # learning rate scheduler applies to all parameter groups
        self.scheduler = _build_scheduler(self.optimizer, steps_per_epoch=len(self.train_loader), cfg=cfg)
        #mixed precision scaler for cuda
        self.scaler = (torch.amp.GradScaler("cuda") if (cfg.amp and self.device.type == "cuda") else None)

        #training step counter
        self.step = 0
        if cfg.resume_path:
            try:
                self.step = _load_checkpoint(cfg.resume_path, self.model_without_ddp, self.optimizer)
                if _is_main_process():
                    print(f"Resumed from {cfg.resume_path} at step {self.step}")
            except Exception as e:
                if _is_main_process():
                    print(f"Failed to load checkpoint: {e}")
        #sync all processes after potential resume
        if self.distributed:
            # Keep ranks in sync after potential resume
            dist.barrier()

    def _train_one_epoch(self, epoch_idx: int) -> None:
        #set epoch for distributed sampler to ensure different shuffling after each epoch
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
            # Your collate returns a dict
            images = batch["images"].to(self.device, non_blocking=True).to(memory_format=torch.channels_last)                # [N, C, H, W]
            targets = batch["targets"].to(self.device, non_blocking=True)              # [sum(T_i,)]
            target_lengths = batch["target_lengths"].to(self.device, non_blocking=True)  # [N]
            input_lengths = batch["input_lengths"].to(self.device, non_blocking=True)    # [N]
            batch_size = images.size(0)
            
            #validate data integrity
            assert targets.min().item() >= 0 and targets.max().item() < self.model_without_ddp.vocab_size
            assert target_lengths.sum().item() == targets.numel()
            assert (target_lengths > 0).all()

            self.optimizer.zero_grad(set_to_none=True)
             #mixed precision training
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
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)

                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    scale_after = self.scaler.get_scale()
                    overflowed = scale_after < scale_before if scale_before is not None else False
                    did_step = not overflowed
                else:
                    #no scaler (CPU training)
                    loss.backward()
                    if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                    self.optimizer.step()
                    did_step = True
            else:
                #no mixed precision
                loss = self.model_without_ddp.ctc_step((images, targets, target_lengths, input_lengths))
                loss.backward()
                if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.optimizer.step()
                did_step = True

            self.step += 1

            #update the learning rate scheduler
            if self.scheduler is not None and did_step:
                self.scheduler.step()

            # Running stats for better logging
            batch_loss = loss.item()
            running_loss += batch_loss * batch_size
            batch_count += batch_size

            if _is_main_process() and (self.step % self.cfg.log_interval == 0 or bidx == num_batches):
                now = time.time()
                elapsed = now - last_log_time
                last_log_time = now
                lrs = [pg["lr"] for pg in self.optimizer.param_groups]
                avg_loss = running_loss / max(1, batch_count)
                it_per_sec = (self.cfg.log_interval * 1.0) / max(1e-6, elapsed) if self.step % self.cfg.log_interval == 0 else (bidx / max(1e-6, now - epoch_start))
                img_per_sec = it_per_sec * batch_size
                progress = f"{bidx}/{num_batches} ({100.0 * bidx / max(1, num_batches):.1f}%)"
                epoch_elapsed = now - epoch_start
                remaining_batches = num_batches - bidx
                eta_sec = (epoch_elapsed / max(1, bidx)) * remaining_batches

                print(f"[epoch {epoch_idx+1}] {progress} step {self.step} "
                        f"loss {batch_loss:.4f} avg {avg_loss:.4f} "
                        f"lr {lrs} {img_per_sec:.1f} img/s eta {eta_sec:.0f}s")


    @torch.inference_mode()
    def validation_loss(self) -> float:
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
         #aggregate the results across all the processes in distributed learning
        if self.distributed:
            t = torch.tensor([total_loss, total_count], dtype=torch.float64, device=self.device)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            total_loss, total_count = t[0].item(), int(t[1].item())

        return total_loss / max(1, total_count)

    def fit(self) -> None:
        #main training loop with the early stopping
        early_stopper = EarlyStopper(self.cfg.early_stopping_patience, self.cfg.early_stopping_delta)

        for epoch in range(self.cfg.epochs):
            t0 = time.time()
            #train for one epoch
            self._train_one_epoch(epoch)
            #validate after grace period
            val_loss = self.validation_loss()
            early_stopper.register_epoch(val_loss)

            dt = time.time() - t0
            if _is_main_process():
                print(f" epoch {epoch+1}/{self.cfg.epochs} val_loss {val_loss:.4f} time {dt:.1f}s"
                      f" best {early_stopper.best:.4f} "
                      f" bad_epochs {early_stopper.bad_epochs}/{early_stopper.patience}")
                 #save the checkpoint
                ckpt_path = os.path.join(self.cfg.ckpt_dir, f"model_step{self.step}.pt")
                _save_checkpoint(self.model_without_ddp, self.optimizer, self.step, ckpt_path)
            #check early stopping   
            if early_stopper.should_stop():
                print("Early stopping activated.")
                break
         #sync processes after each epoch
        if self.distributed:
            dist.barrier()

if __name__ == "__main__":
    #enable the tensor core optimization
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("medium")

    #create the trainer and start training
    trainer = Trainer(CFG)
    trainer.fit()

    #cleanup the distributed training if active
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
