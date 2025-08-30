# trainer_module.py
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import torch
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LRScheduler

from data.pytorch_loader import load_train_loaders, load_val_loaders
from model import lr_schedulers
from model.main_model import MainModel
from model.rlion_optimizer import RLion
from model.torch_util import count_parameters

# =========================
# Hardcoded training config
# =========================
@dataclass(frozen=True)
class TrainConfig:
    # data
    provided_root: str = "../data/data/cv_dataset"
    synth_root: str = "../data/data/synth_dataset"
    batch_size: int = 64
    num_workers: int = 8
    pin_memory: bool = True
    max_items: Optional[int] = None
    max_items_per_split: Optional[Dict[str, int]] = None
    seed: int = 123

    # optimization
    epochs: int = 500
    warmup_epochs: int = 5
    lr: float = 5e-5
    weight_decay: float = 0.025
    alpha: float = 50.0
    betas: Tuple[float, float] = (0.9, 0.999)
    grad_clip: float = 1.0
    amp: bool = True
    compile: bool = False
    min_lr_ratio: float = 0.1

    # logging and checkpoints
    log_interval: int = 50
    ckpt_dir: str = "checkpoints"
    resume_path: Optional[str] = None


CFG = TrainConfig()


# =========================
# Utilities
# =========================
def _save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, step: int, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)


def _load_checkpoint(path: str, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> int:
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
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


# =========================
# Trainer
# =========================
class Trainer:
    def __init__(self, cfg: TrainConfig = CFG, device: Optional[torch.device] = None) -> None:
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Build loaders from your helper
        train_loaders = load_train_loaders(
            provided_root=cfg.provided_root,
            synth_root=cfg.synth_root,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
            max_items=cfg.max_items,
            max_items_per_split=cfg.max_items_per_split,
            seed=cfg.seed,
        )
        val_loaders = load_val_loaders(
            provided_root=cfg.provided_root,
            synth_root=cfg.synth_root,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
            max_items=cfg.max_items,
            max_items_per_split=cfg.max_items_per_split,
            seed=cfg.seed,
        )

        # Prefer concatenated loaders if both sources exist
        self.train_loader = train_loaders.get("both_concat") or train_loaders.get("provided_p2") or train_loaders.get("synthetic_p4")
        self.val_loader = val_loaders.get("both_concat") or val_loaders.get("provided_p2") or val_loaders.get("synthetic_p4")

        if self.train_loader is None:
            raise RuntimeError("No training data loader available. Check dataset roots and content.")

        if self.val_loader is None:
            raise RuntimeError("No validation data loader available. Check dataset roots and content.")

        # Model
        self.model = MainModel(
            lr=cfg.lr,
            total_epochs=cfg.epochs,
            warmup_epochs=cfg.warmup_epochs,
            weight_decay=cfg.weight_decay,
            alpha=cfg.alpha,
            betas=cfg.betas,
        ).to(self.device)

        if cfg.compile and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)  # type: ignore[attr-defined]

        print(f"Trainable params: {count_parameters(self.model):,}")

        # Optimizer and LR schedule
        self.optimizer = RLion(
            self.model.parameters(),
            lr=cfg.lr,
            betas=cfg.betas,
            alpha=cfg.alpha,
            weight_decay=cfg.weight_decay,
            bias_correction=True,
        )

        self.scheduler = _build_scheduler(self.optimizer, steps_per_epoch=len(self.train_loader), cfg=cfg)
        self.scaler = GradScaler() if cfg.amp else None

        # Step and optional resume
        self.step = 0
        if cfg.resume_path:
            try:
                self.step = _load_checkpoint(cfg.resume_path, self.model, self.optimizer)
                print(f"Resumed from {cfg.resume_path} at step {self.step}")
            except Exception as e:
                print(f"Failed to load checkpoint: {e}")

    def _train_one_epoch(self) -> None:
        self.model.train()
        for batch in self.train_loader:
            # Your collate returns a dict
            images = batch["images"].to(self.device)                # [N, C, H, W]
            targets = batch["targets"].to(self.device)              # [sum(T_i,)]
            target_lengths = batch["target_lengths"].to(self.device)  # [N]
            input_lengths = batch["input_lengths"].to(self.device)    # [N]

            self.optimizer.zero_grad(set_to_none=True)

            if self.cfg.amp:
                assert self.scaler is not None
                with autocast():
                    # Use the model's training step function that expects a tuple
                    loss = self.model.ctc_step((images, targets, target_lengths, input_lengths))
                self.scaler.scale(loss).backward()
                if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss = self.model.ctc_step((images, targets, target_lengths, input_lengths))
                loss.backward()
                if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.optimizer.step()

            self.step += 1
            if self.scheduler is not None:
                self.scheduler.step()

            if self.step % self.cfg.log_interval == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                print(f"step {self.step}  loss {loss.item():.4f}  lr {lr:.6g}")

    @torch.no_grad()
    def evaluate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        total_count = 0

        for batch in self.val_loader:
            images = batch["images"].to(self.device)
            targets = batch["targets"].to(self.device)
            target_lengths = batch["target_lengths"].to(self.device)
            input_lengths = batch["input_lengths"].to(self.device)

            # Get logits and input lengths from the model if available, else use provided input_lengths
            logits, model_input_lengths = self.model.logits_and_lengths(images, input_lengths)  # type: ignore[arg-type]
            log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)  # [T, N, V]
            loss = self.model.ctc_loss(log_probs, targets, model_input_lengths, target_lengths)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_count += batch_size

        return total_loss / max(1, total_count)

    def fit(self) -> None:
        for epoch in range(self.cfg.epochs):
            t0 = time.time()
            self._train_one_epoch()
            val_loss = self.evaluate()
            dt = time.time() - t0
            print(f"epoch {epoch + 1}/{self.cfg.epochs}  val_loss {val_loss:.4f}  time {dt:.1f}s")

            ckpt_path = os.path.join(self.cfg.ckpt_dir, f"model_step{self.step}.pt")
            _save_checkpoint(self.model, self.optimizer, self.step, ckpt_path)


if __name__ == "__main__":
    trainer = Trainer(CFG)
    trainer.fit()
