# trainer_module.py
from __future__ import annotations

import os
import time
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import torch
from torch import nn
from torch.optim.lr_scheduler import LRScheduler

from data.pytorch_loader import load_train_loaders, load_val_loaders
from model import lr_schedulers
from model.main_model import MainModel
from model.rlion_optimizer import RLion
from model.torch_util import count_parameters

# Suppress specific noisy upstream warnings (Transformer nested tensor)
warnings.filterwarnings(
    "ignore",
    message=".*enable_nested_tensor is True, but self.use_nested_tensor is False.*",
    category=UserWarning,
    module="torch.nn.modules.transformer",
)

# =========================
# Hardcoded training config
# =========================
@dataclass(frozen=True)
class TrainConfig:
    # data
    provided_root: str = "../data/data/cv_dataset"
    synth_root: str = "../data/data/synth_dataset"
    batch_size: int = 32
    num_workers: int = 8
    pin_memory: bool = True
    max_items: Optional[int] = None
    max_items_per_split: Optional[Dict[str, int]] = None
    seed: int = 123

    # optimization
    epochs: int = 10
    warmup_epochs: int = 1

    # independent learning rates
    lr_backbone: float = 3e-4
    lr_head: float = 1e-3

    weight_decay: float = 1e-4
    alpha: float = 50.0
    betas: Tuple[float, float] = (0.9, 0.999)
    grad_clip: float = 1.0
    amp: bool = True
    compile: bool = True
    min_lr_ratio: float = 0.1

    # logging and checkpoints
    log_interval: int = 10
    ckpt_dir: str = "../checkpoints"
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


# =========================
# Trainer
# =========================
class Trainer:
    def __init__(self, cfg: TrainConfig = CFG) -> None:
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
        self.model = MainModel().to(self.device)

        if cfg.compile and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)  # type: ignore[attr-defined]

        print(f"Trainable params: {count_parameters(self.model):,}")

        # Optimizer with two param groups: backbone and head
        param_groups = [
            {
                "params": self.model.backbone.parameters(),
                "lr": cfg.lr_backbone,
                "weight_decay": cfg.weight_decay,
                "alpha": cfg.alpha,
                "betas": cfg.betas,
            },
            {
                "params": self.model.head.parameters(),
                "lr": cfg.lr_head,
                "weight_decay": cfg.weight_decay,
                "alpha": cfg.alpha,
                "betas": cfg.betas,
            },
        ]
        self.optimizer = RLion(param_groups, bias_correction=True)

        # LR schedule applies to all param groups
        self.scheduler = _build_scheduler(self.optimizer, steps_per_epoch=len(self.train_loader), cfg=cfg)
        self.scaler = (torch.amp.GradScaler("cuda") if (cfg.amp and self.device.type == "cuda") else None)

        # Step and optional resume
        self.step = 0
        if cfg.resume_path:
            try:
                self.step = _load_checkpoint(cfg.resume_path, self.model, self.optimizer)
                print(f"Resumed from {cfg.resume_path} at step {self.step}")
            except Exception as e:
                print(f"Failed to load checkpoint: {e}")

    def _train_one_epoch(self, epoch_idx: int) -> None:
        self.model.train()
        running_loss = 0.0
        batch_count = 0
        num_batches = len(self.train_loader)
        epoch_start = time.time()
        last_log_time = epoch_start

        print(f"Epoch {epoch_idx + 1}/{self.cfg.epochs} - batches: {num_batches}")

        for bidx, batch in enumerate(self.train_loader, start=1):
            # Your collate returns a dict
            images = batch["images"].to(self.device)                # [N, C, H, W]
            targets = batch["targets"].to(self.device)              # [sum(T_i,)]
            target_lengths = batch["target_lengths"].to(self.device)  # [N]
            input_lengths = batch["input_lengths"].to(self.device)    # [N]
            batch_size = images.size(0)

            assert targets.min().item() >= 0 and targets.max().item() < self.model.vocab_size
            assert target_lengths.sum().item() == targets.numel()
            assert (target_lengths > 0).all()

            self.optimizer.zero_grad(set_to_none=True)

            if self.cfg.amp:
                device_type = "cuda" if self.device.type == "cuda" else "cpu"
                assert self.scaler is not None or device_type != "cuda"
                scale_before = self.scaler.get_scale() if self.scaler is not None else None
                with torch.amp.autocast(device_type):
                    loss = self.model.ctc_step((images, targets, target_lengths, input_lengths))
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                    if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    scale_after = self.scaler.get_scale()
                    overflowed = scale_after < scale_before
                    did_step = not overflowed
                else:
                    loss.backward()
                    if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                    self.optimizer.step()
                    did_step = True
            else:
                loss = self.model.ctc_step((images, targets, target_lengths, input_lengths))
                loss.backward()
                if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.optimizer.step()
                did_step = True

            self.step += 1
            if self.scheduler is not None and did_step:
                self.scheduler.step()

            # Running stats for better logging
            batch_loss = loss.item()
            running_loss += batch_loss * batch_size
            batch_count += batch_size

            if self.step % self.cfg.log_interval == 0 or bidx == num_batches:
                now = time.time()
                elapsed = now - last_log_time
                last_log_time = now
                # log both lrs
                lrs = [pg["lr"] for pg in self.optimizer.param_groups]
                lr_str = " / ".join(f"{lr:.6g}" for lr in lrs)
                avg_loss = running_loss / max(1, batch_count)
                it_per_sec = (self.cfg.log_interval * 1.0) / max(1e-6, elapsed) if self.step % self.cfg.log_interval == 0 else (bidx / max(1e-6, now - epoch_start))
                img_per_sec = it_per_sec * batch_size
                progress = f"{bidx}/{num_batches} ({100.0 * bidx / max(1, num_batches):.1f}%)"
                epoch_elapsed = now - epoch_start
                remaining_batches = num_batches - bidx
                eta_sec = (epoch_elapsed / max(1, bidx)) * remaining_batches

                with torch.no_grad():
                    feats = self.model.backbone(images)
                    t = feats.shape[-1]
                    max_l = int(target_lengths.max())

                with torch.no_grad():
                    logits_dbg, feat_len_dbg = self.model.logits_and_lengths(images, input_lengths)
                    probs_dbg = logits_dbg.softmax(dim=-1)
                    mean_p_blank = probs_dbg[..., self.model.blank_index].mean().item()

                    # Check that provided lengths match feature width
                    Wp = logits_dbg.size(1)  # sequence length used by head
                    # if your dataloader gave original pixel widths, expect approx ceil(width/8); if it gave feature lengths expect equality
                    ratio = (feat_len_dbg.float() / Wp).mean().item()

                print(
                    f"[epoch {epoch_idx + 1}] {progress}  "
                    f"step {self.step}  loss {batch_loss:.4f}  avg {avg_loss:.4f}  "
                    f"lr(backbone/head) {lr_str}  {img_per_sec:.1f} img/s  eta {eta_sec:.0f}s  "
                    f"Blanks: p_blank={mean_p_blank:.3f}  Wp={Wp}  mean(feat_len/Wp)={ratio:.3f}  "
                    f"Windows: T={t} with max_l={max_l}. Too small: {t < max(2*max_l, max_l + 4)}  "
                )

    @torch.inference_mode()
    def evaluate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        total_count = 0

        for batch in self.val_loader:
            images = batch["images"].to(self.device)
            targets = batch["targets"].to(self.device)
            target_lengths = batch["target_lengths"].to(self.device)
            input_lengths = batch["input_lengths"].to(self.device)

            logits, model_input_lengths = self.model.logits_and_lengths(images, input_lengths)  # type: ignore[arg-type]
            log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)  # [T, N, V]
            loss = self.model.ctc_loss(log_probs.float(), targets, model_input_lengths, target_lengths)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_count += batch_size

        return total_loss / max(1, total_count)

    def fit(self) -> None:
        for epoch in range(self.cfg.epochs):
            t0 = time.time()
            self._train_one_epoch(epoch)
            val_loss = self.evaluate()
            dt = time.time() - t0
            print(f"epoch {epoch + 1}/{self.cfg.epochs}  val_loss {val_loss:.4f}  time {dt:.1f}s")

            ckpt_path = os.path.join(self.cfg.ckpt_dir, f"model_step{self.step}.pt")
            _save_checkpoint(self.model, self.optimizer, self.step, ckpt_path)


if __name__ == "__main__":
    trainer = Trainer(CFG)
    trainer.fit()
