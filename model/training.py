# trainer_module.py
from __future__ import annotations

import os
import time
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple, Dict
from dotenv import load_dotenv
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
    provided_root: str = os.getenv("PROVIDED_ROOT", "./data/cv_dataset")
    synth_root: str = os.getenv("SYNTH_ROOT", "./data/synth_dataset")
    batch_size: int = int(os.getenv("BATCH_SIZE", "80"))
    num_workers: int = int(os.getenv("NUM_WORKERS", "8"))
    pin_memory: bool = True
    max_items: Optional[int] = None
    max_items_per_split: Optional[Dict[str, int]] = None
    seed: int = 123

    # optimization
    epochs: int = 50
    warmup_epochs: int = 5

    # independent learning rates
    lr_backbone: float = 3e-4
    lr_encoder_head: float = 1e-3

    weight_decay: float = 0.0025
    alpha: float = 50.0
    betas: Tuple[float, float] = (0.9, 0.999)
    grad_clip: float = 1.0
    amp: bool = True
    compile: bool = True
    min_lr_ratio: float = 0.1

    # logging and checkpoints
    log_interval: int = int(os.getenv("LOG_INTERVAL", "200"))
    ckpt_dir: str = os.getenv("CKPT_DIR", "../checkpoints")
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


def _dist_is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def _get_rank() -> int:
    return dist.get_rank() if _dist_is_initialized() else 0


def _is_main_process() -> bool:
    return _get_rank() == 0


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Leave numpy and random to your data code if needed


# =========================
# Trainer
# =========================
class Trainer:
    def __init__(self, cfg: TrainConfig = CFG) -> None:
        self.cfg = cfg

        # Distributed init
        self.distributed = False
        world_size_env = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size_env > 1:
            # Use env:// rendezvous with torchrun or Slurm torch.distributed launcher
            dist.init_process_group(backend="nccl", timeout=torch.timedelta(hours=2))
            self.distributed = True
            self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(self.local_rank)
        else:
            self.local_rank = 0

        _seed_everything(cfg.seed)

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
        base_train_loader = (
            train_loaders.get("both_concat")
            or train_loaders.get("provided_p2")
            or train_loaders.get("synthetic_p4")
        )
        base_val_loader = (
            val_loaders.get("both_concat")
            or val_loaders.get("provided_p2")
            or val_loaders.get("synthetic_p4")
        )

        if base_train_loader is None:
            raise RuntimeError("No training data loader available. Check dataset roots and content.")

        if base_val_loader is None:
            raise RuntimeError("No validation data loader available. Check dataset roots and content.")

        # Wrap with DistributedSampler when distributed
        if self.distributed:
            train_sampler = DistributedSampler(base_train_loader.dataset, shuffle=True, drop_last=False)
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
            drop_last=False,
            collate_fn=train_collate,
            # persistent_workers=getattr(base_train_loader, "persistent_workers", True),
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
            # persistent_workers=getattr(base_val_loader, "persistent_workers", True),
            persistent_workers=True,
            prefetch_factor=4,
        )

        # Model
        raw_model = MainModel().to(self.device)

        # torch.compile can be finicky with DDP on some clusters
        if cfg.compile and hasattr(torch, "compile") and not self.distributed:
            raw_model = torch.compile(raw_model, mode="reduce-overhead", fullgraph=True)

        if self.distributed:
            self.model = torch.nn.parallel.DistributedDataParallel(
                raw_model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=False,
            )
            self.model_without_ddp = self.model.module
        else:
            self.model = raw_model
            self.model_without_ddp = raw_model
        self.model_without_ddp = self.model_without_ddp.to(memory_format=torch.channels_last)

        if _is_main_process():
            print(f"Trainable params: {count_parameters(self.model_without_ddp):,}")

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

        # LR schedule applies to all param groups
        self.scheduler = _build_scheduler(self.optimizer, steps_per_epoch=len(self.train_loader), cfg=cfg)
        self.scaler = (torch.amp.GradScaler("cuda") if (cfg.amp and self.device.type == "cuda") else None)

        # Step and optional resume
        self.step = 0
        if cfg.resume_path:
            try:
                self.step = _load_checkpoint(cfg.resume_path, self.model_without_ddp, self.optimizer)
                if _is_main_process():
                    print(f"Resumed from {cfg.resume_path} at step {self.step}")
            except Exception as e:
                if _is_main_process():
                    print(f"Failed to load checkpoint: {e}")

        if self.distributed:
            # Keep ranks in sync after potential resume
            dist.barrier()

    def _train_one_epoch(self, epoch_idx: int) -> None:
        # For shuffling to differ across epochs in distributed mode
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

            assert targets.min().item() >= 0 and targets.max().item() < self.model_without_ddp.vocab_size
            assert target_lengths.sum().item() == targets.numel()
            assert (target_lengths > 0).all()

            self.optimizer.zero_grad(set_to_none=True)

            if self.cfg.amp:
                device_type = "cuda" if self.device.type == "cuda" else "cpu"
                assert self.scaler is not None or device_type != "cuda"

                scale_before = self.scaler.get_scale() if self.scaler is not None else None

                dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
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
                    loss.backward()
                    if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                    self.optimizer.step()
                    did_step = True
            else:
                loss = self.model_without_ddp.ctc_step((images, targets, target_lengths, input_lengths))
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

            if _is_main_process() and (self.step % self.cfg.log_interval == 0 or bidx == num_batches):
                now = time.time()
                elapsed = now - last_log_time
                last_log_time = now
                # log both lrs
                lrs = [pg["lr"] for pg in self.optimizer.param_groups]
                # lr_str = " / ".join(f"{lr:.6g}" for lr in lrs)
                avg_loss = running_loss / max(1, batch_count)
                it_per_sec = (self.cfg.log_interval * 1.0) / max(1e-6, elapsed) if self.step % self.cfg.log_interval == 0 else (bidx / max(1e-6, now - epoch_start))
                img_per_sec = it_per_sec * batch_size
                progress = f"{bidx}/{num_batches} ({100.0 * bidx / max(1, num_batches):.1f}%)"
                epoch_elapsed = now - epoch_start
                remaining_batches = num_batches - bidx
                eta_sec = (epoch_elapsed / max(1, bidx)) * remaining_batches

                # with torch.no_grad():
                #     feats = self.model_without_ddp.backbone(images)
                #     t = feats.shape[-1]
                #     max_l = int(target_lengths.max())
                #     logits_dbg, feat_len_dbg = self.model_without_ddp.logits_and_lengths(images, input_lengths)
                #     probs_dbg = logits_dbg.softmax(dim=-1)
                #     mean_p_blank = probs_dbg[..., self.model_without_ddp.blank_index].mean().item()
                #     w_p = logits_dbg.size(1)
                #     ratio = (feat_len_dbg.float() / w_p).mean().item()

                #     # NEW: show greedy prediction for the first image in the batch
                #     pred_text_0 = self._ctc_greedy_text(logits_dbg[0], int(feat_len_dbg[0].item()))
                #     # Optional: show target for the first sample
                #     tgt_text_0 = self._decode_target0(targets, target_lengths)

                # print(
                #     f"[epoch {epoch_idx + 1}] {progress}  "
                #     f"step {self.step}  loss {batch_loss:.4f}  avg {avg_loss:.4f}  "
                #     f"lr(backbone/head) {lr_str}  {img_per_sec:.1f} img/s  eta {eta_sec:.0f}s  "
                #     f"Blanks: p_blank={mean_p_blank:.3f}  Wp={w_p}  mean(feat_len/Wp)={ratio:.3f}  "
                #     f"Windows: T={t} with max_l={max_l}. Too small: {t < max(2*max_l, max_l + 4)}  "
                #     f"| pred[0]={pred_text_0}  target[0]={tgt_text_0}"
                # )

                print(f"[epoch {epoch_idx+1}] {progress} step {self.step} "
                        f"loss {batch_loss:.4f} avg {avg_loss:.4f} "
                        f"lr {lrs} {img_per_sec:.1f} img/s eta {eta_sec:.0f}s")


    @torch.inference_mode()
    def evaluate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        total_count = 0

        for batch in self.val_loader:
            images = batch["images"].to(self.device, non_blocking=True).to(memory_format=torch.channels_last)
            targets = batch["targets"].to(self.device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(self.device, non_blocking=True)
            input_lengths = batch["input_lengths"].to(self.device, non_blocking=True)

            logits, model_input_lengths = self.model_without_ddp.logits_and_lengths(images, input_lengths)  # type: ignore[arg-type]
            log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)  # [T, N, V]
            loss = self.model_without_ddp.ctc_loss(log_probs.float(), targets, model_input_lengths, target_lengths)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_count += batch_size

        if self.distributed:
            t = torch.tensor([total_loss, total_count], dtype=torch.float64, device=self.device)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            total_loss, total_count = t[0].item(), int(t[1].item())

        return total_loss / max(1, total_count)

    def fit(self) -> None:
        for epoch in range(self.cfg.epochs):
            t0 = time.time()
            self._train_one_epoch(epoch)
            val_loss = self.evaluate()
            dt = time.time() - t0
            if _is_main_process():
                print(f"epoch {epoch + 1}/{self.cfg.epochs}  val_loss {val_loss:.4f}  time {dt:.1f}s")
                ckpt_path = os.path.join(self.cfg.ckpt_dir, f"model_step{self.step}.pt")
                _save_checkpoint(self.model_without_ddp, self.optimizer, self.step, ckpt_path)
        if self.distributed:
            dist.barrier()

    # DEBUG

    def _ctc_greedy_text(self, logits_row: torch.Tensor, valid_len: int) -> str:
        """
        logits_row: [W, V] for a single sample
        valid_len: number of valid time steps from logits_and_lengths
        Returns a human readable prediction if possible, else the list of ids.
        """
        blank = int(getattr(self.model_without_ddp, "blank_index", 0))
        # Argmax per frame
        pred_ids = logits_row[:valid_len].argmax(dim=-1).tolist()
        # CTC collapse
        collapsed = []
        prev = None
        for idx in pred_ids:
            if idx != prev and idx != blank:
                collapsed.append(idx)
            prev = idx

        # Try to turn ids into text if the model exposes a decoder or mapping
        decode_fn = getattr(self.model_without_ddp, "decode_tokens", None)
        if callable(decode_fn):
            try:
                return decode_fn(collapsed)
            except Exception:
                pass

        idx_to_token = getattr(self.model_without_ddp, "idx_to_token", None)
        if idx_to_token is not None:
            try:
                return "".join(idx_to_token[i] for i in collapsed)
            except Exception:
                pass

        # Fallback to raw ids
        return str(collapsed)

    def _decode_target0(self, targets: torch.Tensor, target_lengths: torch.Tensor) -> str:
        t0 = int(target_lengths[0].item())
        tgt_ids = targets[:t0].tolist()
        idx_to_token = getattr(self.model_without_ddp, "idx_to_token", None)
        if idx_to_token is not None:
            try:
                return "".join(idx_to_token[i] for i in tgt_ids)
            except Exception:
                pass
        return str(tgt_ids)


if __name__ == "__main__":    
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("medium")

    trainer = Trainer(CFG)
    trainer.fit()

    # Optional cleanup
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
