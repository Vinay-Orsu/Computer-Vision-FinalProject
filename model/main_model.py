from __future__ import annotations
from typing import List, Optional, Tuple

import torch
from torch import nn

from model.modules.backbone import Backbone
from model.modules.encoder_head import EncoderHead


class MainModel(nn.Module):
    """
    ResNet + Triplet Attention + Deformable Conv backbone
    -> Height-collapsed Transformer Encoder (2 layers, 4 heads)
    -> Linear projection to 36 + 1 classes with CTC loss.

    Expected batch formats (flexible):
      1) (images, targets, target_lengths)
         - images: float tensor (B, 3, H, W)
         - targets: 1D concatenated LongTensor of all labels in batch
         - target_lengths: LongTensor (B,)
      2) (images, targets, target_lengths, input_widths)
         - input_widths: LongTensor (B,) original image widths before any resizing if you want per sample lengths

    If input_widths is not provided, input lengths are inferred from the feature map width.
    """

    def __init__(
        self,
        lr: float = 5e-5,
        vocabulary: Optional[List[str]] = None,
        total_epochs: int = 500,
        warmup_epochs: int = 5,
        weight_decay: float = 0.025,
        alpha: float = 50.0,
        betas: Tuple[float, float] = (0.9, 0.999),
        blank_index: Optional[int] = None,
    ) -> None:
        super().__init__()

        if vocabulary is None:
            vocabulary = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

        self.vocabulary: List[str] = vocabulary
        self.vocab_size: int = len(vocabulary)
        self.blank_index: int = self.vocab_size if blank_index is None else int(blank_index)

        # Backbone and encoder head
        self.backbone = Backbone(in_ch=3)
        self.head = EncoderHead(
            d_model=512,
            vocab_size=self.vocab_size + 1,  # +1 for blank
            num_layers=2,
            nhead=4,
            d_ff=1024,
        )

        # Loss
        self.ctc_loss = nn.CTCLoss(blank=self.blank_index, zero_infinity=True)

        # Optim config that will be consumed by the trainer
        self.lr = lr
        self.total_epochs = int(total_epochs)
        self.warmup_epochs = int(warmup_epochs)
        self.weight_decay = float(weight_decay)
        self.alpha = float(alpha)
        self.betas = tuple(betas)

    # -------------------------
    # Forward and helpers
    # -------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass from images to logits.
        Returns logits with shape (B, T, C) where C = |V| + 1.
        """
        feats = self.backbone(x)
        logits = self.head(feats, key_padding_mask=None)
        return logits

    def _compute_key_padding_mask(self, input_lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        """Returns mask (B, T) with True in padded positions."""
        rng = torch.arange(max_len, device=input_lengths.device).unsqueeze(0)  # (1, T)
        return rng >= input_lengths.unsqueeze(1)  # (B, T)

    def logits_and_lengths(
        self,
        x: torch.Tensor,
        input_widths: Optional[torch.Tensor] = None,
        downsample: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute logits and per sample input lengths from images.
        If input_widths is None, assumes uniform length from feature map width.
        Returns (logits, feat_lengths).
        """
        feats = self.backbone(x)  # (B, 512, H', W')
        B, _C, _Hp, Wp = feats.shape

        if input_widths is not None:
            # ceil(input_width / downsample)
            feat_lengths = torch.div(input_widths + (downsample - 1), downsample, rounding_mode="floor")
            feat_lengths = torch.clamp(feat_lengths, min=1)
            key_padding_mask = self._compute_key_padding_mask(feat_lengths, Wp)
        else:
            feat_lengths = torch.full((B,), Wp, dtype=torch.long, device=x.device)
            key_padding_mask = None

        logits = self.head(feats, key_padding_mask=key_padding_mask)  # (B, W', C)
        if logits.shape[-1] != self.vocab_size + 1:
            raise ValueError(
                f"Head must output |V|+1 classes. Got {logits.shape[-1]}, expected {self.vocab_size + 1}."
            )
        return logits, feat_lengths

    # -------------------------
    # Public API used by training code
    # -------------------------
    def ctc_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
    ) -> torch.Tensor:
        """Compute CTC loss for one batch. Supports 3 or 4 tuple batches."""
        if len(batch) == 3:
            x, targets, target_lengths = batch
            input_widths = None
        elif len(batch) == 4:
            x, targets, target_lengths, input_widths = batch
        else:
            raise ValueError("Batch must be (images, targets, target_lengths) or (images, targets, target_lengths, input_widths)")

        logits, input_lengths = self.logits_and_lengths(x, input_widths)
        log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)  # (T, B, C)
        loss = self.ctc_loss(log_probs, targets, input_lengths, target_lengths)
        return loss

    @torch.no_grad()
    def greedy_decode(self, x: torch.Tensor) -> List[str]:
        """Greedy decoding of logits to strings for a batch."""
        logits, _ = self.logits_and_lengths(x)
        preds = logits.argmax(dim=-1)  # (B, T)
        results: List[str] = []
        for row in preds:
            collapsed = torch.unique_consecutive(row)
            keep = collapsed != self.blank_index
            tokens = collapsed[keep].tolist()
            results.append("".join(self._idx_to_char(t) for t in tokens))
        return results

    def _idx_to_char(self, idx: int) -> str:
        return "" if idx < 0 or idx >= self.vocab_size else self.vocabulary[idx]