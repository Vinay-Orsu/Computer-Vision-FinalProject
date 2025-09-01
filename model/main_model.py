from __future__ import annotations
from typing import List, Optional, Tuple

import torch
from torch import nn

from model.modules.backbone import Backbone
from model.modules.encoder_head import EncoderHead


class MainModel(nn.Module):
    #Main OCR model for captcha recognition.
    #ResNet + Triplet Attention + Deformable Conv backbone
    #-> Height-collapsed Transformer Encoder (2 layers, 4 heads)
    #-> Linear projection to 36 + 1 classes with CTC loss.

    #Expected batch formats (flexible):
      #1) (images, targets, target_lengths)
        #- images: float tensor (B, 3, H, W)
        #- targets: 1D concatenated LongTensor of all labels in batch
         #- target_lengths: LongTensor (B,)
      #2) (images, targets, target_lengths, input_widths)
         #- input_widths: LongTensor (B,) original image widths before any resizing if you want per sample lengths

    #If input_widths is not provided, input lengths are inferred from the feature map width.


    def __init__(
        self,
        vocabulary: Optional[List[str]] = None,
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

    # -------------------------
    # Forward and helpers
    # -------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        #Forward pass from images to logits.
        #Returns logits with shape (B, T, C) where C = |V| + 1.

        feats = self.backbone(x)
        logits = self.head(feats, key_padding_mask=None)
        return logits

    def _compute_key_padding_mask(self, input_lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        #Returns mask (B, T) with True in padded positions.
        rng = torch.arange(max_len, device=input_lengths.device).unsqueeze(0)  # (1, T)
        return rng >= input_lengths.unsqueeze(1)  # (B, T)

    def logits_and_lengths(
        self,
        x: torch.Tensor,
        input_widths: Optional[torch.Tensor] = None,
        downsample: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        #Compute logits and per sample input lengths from images.
        #If input_widths is None, assumes uniform length from feature map width.
        #Returns (logits, feat_lengths).
        feats = self.backbone(x)  # (B, 512, H', W')
        B, _C, _Hp, Wp = feats.shape

        feat_lengths: torch.Tensor
        key_padding_mask: Optional[torch.Tensor]

        if input_widths is not None:
            iw = input_widths.to(device=x.device, dtype=torch.long).clamp_min(1)
            # Auto-detect: feature lengths vs pixel widths
            if torch.max(iw) <= Wp:
                # Already feature lengths, do NOT divide again
                feat_lengths = iw
            else:
                # Pixel widths, convert to feature lengths
                feat_lengths = torch.div(iw + (downsample - 1), downsample, rounding_mode="floor").clamp_min(1)
            key_padding_mask = self._compute_key_padding_mask(feat_lengths, Wp)
        else:
            feat_lengths = torch.full((B,), Wp, dtype=torch.long, device=x.device)
            key_padding_mask = None

        logits = self.head(feats, key_padding_mask=key_padding_mask)  # (B, Wp, C)
        if logits.shape[-1] != self.vocab_size + 1:
            raise ValueError(
                f"Head must output |V|+1 classes. Got {logits.shape[-1]}, expected {self.vocab_size + 1}."
            )
        return logits, feat_lengths

    # -------------------------
    # Public API used by training code
    # -------------------------
    def ctc_step(self, batch):
        if len(batch) == 3:
            x, targets, target_lengths = batch
            logits, model_input_lengths = self.logits_and_lengths(x, None)
        else:
            x, targets, target_lengths, input_lengths = batch
            logits, model_input_lengths = self.logits_and_lengths(x, None)
            model_input_lengths = input_lengths  # use dataloader’s feature lengths

        log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)
        return self.ctc_loss(log_probs.float(), targets, model_input_lengths, target_lengths)


    @torch.no_grad()
    def greedy_decode(self, x: torch.Tensor) -> List[str]:
        #Greedy decoding of logits to strings for a batch.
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