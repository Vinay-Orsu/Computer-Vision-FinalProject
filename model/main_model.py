from __future__ import annotations
from typing import List, Optional, Tuple

import torch
from torch import nn

from model.modules.backbone import Backbone
from model.modules.encoder_head import EncoderHead


class MainModel(nn.Module):
    """
    Main OCR model for captcha recognition.
    Fixed input size: W=640, H=160.

    Pipeline:
      Backbone -> Height-collapsed Transformer Encoder -> Linear to |V|+1.
      Training with CTC loss.
    """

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
        # Use the extra class at index |V| as the CTC blank by default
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
        """
        Forward pass from images to logits.
        Returns logits with shape (B, T, C) where C = |V| + 1.
        """
        feats = self.backbone(x)  # (B, C, H', W')
        logits = self.head(feats, key_padding_mask=None)  # (B, T, C)
        return logits

    def logits_and_lengths(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute logits and uniform per-sample sequence lengths from the feature map.
        Since inputs are fixed size, all lengths equal the feature width Wp.
        """
        feats = self.backbone(x)                       # (B, C, H', W')
        B, _C, _Hp, Wp = feats.shape
        logits = self.head(feats, key_padding_mask=None)  # (B, T=Wp, C)
        lengths = torch.full((B,), Wp, dtype=torch.long, device=x.device)
        return logits, lengths

    def ctc_step(self, batch):
        """
        Compute CTC loss for a batch.
        Batch formats supported:
          - (images, targets, target_lengths)
          - (images, targets, target_lengths, _ignored_input_widths)
        The fourth element, if present, is ignored because all inputs are fixed size.
        """
        if len(batch) == 3:
            x, targets, target_lengths = batch
        else:
            x, targets, target_lengths, _ = batch  # input widths ignored

        logits, model_input_lengths = self.logits_and_lengths(x)
        # CTCLoss expects input shape (T, N, C)
        log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2).contiguous()
        return self.ctc_loss(log_probs, targets, model_input_lengths, target_lengths)

    def _idx_to_char(self, idx: int) -> str:
        if 0 <= idx < self.vocab_size:
            return self.vocabulary[idx]
        return ""
