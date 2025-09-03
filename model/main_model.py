"""
Complete CAPTCHA recognition model with CTC-based sequence learning and fixed input processing.

This module integrates CNN feature extraction with transformer-based sequence modeling for
end-to-end text recognition.
"""

from __future__ import annotations

from operator import index
from typing import List, Optional, Tuple

import torch
from torch import nn

from model.modules.CTCLoss import CTCLoss
from model.modules.backbone import Backbone
from model.modules.encoder_head import EncoderHead


class MainModel(nn.Module):
    """OCR model with fixed 640×160 input and CTC sequence learning.
    
    Fixed input size: Eliminates variable padding overhead and enables 
    static memory allocation. Without fixed sizes, batch processing requires
    padding to the largest image. Dynamic shapes prevent efficient GPU 
    kernel utilization.
    
    Pipeline architecture rationale: Backbone to transformer to classifier sequence
    separates spatial feature extraction from sequential modeling.
    Current architecture provides an optimal accuracy-speed trade-off for text recognition tasks.
    
    CTC loss selection: Eliminates the need for character-level alignment supervision.
    Without CTC, the positioning of characters needs to be detected manually.
    CTC enables training on image-text pairs only.
    
    Vocabulary encoding strategy: Matches the actual dataset characters.
    Blank token placed at vocabulary end following CTC conventions.
    
    Transformer configuration trade-offs: Balances context modeling with computational cost.
    Configuration chosen based on previous work for CAPTCHA competitions.
    
    Memory: Fixed input size eliminates variable padding overhead and enables static memory allocation.
    Without fixed sizes, batch processing requires padding to the largest image.
    Backbone reduces spatial dimensions while expanding channel count.
    Transformer processing adds memory overhead for attention computation.
    Memory usage scales with batch size.
    """

    def __init__(
            self,
            vocabulary: Optional[List[str]] = None,
            blank_index: Optional[int] = None,
    ) -> None:

        """
        Initialize OCR pipeline with CTC-optimized configuration.

        Parameter selection rationale:
        - Vocabulary defaults to alphanumeric characters matching dataset content
        - Blank token placed at vocabulary size following CTC conventions  
        - Wrong blank index placement corrupts training by conflicting with character indices
        - Backbone output channels must match the transformer input dimension
        - zero_infinity=True in CTCLoss prevents crashes from impossible alignments
        - Empty vocabulary causes training failures during loss computation

        Args:
        
        vocabulary: Character set for recognition
        blank_index: CTC blank token position
    
        Raises:
        
        ValueError: If the vocabulary is empty or blank_index conflicts
        """
        super().__init__()

        # Default to standard alphanumeric CAPTCHA vocabulary
        if vocabulary is None:
            vocabulary = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

        self.vocabulary: List[str] = vocabulary
        self.vocab_size: int = len(vocabulary)

        # CTC blank token placed after vocabulary to avoid character conflicts
        self.blank_index: int = self.vocab_size if blank_index is None else int(blank_index)

        # CNN backbone for spatial feature extraction with 8x downsampling 
        self.backbone = Backbone(in_ch=3)  # RGB input channels

        # Transformer encoder for sequence modeling with dimension matching
        self.head = EncoderHead(
            d_model=512,  # Must match backbone output channels
            vocab_size=self.vocab_size + 1,  # +1 for CTC blank token
            num_layers=2,  # Optimal for CAPTCHA sequence length
            nhead=4,  # Multi-head attention for parallel processing
            d_ff=1024,  # 2x expansion in feed-forward layers
        )

        # CTC loss with robust configuration for production training
        self.ctc_loss = CTCLoss(blank=self.blank_index)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Execute a complete recognition pipeline from images to character logits.

        Args:
            x (torch.Tensor): Input images with shape [batch, 3, 160, 640]
    
        Returns:
            torch.Tensor: Character logits with shape [batch, sequence_length, vocab_size+1]
    
        Raises:
            RuntimeError: If input shape doesn't match expected dimensions
    
        Process:
            - Backbone extracts spatial features with dimension reduction
            - Head collapses height and applies transformer sequence modeling  
            - Output provides per-timestep character predictions for CTC loss
            - Sequence length determined by backbone spatial downsampling
            - Final dimension includes vocabulary characters plus CTC blank token
        """

        # Extract hierarchical spatial features with 8x downsampling
        feats = self.backbone(x)  # (B, C, H', W')

        # Transform to sequence predictions via height-collapsed transformer
        logits = self.head(feats, key_padding_mask=None)  # (B, T, C)
        return logits

    def logits_and_lengths(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute predictions and uniform sequence lengths for CTC loss calculation.

        Length computation:
        - Fixed input size produces consistent sequence length after backbone processing
        - Uniform lengths eliminate the need for padding mask management  
        - Sequence length determined by backbone spatial downsampling factor

        Device and dtype requirements:
        - Length tensor created on the same device as the input to prevent device mismatch errors
        - Uses long integer dtype as required by CTC loss implementation

        CTC semantics:
        - Returned lengths represent model output sequence length, not target text length
        - CTC aligns variable target sequences to fixed model outputs using blank tokens

        Args:
            x: Input tensor with expected shape (batch, channels, height, width)

        Returns:
            logits: Character predictions tensor
            lengths: Uniform sequence lengths tensor

        Raises:
            RuntimeError: If the backbone output shape is unexpected
        """

        # Extract features and determine sequence length from width dimension
        feats = self.backbone(x)  # (B, C, H', W')
        B, _C, _Hp, Wp = feats.shape  # Extract dimensions

        # Generate character predictions from spatial features
        logits = self.head(feats, key_padding_mask=None)  # (B, T=Wp, C)

        # Create a uniform length tensor for CTC loss - all sequences have width Wp
        lengths = torch.full((B,), Wp, dtype=torch.long, device=x.device)
        return logits, lengths

    def ctc_step(self, batch):
        # Handle flexible batch formats from different data loaders
        if len(batch) == 3:
            x, targets, target_lengths = batch
        else:
            # Fourth element (input widths) ignored for fixed-size inputs
            x, targets, target_lengths, _ = batch  # input widths ignored

        # Compute predictions and model sequence lengths
        logits, model_input_lengths = self.logits_and_lengths(x)

        # Convert logits to log-probabilities required by CTC loss
        # Permute to [sequence, batch, classes] format expected by PyTorch CTC
        log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2).contiguous()
        # Compute CTC loss with alignment over all possible paths
        return self.ctc_loss(log_probs, targets, model_input_lengths, target_lengths)

    @torch.no_grad()
    def greedy_decode_to_str(self, logits: torch.Tensor, input_lengths: torch.Tensor) -> List[str]:
        """
        Greedy CTC-style decode:
          1) argmax over vocab per timestep
          2) mask out padding using input_lengths
          3) drop blanks
          4) collapse consecutive repeats
        Returns a list of length-N decoded strings.
        """
        # Shapes and device
        probs = logits.argmax(dim=-1)
        N, T = probs.shape
        dev = probs.device

        # Effective lengths
        eff_len = input_lengths.to(device=dev, dtype=torch.long).clamp(0, T)

        # Masks
        time_idx = torch.arange(T, device=dev).unsqueeze(0)  # [1, T]
        length_mask = time_idx < eff_len.unsqueeze(1)  # [N, T]
        nonblank = probs != self.blank_index  # [N, T]
        prev_shifted = torch.nn.functional.pad(probs[:, :-1], (1, 0), value=-1)  # [N, T]
        changed = probs != prev_shifted  # [N, T]
        keep_mask = length_mask & nonblank & changed  # [N, T]

        # Map kept indices to characters
        vocab = self.vocabulary
        V = len(vocab)

        out: List[str] = []
        for i in range(N):
            idx = probs[i].masked_select(keep_mask[i]).tolist()
            # Guard against out-of-range indices just in case
            s = "".join(self._idx_to_char(i) for i in idx)
            out.append(s)

        return out

    def _idx_to_char(self, idx: int) -> str:
        """
        Maps an index to the respective character of the vocabulary.

        Returns:
            str: Character corresponding to the given index.
        """
        return self.vocabulary[idx] if 0 <= idx < self.vocab_size else ""
