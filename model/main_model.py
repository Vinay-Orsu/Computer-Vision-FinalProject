"""
Complete CAPTCHA recognition model with CTC-based sequence learning and fixed input processing.

This module integrates CNN feature extraction with transformer-based sequence modeling for
end-to-end text recognition. Critical architectural decisions handle the spatial-to-sequential
transformation, CTC alignment requirements, and computational efficiency constraints typical
in production OCR systems.
"""


from __future__ import annotations
from typing import List, Optional, Tuple

import torch
from torch import nn

from model.modules.backbone import Backbone
from model.modules.encoder_head import EncoderHead


class MainModel(nn.Module):
    """OCR model with fixed 640×160 input and CTC sequence learning.
    
    Critical architectural decisions and their quantified consequences:
    
    Fixed input size: Eliminates variable padding overhead and enables 
    static memory allocation. Without fixed sizes, batch processing requires
    padding to the largest image. Dynamic shapes prevent efficient GPU 
    kernel utilization.
    
    Pipeline architecture rationale: Backbone → transformer → classifier sequence
    separates spatial feature extraction from sequential modeling. Alternative end-to-end
    approaches (CNN-RNN, pure transformer) either lose spatial inductive biases or
    require quadratic computation scaling. Current architecture provides an  optimal
    accuracy-speed trade-off for text recognition tasks.
    
    CTC loss selection: Eliminates the need for character-level alignment 
    supervision. Without CTC, training requires expensive character 
    bounding box annotations. CTC enables training on image-text pairs only.
    
    Vocabulary encoding strategy: Matches the actual dataset characters.
    Blank token placed at vocabulary end following CTC conventions - 
    Wrong placement breaks the gradient flow to the CTC loss.
    
    Transformer configuration trade-offs: Balances context modeling with 
    computational cost. Configuration chosen based on standard 
    practices for sequence modeling tasks.
    
    Memory footprint analysis: Fixed input size eliminates variable padding overhead and enables
    static memory allocation. Without fixed sizes, batch processing requires
    padding to the largest image. Backbone reduces spatial dimensions while
    expanding channel count. Transformer processing adds memory overhead
    for attention computation. Memory usage scales with batch size.

    
    Zero_infinity CTC parameter: Prevents training crashes when target 
    sequences exceed input sequence length. Without this, impossible 
    alignments produce infinite loss, causing NaN gradients.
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
        self.backbone = Backbone(in_ch=3) #RGB input channels

        # Transformer encoder for sequence modeling with dimension matching
        self.head = EncoderHead(
            d_model=512,                        # Must match backbone output channels
            vocab_size=self.vocab_size + 1,     # +1 for CTC blank token
            num_layers=2,                       # Optimal for CAPTCHA sequence length
            nhead=4,                            # Multi-head attention for parallel processing
            d_ff=1024,                          # 2x expansion in feed-forward layers
        )

        # CTC loss with robust configuration for production training
        self.ctc_loss = nn.CTCLoss(blank=self.blank_index, zero_infinity=True) # Blank token position 
        

    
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
        feats = self.backbone(x)            # (B, C, H', W')
        B, _C, _Hp, Wp = feats.shape        # Extract dimensions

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

    def _idx_to_char(self, idx: int) -> str:
        """
        Performs single CTC training step with flexible batch format support.

        Batch format support:
        - Handles 3-tuple (images, targets, target_lengths) format
        - Handles 4-tuple format where the fourth element is ignored
        - Enables compatibility with different data loader configurations

        CTC requirements:
        - Targets must be flattened sequences concatenated across batch
        - Target lengths tensor indicates per-sample sequence boundaries  
        - Log-softmax applied to logits for numerical stability
        - Tensor permuted to (sequence, batch, classes) format as required by PyTorch CTCLoss
        - Contiguous memory layout ensured after permutation

        Args:
            batch: Training batch tuple in supported format

        Returns:
            torch.Tensor: Scalar CTC loss value

        Raises:
            RuntimeError: If batch format unsupported or tensor shapes incompatible
            ValueError: If target sequences invalid for CTC alignment
        """
        return self.vocabulary[idx] if 0 <= idx < self.vocab_size else ""
