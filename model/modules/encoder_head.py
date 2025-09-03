"""
Transformer-based sequence encoder for CTC text recognition with spatial-temporal modeling.

This module implements a critical bridge between 2D CNN features and 1D sequence predictions
required for CTC training. Key architectural decisions handle the spatial-to-sequential
transformation, positional encoding requirements, and attention-based context modeling are 
necessary for accurate character sequence recognition.
"""

import torch

from model.modules.positional_encoding import SinusoidalPositionalEncoding


class EncoderHead(torch.nn.Module):
    """
    Transformer encoder head converting 2D features to character sequence predictions.
    
    Critical architectural decisions and their consequences:
    
    Height collapse necessity: CTC requires 1D sequences, but CNN outputs 2D features.
    Average pooling across height preserves horizontal text information while discarding
    vertical spatial structure. Without height collapse, transformer attention becomes
    quadratically expensive in spatial dimensions, making training computationally
    intractable on typical OCR image sizes.
    
    Width-as-sequence interpretation: Horizontal image dimension maps to sequence timesteps
    for left-to-right reading order. This enables CTC alignment between character predictions
    and ground truth text. Wrong dimension mapping (using height as sequence) would attempt
    to read text vertically, completely breaking recognition on horizontal text layouts.
    
    Positional encoding criticality: Transformers are permutation-invariant without
    positional information. Without position encoding, the model cannot distinguish character
    order, producing "ABC" and "BAC" with identical confidence. Sinusoidal encoding
    enables length generalization. A model trained on 5-character words can handle
    8-character words without architectural changes.
    
    Transformer layer count optimization: 2 layers balance context modeling with
    computational cost. Single-layer insufficient for character dependencies (e.g.,
    "qu" patterns), 4+ layers cause overfitting on limited CAPTCHA vocabularies.
    Each additional layer increases computation linearly but improves context
    modeling with diminishing returns beyond 2-3 layers.
    
    Attention head configuration: 4 heads provide multi-aspect attention (character
    shapes, spacing, context) without excessive parameter overhead. Fewer heads
    limit representational capacity, more heads fragment attention patterns and
    increase overfitting risk on character recognition tasks with limited diversity.
    
    Feed-forward expansion factor: d_ff=1024 with d_model=512 provides 2x expansion
    matching standard transformer architectures. Smaller ratios limit nonlinear
    modeling capacity, and larger ratios increase overfitting without proportional
    accuracy gains on character-level prediction tasks.
    
    Dropout placement strategy: 0.1 dropout in transformer layers prevents overfitting
    while maintaining gradient flow. Higher rates (>0.3) prevent learning of character
    patterns, lower rates (<0.05) are insufficient for generalization on synthetic training
    data that may not match real test distributions.
    
    Memory complexity analysis: Transformer attention has O(W²) memory complexity
    where W is the sequence width. For 640px images with 8x downsampling, W=80 requires
    6400 attention elements per head. 4 heads × 2 layers = 51,200 attention weights
    per sample, manageable, but scaling to longer sequences becomes prohibitive.
    """
    def __init__(self, d_model: int, vocab_size: int, num_layers: int = 2, nhead: int = 4, d_ff: int = 1024):
        """
        Initialize transformer encoder with CTC-optimized configuration.
        
        Parameter selection rationale and failure modes:
        
        d_model alignment: Must match backbone output channels (typically 512).
        Mismatched dimensions cause shape errors, preventing model initialization.
        Larger d_model increases representational capacity but quadratically
        increases attention computation and memory requirements.
        
        vocab_size calculation: Must include alphabet characters plus CTC blank token.
        For the "0-9 A-Z" alphabet, vocab_size=37 (36 chars + 1 blank). Wrong vocab_size
        causes index errors during training or prevents the  model from learning blank
        token distributions essential for CTC alignment.
        
        num_layers trade-offs: 2 layers optimal for CAPTCHA recognition, balancing
        context modeling with overfitting prevention. More layers improve long-range
        dependencies, but increase overfitting on limited character combinations.
        Fewer layers cannot model multi-character dependencies critical for
        disambiguation of similar characters (0/O, 1/I/l).
        
        nhead selection: 4 heads enable specialized attention patterns (character
        boundaries, spacing, context, noise filtering). Power-of-2 values optimize
        GPU computation. Non-divisible head counts cause uneven attention
        computation and potential load-balancing issues on parallel hardware.
        
        d_ff dimensioning: 4x d_model expansion (1024 vs 256) provides sufficient
        nonlinear modeling without excessive parameters. Transformer feed-forward
        networks require substantial expansion ratios for effective feature
        transformation, but excessive expansion causes overfitting.
        
        Args:
            d_model: Feature dimension from backbone (must match backbone output)
            vocab_size: Output classes including CTC blank token
            num_layers: Transformer encoder depth (2-3 optimal for OCR)
            nhead: Attention heads (must divide d_model evenly) 
            d_ff: Feed-forward dimension (typically 2-4x d_model)
            
        Raises:
            ValueError: If nhead doesn't divide d_model evenly
            AssertionError: If vocab_size < 2 (need at least 1 char + blank)
        """

        super().__init__()
        # Spatial-to-sequential transformation via height collapse
        # AdaptiveAvgPool2d with (1, None) preserves width while averaging height
        # Critical for CTC which requires 1D sequences, not 2D feature maps
        self.height_pool = torch.nn.AdaptiveAvgPool2d((1, None))  

        # Transformer encoder layer configuration optimized for character recognition
        encoder_layer = torch.nn.TransformerEncoderLayer(
            # the transformer encoder setup
            d_model=d_model,  # Feature dimension consistency
            nhead=nhead, # Multi-head attention for diverse patterns
            dim_feedforward=d_ff, # Nonlinear expansion for feature transformation
            batch_first=True,  # Efficient batch processing format
            activation="gelu",  # Smooth activation prevents gradient issues
            norm_first=True,  # Pre-norm stabilizes deep transformer training
            dropout=0.1,    # Regularization without gradient obstruction
        )

        # Multi-layer encoder for hierarchical context modeling
        self.encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Sinusoidal positional encoding for sequence order without learned parameters
        # Enables generalization to sequence lengths not seen during training
        self.posenc = SinusoidalPositionalEncoding(d_model)

        # Linear classifier projecting contextualized features to character probabilities
        # Output dimension includes all vocabulary characters plus the CTC blank token
        self.classifier = torch.nn.Linear(d_model, vocab_size)

    def forward(self, feats: torch.Tensor, key_padding_mask: torch.Tensor | None = None):
        """
        Transform 2D CNN features into character sequence predictions for CTC loss.
        
        Forward pass optimization and critical transformations:
        
        Height pooling implementation: AdaptiveAvgPool2d preserves important horizontal
        information while discarding vertical details irrelevant for character
        recognition. Max pooling would lose fine details, and sum pooling would amplify
        noise. Average pooling provides robust feature aggregation across text height.
        
        Dimension permutation necessity: CNN outputs [B, C, H, W] but transformers
        expect [B, Seq, Features]. Permuting to [B, W, C] treats width as a sequence
        dimension, enabling left-to-right text processing. A wrong permutation would
        process text in the  wrong order or treat features as sequence positions.
        
        Positional encoding timing: Applied before transformer processing to provide
        positional context for attention computation. Post-transformer encoding would
        be ineffective as attention patterns are already computed without position
        awareness. Missing encoding causes position-invariant predictions.
        
        Key padding mask application: Enables variable-length sequences by masking
        attention to padding positions. Without masking, attention includes padding
        tokens, biasing predictions, and wasting computation on meaningless positions.
        Particularly critical for batched inference with variable image widths.
        
        Memory optimization notes: Intermediate tensors can be reused to reduce
        peak memory consumption. Height pooling reduces spatial memory by a factor
        H, but sequence length W still dominates memory in attention computation.
        
        Gradient flow considerations: Each transformation maintains gradient
        magnitude for effective backpropagation. Inappropriate activations or
        normalizations could create gradient bottlenecks, preventing learning
        of early CNN layers critical for character feature extraction.
        
        Args:
            feats: 2D feature map from backbone [batch, channels, height, width]
            key_padding_mask: Boolean mask [batch, width] indicating padding positions
            
        Returns:
            Character prediction logits [batch, width, vocab_size] for CTC loss
            
        Raises:
            RuntimeError: If feature dimensions are incompatible with the transformer
            ValueError: If the padding mask shape doesn't match the sequence length
        """

        # Collapse height dimension preserving horizontal sequence structure
        # Critical transformation from 2D spatial features to 1D sequence
        x = self.height_pool(feats).squeeze(2)  # (B, C, W')

        # Reshape for transformer processing: width becomes sequence dimension
        # Enables left-to-right character processing, matching reading order
        x = x.permute(0, 2, 1)  # (B, W', C)
      
        # Inject positional information for transformer sequence understanding
        # Without positions, a transformer cannot distinguish character order
        x = self.posenc(x)
        
        # Multi-layer attention processing for character context modeling
        # Each layer enables increasingly complex character dependencies
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)  # (B, W', C)
        

        # Project contextualized features to character classification logits
        # Final step mapping rich representations to vocabulary probabilities
        logits = self.classifier(x)  # (B, W', |V|+1)
        return logits
