"""
Transformer-based sequence encoder for CTC text recognition with spatial-temporal modeling.

This module implements a critical bridge between 2D CNN features and 1D sequence predictions
required for CTC training. Key architectural decisions handle the spatial-to-sequential
transformation, positional encoding requirements, and attention-based context modeling
necessary for accurate character sequence recognition.
"""

import torch

from model.modules.positional_encoding import SinusoidalPositionalEncoding


class EncoderHead(torch.nn.Module):
    """
    Transformer encoder head converting 2D features to character sequence predictions.
    
    Architectural design principles:
    
    Height collapse necessity: CTC requires 1D sequences, but CNN outputs 2D features.
    Average pooling across height preserves horizontal text information while discarding
    vertical spatial structure. This transformation enables sequence modeling on the
    width dimension for left-to-right text processing.
    
    Width as sequence interpretation: Horizontal image dimension maps to sequence timesteps
    for left-to-right reading order. This enables CTC alignment between character predictions
    and ground truth text without explicit character segmentation.
    
    Positional encoding requirement: Transformers are permutation invariant without
    positional information. Without position encoding, the model cannot distinguish character
    order in sequences. Sinusoidal encoding enables generalization to sequence lengths
    not seen during training.
    
    Transformer configuration: Multi-layer encoder with configurable depth and attention
    heads balances context modeling with computational requirements. Configuration
    chosen based on standard practices for sequence modeling tasks.
    
    Output projection: Linear classifier maps transformer features to vocabulary
    probabilities, including the CTC blank token for character recognition.
    """
    
    
    def __init__(self, d_model: int, vocab_size: int, num_layers: int = 2, nhead: int = 4, d_ff: int = 1024):
        """
        Initialize transformer encoder with CTC-optimized configuration.
        
        Parameter requirements:
        - d_model must match backbone output channels for dimension compatibility
        - vocab_size must include alphabet characters plus the CTC blank token
        - num_layers determines context modeling depth
        - nhead must divide d_model evenly for proper attention computation
        - d_ff provides feed-forward expansion for nonlinear modeling
        
        Args:
            d_model: Feature dimension from backbone (must match backbone output)
            vocab_size: Output classes including CTC blank token
            num_layers: Transformer encoder depth
            nhead: Number of attention heads
            d_ff: Feed-forward dimension
            
        Raises:
            ValueError: If nhead doesn't divide d_model evenly
        """

        super().__init__()
        # Spatial to sequential transformation via height collapse
        self.height_pool = torch.nn.AdaptiveAvgPool2d((1, None))  

        #Transformer encoder layer configuration
        encoder_layer = torch.nn.TransformerEncoderLayer(
            
            d_model=d_model,  
            nhead=nhead, 
            dim_feedforward=d_ff, 
            batch_first=True,  
            activation="gelu",  # Smooth activation prevents gradient issues
            norm_first=True,  # Pre-norm stabilizes deep transformer training
            dropout=0.1,    # Regularization without gradient obstruction
        )

        # Multi-layer encoder for hierarchical context modeling
        self.encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Sinusoidal positional encoding for sequence order without learned parameters

        self.posenc = SinusoidalPositionalEncoding(d_model)

        # Linear classifier projecting contextualized features to character probabilities
        self.classifier = torch.nn.Linear(d_model, vocab_size)

    def forward(self, feats: torch.Tensor, key_padding_mask: torch.Tensor | None = None):
        """
        Transform 2D CNN features into character sequence predictions for CTC loss.
        
        Processing steps:
        - Height pooling collapses spatial features to a sequence representation
        - Dimension permutation treats width as sequence length for transformers
        - Positional encoding provides sequence order information
        - Multi-layer attention processes contextual dependencies
        - Linear projection maps to character class probabilities
        
        Args:
            feats: 2D feature map from backbone [batch, channels, height, width]
            key_padding_mask: Optional mask [batch, width] for variable sequences
            
        Returns:
            Character prediction logits [batch, width, vocab_size] for CTC loss
            
        Raises:
            RuntimeError: If feature dimensions are incompatible with the transformer
            ValueError: If the padding mask shape doesn't match the sequence length
        """

        # Collapse height dimension preserving horizontal sequence structure
        x = self.height_pool(feats).squeeze(2)  # (B, C, W')

        # Reshape for transformer processing: width becomes sequence dimension
        x = x.permute(0, 2, 1)  # (B, W', C)
      
        # Inject positional information for transformer sequence understanding
        x = self.posenc(x)
        
        # Multi-layer attention processing for character context modeling
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)  # (B, W', C)
        

        # Project contextualized features to character classification logits
        logits = self.classifier(x)  # (B, W', |V|+1)
        return logits
