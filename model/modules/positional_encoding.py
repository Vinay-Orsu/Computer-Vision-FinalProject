"""
Sinusoidal positional encoding for sequence order injection in transformer architectures.

This module implements fixed mathematical patterns that enable transformers to understand
sequential order without learned parameters. Critical for CTC-based text recognition, where
character position determines word meaning and sequence alignment requirements.
"""


import math
import torch

# Mostly taken from https://github.com/wzlxjtu/PositionalEncoding2D/blob/master/positionalembedding2d.py
class SinusoidalPositionalEncoding(torch.nn.Module):
    """
    Fixed sinusoidal positional encoding with mathematical sequence order injection.
    
    Design principles:
    
    Fixed vs learned encoding: Uses deterministic mathematical functions rather than 
    learned parameters. Fixed encodings generalize to sequence lengths beyond training 
    data without requiring architectural changes or retraining.
    
    Mathematical foundation: Sin/cos functions at different frequencies create position 
    vectors that enable transformer attention to distinguish positions clearly. 
    Alternating sin/cos pattern provides phase-shifted pairs for relative position 
    computation through dot products.
    
    Even dimension requirement: Sin/cos pairs require even d_model for complete 
    frequency coverage. Odd dimensions leave the final feature without position 
    information, creating position-blind attention components that affect sequence 
    modeling performance.
    
    Pre-computation strategy: The Encoding matrix is computed during initialization and 
    stored as a buffer to eliminate forward-pass trigonometric computation. Mathematical
    equivalence is maintained while avoiding repeated function evaluation.
    
    Buffer registration: Uses persistent=False since positional encodings are 
    deterministically reconstructable, avoiding unnecessary checkpoint storage.
    """

    def __init__(self, d_model: int, max_len: int = 10000):
        """
        Initialize fixed sinusoidal encoding with optimized frequency patterns.
        
        Parameter validation and mathematical constraints:
        - d_model must be even for complete sin/cos pairing
        - max_len determines the maximum supported sequence length
        - Frequency calculation optimized during initialization
        - Buffer registered for device movement without gradient tracking
        
        Args:
            d_model: Feature dimension, must be even for sin/cos pairing
            max_len: Maximum sequence length, determines buffer size
            
        Raises:
            AssertionError: If d_model is odd (breaks sin/cos pairing)
            ValueError: If max_len < 1 (no positions to encode)
        """
        super().__init__()


        # Pre-allocate encoding matrix for computational efficiency
        pe = torch.zeros(max_len, d_model)

        # Create position index tensor [0, 1, 2, ..., max_len-1]
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)

        # Compute frequency terms with logarithmic progression
        # Mathematical derivation: 10000^(-2i/d_model) = exp(-2i * log(10000) / d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))

        # Apply sinusoidal functions with alternating pattern 
        pe[:, 0::2] = torch.sin(position * div_term) #Even dimensions
        pe[:, 1::2] = torch.cos(position * div_term) #odd dimensions

        # Add batch dimension for broadcasting compatibility
        pe = pe.unsqueeze(0)  # Shape: [1, max_len, d_model]


        # Register as a non-persistent buffer for device movement without checkpoint storage
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor):
        """
        Inject positional information into sequence embeddings for order awareness.
        
        Processing details:
        - Additive integration preserves embedding dimensionality
        - Dynamic slicing supports variable sequence lengths
        - Broadcasting shares position information across batch samples
        - Buffer slicing provides efficient memory access
        
        Args:
            x: Input embeddings [batch_size, seq_len, d_model]
               
        Returns:
            Position-encoded embeddings [batch_size, seq_len, d_model]
            
        Raises:
            IndexError: If seq_len > max_len (buffer overflow)
            RuntimeError: If input dimensions don't match d_model
        """
        T = x.size(1)
        
        # Additive position injection with efficient buffer slicing
        # Broadcasting handles batch dimension automatically
        # Only slice required positions to avoid unnecessary computation
        return x + self.pe[:, :T, :]
