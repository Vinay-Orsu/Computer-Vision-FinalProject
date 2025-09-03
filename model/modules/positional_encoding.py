"""Sinusoidal positional encoding for Transformer-style sequence models."""

import math
import torch

# Mostly taken from https://github.com/wzlxjtu/PositionalEncoding2D/blob/master/positionalembedding2d.py
class SinusoidalPositionalEncoding(torch.nn.Module):
    """
    Implements sinusoidal positional encoding as described in the
    "Attention is All You Need" (Vaswani et al.) paper.
    
    Args:
        d_model (int): The dimensionality of the model (embedding size).
        max_len (int): The maximum sequence length to precompute encodings for.
    """

    def __init__(self, d_model: int, max_len: int = 10000):
        super().__init__()

        # Create a tensor to hold positional encodings: shape (max_len, d_model)
        pe = torch.zeros(max_len, d_model)

        # Generate a column vector of positions [0, 1, 2, ..., max_len-1]
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)

        # Compute the denominator terms for the sinusoidal functions
        # Uses exponential decay to ensure different frequencies for each dimension
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))

        # Apply sine to even indices (0, 2, 4, ...) and cosine to odd indices (1, 3, 5, ...)
        pe[:, 0::2] = torch.sin(position * div_term) # Even dimensions
        pe[:, 1::2] = torch.cos(position * div_term) # Odd dimensions

        # Add batch dimension so pe has shape (1, max_len, d_model)
        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor):
        """
        Adds positional encodings to the input embeddings.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, d_model).
        
        Returns:
            torch.Tensor: The input tensor with positional encodings added.
        """
        T = x.size(1)
        return x + self.pe[:, :T, :]
