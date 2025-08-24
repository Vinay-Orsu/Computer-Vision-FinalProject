import math
import torch

# Mostly taken from https://github.com/wzlxjtu/PositionalEncoding2D/blob/master/positionalembedding2d.py
class SinusoidalPositionalEncoding(torch.nn.Module):
    """
    Standard sinusoidal positional encoding (no learned parameters).
    Adds pe to input.
    """
    def __init__(self, d_model: int, max_len: int = 10000):
        """
        Initialize the SinusoidalPositionalEncoding module.
        Args:
            d_model (int): Dimension of the model (must be even).
            max_len (int): Maximum length of the input sequences. Default is 10000.
        """
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, T, C)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor):
        # x: (B, T, C)
        T = x.size(1)
        return x + self.pe[:, :T, :]