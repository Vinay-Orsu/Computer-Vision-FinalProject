import math
import torch

# Mostly taken from https://github.com/wzlxjtu/PositionalEncoding2D/blob/master/positionalembedding2d.py
class SinusoidalPositionalEncoding(torch.nn.Module):
    """
    sinusoidal positional encoding - adds position info to sequence embeddings
    uses fixed sin/cos patterns, no trainable parameters
    helps the transformer understand the sequence order
    """
    def __init__(self, d_model: int, max_len: int = 10000):
        """
        Initialize the SinusoidalPositionalEncoding module.
        Args:
            d_model (int): Dimension of the model (must be even).
            max_len (int): Maximum length of the input sequences. Default is 10000.
        """
        super().__init__()
        # create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        # compute frequency terms for sin/cos
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        # apply sin to even indices, cos to odd indices
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, T, C)
        # register as buffer so it moves with the model but isn't trained
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor):
        # add positional encoding to input embeddings
        # x shape: (batch_size, seq_len, d_model)
        # returns: x + positional_encoding for the sequence length
        T = x.size(1) # get actual sequence length
        return x + self.pe[:, :T, :] # add pos encoding up to sequence length
