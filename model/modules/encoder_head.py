import torch

from model.modules.positional_encoding import SinusoidalPositionalEncoding


class EncoderHead(torch.nn.Module):
    """
    - Height collapse via average pooling
    - Permute to (B, W', C)
    - Add sinusoidal pos enc
    - 2-layer TransformerEncoder (nhead=4, dim_feedforward=1024)
    - Linear classifier to |V|+1 (blank)
    """
    def __init__(self, d_model: int, vocab_size: int, num_layers: int = 2, nhead: int = 4, d_ff: int = 1024):
        """
        Initialize the EncoderHead module.
        Args:
            d_model (int): Dimension of the model (input channels from backbone).
            vocab_size (int): Size of the vocabulary (+1 for blank).
            num_layers (int): Number of Transformer encoder layers. Default is 2.
            nhead (int): Number of attention heads. Default is 4.
            d_ff (int): Dimension of the feedforward network. Default is 1024.
        """
        super().__init__()
        self.height_pool = torch.nn.AdaptiveAvgPool2d((1, None))  # keep width, collapse height
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_ff,
            batch_first=True,
            activation="gelu",
            norm_first=True,
            dropout=0.1,
        )
        self.encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.posenc = SinusoidalPositionalEncoding(d_model)
        self.classifier = torch.nn.Linear(d_model, vocab_size)

    def forward(self, feats: torch.Tensor, key_padding_mask: torch.Tensor | None = None):
        """
        Forward pass of the EncoderHead.
        Args:
            feats (torch.Tensor): Input feature map of shape (B, C, H', W').
            key_padding_mask (torch.Tensor, optional): Padding mask of shape (B, W'). 
            Returns:
                torch.Tensor: Logits of shape (B, W', |V|+1)."""
        # feats: (B, C, H', W') -> height collapse
        x = self.height_pool(feats).squeeze(2)  # (B, C, W')
        x = x.permute(0, 2, 1)  # (B, W', C)
        x = self.posenc(x)
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)  # (B, W', C)
        logits = self.classifier(x)  # (B, W', |V|+1)
        return logits