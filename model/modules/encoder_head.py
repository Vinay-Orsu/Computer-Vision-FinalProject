"""Transformer encoder head for CTC text recognition."""

import torch

from model.modules.positional_encoding import SinusoidalPositionalEncoding


class EncoderHead(torch.nn.Module):
    """
    Turns 2D CNN features into per-timestep logits for CTC.

    Pipeline:
    1) Collapse height via average pooling -> a width-length sequence.
    2) Add sinusoidal positional encodings.
    3) Run a Transformer encoder (pre-norm, GELU).
    4) Project to vocabulary logits (incl. CTC blank).

    Shapes:
        Input : (B, C=d_model, H, W)
        Output: (B, W, vocab_size)

    Args:
        d_model: Channel dimension; must match the backbone output.
        vocab_size: Number of classes, including CTC blank.
        num_layers: Transformer encoder depth.
        nhead: Attention heads; must divide d_model.
        d_ff: Feed-forward inner size.
    """

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        num_layers: int = 2,
        nhead: int = 4,
        d_ff: int = 1024,
    ):
        super().__init__()

        # Collapse height -> 1 while keeping width (sequence length) unchanged.
        self.height_pool = torch.nn.AdaptiveAvgPool2d((1, None))

        # Transformer encoder layer configuration
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_ff,
            batch_first=True,  # Use (B, T, C)
            activation="gelu",
            norm_first=True,
            dropout=0.1,
        )

        # Multi-layer encoder for hierarchical context modeling
        self.encoder = torch.nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.posenc = SinusoidalPositionalEncoding(d_model)
        self.classifier = torch.nn.Linear(d_model, vocab_size)

    def forward(
        self, feats: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ):
        """
        Args:
            feats: CNN feature map of shape (B, C, H, W) with C == d_model.
            key_padding_mask: Optional boolean mask of shape (B, W),
                True for padded (ignored) positions along the width dimension.

        Returns:
            Logits of shape (B, W, vocab_size).
        """

        # Collapse height dimension preserving horizontal sequence structure
        x = self.height_pool(feats).squeeze(2)  # (B, C, W')

        # Reshape for transformer processing: width becomes sequence dimension
        x = x.permute(0, 2, 1)  # (B, W', C)

        # Inject positional information for transformer sequence understanding
        x = self.posenc(x)

        # Multi-layer attention processing for character context modeling
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)  # (B, W', C)

        # Project contextualize∂d features to character classification logits
        logits = self.classifier(x)  # (B, W', |V|+1)
        return logits
