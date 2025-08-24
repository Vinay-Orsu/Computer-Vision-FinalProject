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
        super().__init__()
        self.height_pool = torch.nn.AdaptiveAvgPool2d((1, None))  # keep width, collapse height
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_ff,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.posenc = SinusoidalPositionalEncoding(d_model)
        self.classifier = torch.nn.Linear(d_model, vocab_size + 1)  # +1 for blank

    def forward(self, feats: torch.Tensor, key_padding_mask: torch.Tensor | None = None):
        # feats: (B, C, H', W') -> height collapse
        x = self.height_pool(feats).squeeze(2)  # (B, C, W')
        x = x.permute(0, 2, 1)  # (B, W', C)
        x = self.posenc(x)
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)  # (B, W', C)
        logits = self.classifier(x)  # (B, W', |V|+1)
        return logits