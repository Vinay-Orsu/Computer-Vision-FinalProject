import torch

from model.modules.positional_encoding import SinusoidalPositionalEncoding


class EncoderHead(torch.nn.Module):
    # transformer-based sequence modeling head for OCR
    # takes 2D features from backbone and outputs character predictions
    # process: height collapse >> positional encoding >> transformer >> classifier
    def __init__(self, d_model: int, vocab_size: int, num_layers: int = 2, nhead: int = 4, d_ff: int = 1024):
        """
        # setup transformer encoder head
        # d_model: input feature dimension from backbone
        # vocab_size: number of output classes (chars + blank for CTC)
        # num_layers: transformer encoder layers (default 2)
        # nhead: attention heads (default 4)
        # d_ff: feedforward dimension (default 1024)
        """

        super().__init__()
        # collapse height dimension - average pool to (B, C, 1, W) then squeeze
        self.height_pool = torch.nn.AdaptiveAvgPool2d((1, None))  # By keep width, collapse height
        encoder_layer = torch.nn.TransformerEncoderLayer(
            # the transformer encoder setup
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_ff,
            batch_first=True,
            activation="gelu",
            norm_first=True,
            dropout=0.1,
        )
        self.encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # learnable positional encoding for sequence positions
        self.posenc = SinusoidalPositionalEncoding(d_model)
        # output classifier for projects to vocab + blank token
        self.classifier = torch.nn.Linear(d_model, vocab_size)

    def forward(self, feats: torch.Tensor, key_padding_mask: torch.Tensor | None = None):
        """
        # forward pass through encoder head
        # feats: (B, C, H', W') from backbone
        # key_padding_mask: (B, W') mask for variable-length sequences
        # returns: (B, W', vocab_size) logits for CTC loss

        # collapse height dimension via average pooling
        """
        x = self.height_pool(feats).squeeze(2)  # (B, C, W')
        x = x.permute(0, 2, 1)  # (B, W', C)
        # add positional encoding so model knows sequence order
        x = self.posenc(x)
        # run through transformer encoder layers
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)  # (B, W', C)
        # final linear projection to character classes
        logits = self.classifier(x)  # (B, W', |V|+1)
        return logits
