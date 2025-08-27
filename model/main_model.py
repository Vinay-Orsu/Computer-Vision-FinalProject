import torch
from torch import nn
import pytorch_lightning as pl
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from typing_extensions import override

from model.modules.backbone import Backbone
from model.modules.encoder_head import EncoderHead
from model.rlion_optimizer import RLion

class MainModel(pl.LightningModule):
    """
    ResNet + Triplet Attention + Deformable Conv backbone
    -> Height-collapsed Transformer Encoder (2 layers, 4 heads)
    -> Linear projection to 36+1 classes with CTC loss.

    Expected batch formats (flexible):
      1) (images, targets, target_lengths)
         - images: float tensor (B, 3, H, W)
         - targets: 1D concatenated LongTensor of all labels in batch
         - target_lengths: LongTensor (B,)
      2) (images, targets, target_lengths, input_widths)
         - input_widths: LongTensor (B,) original image widths before any resizing, if you want to compute per-sample input lengths

    If input_widths not provided, input lengths are inferred from the feature map width (uniform across batch).
    """
    def __init__(
        self,
        lr: float = 5e-5,
        vocabulary: list[str] = None,
        total_epochs: int = 500,       # new
        warmup_epochs: int = 5,        # new (pick what you like)
        weight_decay: float = 0.025,
        alpha: float = 50.0,
        betas: tuple[float, float] = (0.9, 0.999),
        blank_index: int | None = None,
    ):
        super().__init__()
        if vocabulary is None:
            vocabulary = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

        self.save_hyperparameters(ignore=[])  # saves constructor args

        self.vocabulary = vocabulary
        vocab_size = len(vocabulary)

        self.vocab_size = vocab_size
        self.blank_index = vocab_size if blank_index is None else int(blank_index)

        # Backbone (downsample factor 8 in H and W per proposal)
        self.backbone = Backbone(in_ch=3)

        # Transformer encoder head (d_model = 512 from backbone channels)
        self.head = EncoderHead(
            d_model=512,
            # +1 for blanks
            vocab_size=vocab_size + 1,
            num_layers=2,
            nhead=4,
            d_ff=1024,
        )
        # Initialize CTC Loss function
        # blank: index of the blank label
        # reduction: specifies the reduction to apply to the output ('mean' or 'sum')
        # zero_infinity: whether to zero infinite losses and the associated gradients

        self.ctc_loss = nn.CTCLoss(blank=self.blank_index, zero_infinity=True)

        # Training hyperparameters and optimizer config
        self.lr = lr
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.weight_decay = weight_decay
        self.alpha = alpha
        self.betas = betas

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass from images to logits.
        Returns logits with shape (B, T=W', C=|V|+1).
        """
        feats = self.backbone(x)
        # Note: We do not need an attention mask if all sequences in a batch have same W'
        logits = self.head(feats, key_padding_mask=None)
        return logits


    def _compute_key_padding_mask(self, input_lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        # Returns mask (B, T) with True in padded positions
        rng = torch.arange(max_len, device=input_lengths.device).unsqueeze(0)  # (1, T)
        return rng >= input_lengths.unsqueeze(1)  # (B, T)

    def _logits_and_lengths(self, x: torch.Tensor, input_lengths: torch.Tensor | None = None):
        """
        Compute logits and per-sample input lengths from images.
        If input_lengths is None, assumes all samples have same length from feature map."""
        feats = self.backbone(x)  # (B, 512, H', W')
        B, C, Hp, Wp = feats.shape

        # If we have per-sample input lengths (pre-downsample), compute per-sample W' with ceil(len/8)
        if input_lengths is not None:
            # Downsample factor = 8 (per proposal), ensure ceil division
            downsample = 8
            feat_lengths = torch.div(input_lengths + (downsample - 1), downsample, rounding_mode='floor')
            feat_lengths = torch.clamp(feat_lengths, min=1)
            # Build key padding mask for transformer
            key_padding_mask = self._compute_key_padding_mask(feat_lengths, Wp)
        else:
            feat_lengths = torch.full((B,), Wp, dtype=torch.long, device=x.device)
            key_padding_mask = None

        logits = self.head(feats, key_padding_mask=key_padding_mask)  # (B, W', |V|+1)
        if logits.shape[-1] != self.vocab_size + 1:
            raise ValueError(f"Head must output |V|+1 classes. Got {logits.shape[-1]}, expected {self.vocab_size + 1}.")
        return logits, feat_lengths

    @override
    def training_step(self, batch, batch_idx):
        """ 
        Training step with CTC loss.
        Supports flexible batch formats.
        """
        # Unpack batch flexibly
        if len(batch) == 3:
            x, targets, target_lengths = batch
            input_widths = None
        elif len(batch) == 4:
            x, targets, target_lengths, input_widths = batch
        else:
            raise ValueError("Batch must be (images, targets, target_lengths) or (images, targets, target_lengths, input_widths)")

        logits, input_lengths = self._logits_and_lengths(x, input_widths if len(batch) == 4 else None)
        log_probs = logits.log_softmax(dim=-1)  # (B, T, C)
        log_probs_TBC = log_probs.permute(1, 0, 2)  # (T, B, C) for CTCLoss

        # Apply CTC loss during training/validation
        # logits: output from the model (T, B, C)
        # targets: ground truth labels (N, S)
        # input_lengths: lengths of the inputs (N)
        # target_lengths: lengths of the targets (N)

        loss = self.ctc_loss(
            log_probs_TBC,
            targets,
            input_lengths,
            target_lengths,
        )
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=x.size(0))
        return loss

    @override
    def validation_step(self, batch, batch_idx):
        """
        Validation step with CTC loss.
        Supports flexible batch formats."""
        if len(batch) == 3:
            x, targets, target_lengths = batch
            input_widths = None
        else:
            x, targets, target_lengths, input_widths = batch

        logits, input_lengths = self._logits_and_lengths(x, input_widths)
        log_probs = logits.log_softmax(dim=-1)
        loss = self.ctc_loss(
            log_probs.permute(1, 0, 2),
            targets,
            input_lengths,
            target_lengths,
        )
        self.log("val_loss", loss, prog_bar=True, on_epoch=True, batch_size=x.size(0))
        return loss

    @torch.no_grad()
    def greedy_decode(self, x: torch.Tensor) -> list[str]:
        """
        Greedy decoding of logits to strings.
        Returns a list of decoded strings for the batch."""
        # logits: (B, T, C)
        logits, _ = self._logits_and_lengths(x)
        preds = logits.argmax(dim=-1)  # (B, T)
        results = []

        for row in preds:  # row: (T,)
            # Collapse repeats on the raw path, then remove blanks
            collapsed = torch.unique_consecutive(row)
            keep = collapsed != self.blank_index
            tokens = collapsed[keep].tolist()
            results.append("".join(self._idx_to_char(t) for t in tokens))

        return results

    def _idx_to_char(self, idx: int) -> str:
        """
        Convert index to character using the vocabulary.
        Returns empty string for blank or invalid indices.
        """
        # Vocabulary: digits 0-9 + uppercase A-Z (36 symbols) as per propos
        # blank "" or invalid falls back to empty
        return "" if idx < 0 or idx >= self.vocab_size else self.vocabulary[idx]

    @override
    def configure_optimizers(self):
        """
        Configure the RLion optimizer with a learning rate scheduler.
        Uses linear warmup followed by cosine annealing."""
        optimizer = RLion(
            self.parameters(),
            lr=self.lr,
            betas=self.betas,
            alpha=self.alpha,
            weight_decay=self.weight_decay,
            bias_correction=True,
        )

        warmup = LinearLR(optimizer, start_factor=1e-3, total_iters=self.warmup_epochs)
        cosine = CosineAnnealingLR(optimizer, T_max=self.total_epochs - self.warmup_epochs, eta_min=self.lr * 0.1)
        scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[self.warmup_epochs])

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",  # per training step
                "monitor": "val_loss",
            },
        }