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
        warmup_steps: int = 5000,
        total_steps: int = 100_000,
        weight_decay: float = 0.025,
        alpha: float = 50.0,
        betas: tuple[float, float] = (0.9, 0.999),
        blank_index: int | None = None,
    ):
        super().__init__()
        if vocabulary is None:
            raise ValueError("Vocabulary must be provided.")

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
            vocab_size=vocab_size,
            num_layers=2,
            nhead=4,
            d_ff=1024,
        )

        self.ctc_loss = nn.CTCLoss(blank=self.blank_index, zero_infinity=True)

        # Training hyperparameters and optimizer config
        self.lr = lr
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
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
        return logits, feat_lengths

    @override
    def training_step(self, batch, batch_idx):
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
        Greedy CTC decode:
          - argmax over classes
          - collapse repeats
          - remove blanks
        Returns list of strings with length B.
        """
        logits = self(x)  # (B, T, C)
        preds = logits.argmax(dim=-1)  # (B, T)
        B, T = preds.shape
        results: list[str] = []
        for b in range(B):
            prev = -1
            chars = []
            for t in range(T):
                p = int(preds[b, t].item())
                if p == self.blank_index:
                    prev = -1
                    continue
                if p == prev:
                    continue
                chars.append(self._idx_to_char(p))
                prev = p
            results.append("".join(chars))
        return results

    def _idx_to_char(self, idx: int) -> str:
        # Vocabulary: digits 0-9 + uppercase A-Z (36 symbols) as per propos
        # blank "" or invalid falls back to empty
        return "" if idx < 0 or idx >= self.vocab_size else self.vocab[idx]

    @override
    def configure_optimizers(self):
        optimizer = RLion(
            self.parameters(),
            lr=self.lr,
            betas=self.betas,
            alpha=self.alpha,
            weight_decay=self.weight_decay,
            bias_correction=True,
        )

        warmup = LinearLR(optimizer, start_factor=1e-3, total_iters=self.warmup_steps)  # linear warmup to base lr
        cosine = CosineAnnealingLR(optimizer, T_max=self.total_steps - self.warmup_steps, eta_min=self.lr * 0.1)  # cosine to 0.1*lr
        scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[self.warmup_steps])

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",  # per training step
                "monitor": "val_loss",
            },
        }