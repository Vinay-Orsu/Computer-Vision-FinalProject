import torch
from torch import nn
import pytorch_lightning as pl

from model.rlion_optimizer import RLion

class MainModel(pl.LightningModule):
    def __init__(self, lr=5e-5, T_max=500):
        super().__init__()
        # TODO: Add actual model
        self.model = nn.Sequential()
        self.lr = lr
        self.T_max = T_max

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = nn.functional.cross_entropy(logits, y)
        return loss

    def configure_optimizers(self):
        optimizer = RLion(self.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.T_max,
            eta_min=0.1 * self.lr
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "monitor": "val_loss"
            }
        }