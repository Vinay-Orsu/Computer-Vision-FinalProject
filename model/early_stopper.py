from typing import Optional, Tuple


class EarlyStopper:
    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        self.patience = max(1, patience)
        self.min_delta = float(min_delta)
        self.best: Optional[float] = None
        self.bad_epochs = 0

    def register_epoch(self, loss: float) -> None:
        """
        Returns (improved, should_stop).
        Improved means current metric is strictly lower than best by min_delta.
        """
        if self.best is None or (loss + self.min_delta) < self.best:
            self.best = loss
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1

    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience
