from typing import Optional, Tuple
import math

class EarlyStopper:
    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        # allow patience=0 to stop on the first non-improvement
        assert patience >= 0, "patience must be >= 0"
        self.patience = patience
        self.min_delta = float(min_delta)
        self.best: float = math.inf
        self.bad_epochs = 0

    def register_epoch(self, loss: float) -> None:
        """
        Update with a new 'loss' where lower is better.
        Returns (improved, should_stop).
        'improved' means current loss < best - min_delta.
        """
        if math.isnan(loss) or math.isinf(loss):
            # Treat invalid metrics as non-improvement
            self.bad_epochs += 1
            return

        if self.best is None or (loss + self.min_delta) < self.best:
            self.best = loss
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1

    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience