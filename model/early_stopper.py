from typing import Optional, Tuple
import math

class EarlyStopper:
    # tracks training progress and determines when to stop early
    # stops training when loss doesn't improve for 'patience' epochs
    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        # setup early stopping with patience and minimum improvement threshold
        # patience: how many epochs to wait for improvement before stopping
        # min_delta: minimum loss decrease to count as improvement
        assert patience >= 0, "patience must be >= 0"
        self.patience = patience
        self.min_delta = float(min_delta)
        self.best: float = math.inf # the best loss seen so far
        self.bad_epochs = 0 # count of epochs without improvement

    def register_epoch(self, loss: float) -> None:
        """
        Update tracker with the current epoch's loss
        checks if loss is improved and updates internal counters
        """
        if math.isnan(loss) or math.isinf(loss):
            # Treat invalid metrics as non-improvement
            self.bad_epochs += 1
            return

        if self.best is None or (loss + self.min_delta) < self.best:
            #loss improved significantly, reset if bac epoch counter
            self.best = loss
            self.bad_epochs = 0
        else:
            #no improvement if increment bad epoch counter
            self.bad_epochs += 1

    def should_stop(self) -> bool:
        # check if we should stop training due to lack of improvement
        # returns True when patience limit reached
        return self.bad_epochs >= self.patience
