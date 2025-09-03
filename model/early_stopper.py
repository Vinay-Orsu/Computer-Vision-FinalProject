import math


class EarlyStopper:
    """
    Early stopping tracker to halt training when validation loss plateaus.

    Args:
        patience: Maximum number of consecutive epochs without improvement
        min_delta: Minimum loss decrease required to count as improvement

    Attributes:
        patience: Maximum number of consecutive epochs without improvement
        min_delta: Minimum loss decrease required to count as improvement
        best: Best (lowest) loss observed during training
        bad_epochs: Current count of consecutive epochs without improvement
    """

    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        assert patience >= 0, "patience must be >= 0"
        self.patience = patience
        self.min_delta = float(min_delta)
        # Initialize to infinity because any real loss will improve upon this
        self.best: float = math.inf
        # Track consecutive epochs without meaningful improvement
        self.bad_epochs = 0

    def register_epoch(self, loss: float) -> None:
        """
        Update tracker with the current epoch's validation loss.

        Args:
            loss: Current epoch's validation loss value
        """

        # Handle invalid loss values as no improvement to avoid corruption
        if math.isnan(loss) or math.isinf(loss):
            self.bad_epochs += 1
            return

        # Check if loss improved by more than the minimum threshold
        if self.best is None or (loss + self.min_delta) < self.best:
            # Significant improvement found -> reset counter
            self.best = loss
            self.bad_epochs = 0
        else:
            # No meaningful improvement -> increment bad epoch counter
            self.bad_epochs += 1

    def should_stop(self) -> bool:
        """
        Check if training should be stopped due to a lack of improvement.

        Returns:
            True if training should stop, False otherwise
        """
        return self.bad_epochs >= self.patience
