import math


class EarlyStopper:
    """
    Training progress tracker that implements early stopping based on validation loss.

    Monitors validation loss over epochs and triggers early termination when loss
    fails to improve for a specified patience period. This prevents overfitting
    and saves computational resources.

    The improvement threshold (min_delta) allows filtering out insignificant
    fluctuations that don't represent meaningful progress.

    Attributes:
        patience: Maximum number of consecutive epochs without improvement before stopping
        min_delta: Minimum loss decrease required to count as meaningful improvement
        best: Best (lowest) loss observed during training
        bad_epochs: Current count of consecutive epochs without improvement
    """

    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        """
        Initialize the early stopping tracker with patience and improvement thresholds.

        Args:
            patience: The maximum number of consecutive epochs without improvement before
                     stopping the training.
            min_delta: Minimum loss decrease to count as an improvement. Helps filter
                      out noise and insignificant fluctuations in validation metrics.

        Raises:
            AssertionError: If patience is negative
        """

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

        Compares the new loss against the best seen so far, accounting for
        the minimum improvement threshold. Updates internal counters to track
        consecutive epochs without progress.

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

        Returns True when the patience limit has been reached, indicating
        that validation loss has plateaued and further training is unlikely
        to yield better results.

        Returns:
            True if the patience limit is reached and training should stop, False otherwise
        """
        return self.bad_epochs >= self.patience
