import torch.nn


class CTCLoss(torch.nn.CTCLoss):
    """
    Light wrapper class around torch.nn.CTCLoss, in accordance with the emails we sent to professor Ilg.

    We asked professor Ilg if we were allowed to use the normal
    PyTorch function rather than manually implementing it, and he allowed this, under the condition we add comprehensive documentation.
    """

    def __init__(self, blank: int):
        """
        Connectionist Temporal Classification (CTC) Loss.

        Calculates loss between a continuous (unsegmented) input sequence and
        a target label sequence. This loss marginalizes over all valid alignments
        between the input and target, making it a dynamic programming algorithm.

        CTC introduces a special blank symbol and defines a collapsing function that removes repeated symbols and blanks from an alignment.
        The probability of a target sequence is the sum of probabilities of all possible alignments that collapse to it.
        The loss is the negative log of this probability.
        Computation is done efficiently using a forward-backward dynamic program over an expanded target sequence with interleaved blanks.
        This allows the model to learn alignments without explicit frame-level labels.

        However, it is quite hard to make this performant and numerically stable in pure Python.

        For this reason, we asked professor Ilg if we were allowed to use the normal
        PyTorch function rather than manually implementing it, and he allowed this.

        Args:
            blank (int, optional):
                Index of the blank label used in CTC. Must be in [0, C-1], where C
                is number of classes including blank.

        Default wrapped args:
            reduction (str, optional): One of: 'none', 'mean', 'sum'. Defaults to 'mean'.
                'none': no reduction is applied; returns a tensor of per-example losses.
                'mean': each example's loss is divided by its target length, and then
                        the mean over the batch is taken.
                'sum': losses for all examples are summed.

            We chose the default mean reduction method.

            zero_infinity (bool, optional):
                If True, replaces infinite losses (from impossible alignments)
                with zero, and zeroes corresponding gradients. Defaults to False.
                Infinite losses commonly occur when input lengths are too short
                relative to target lengths.

            We set this to true in case this happens, but our token window of 80 tokens max
            should always be greater than the number of letters plus blanks in the input image.

        Shapes:
            log_probs (Tensor): size (T, N, C) or (T, C)
                T = input length (time steps)
                N = batch size
                C = number of classes including blank
                Must contain log probabilities (e.g. output from log_softmax).

            targets (Tensor):
                Either shape (N, S), where S is max target length, padded and stacked,
                or a 1-D tensor of length sum(target_lengths), containing concatenated targets.
                Must not include the blank index.

            input_lengths (Tensor or tuple, size N):
                Lengths of each input sequence (must each be <= T). Used to mask padding.

            target_lengths (Tensor or tuple, size N):
                Lengths of each target sequence (must each be <= S). Used to mask padding when
                targets are (N, S), or to split a concatenated target tensor.

        Returns:
            Tensor:
                Returns a scalar loss due to our choice of reduction method.

        Notes:
            - Inputs must be log probabilities; use torch.nn.functional.log_softmax
              to transform raw logits.
            - If target contains repeated labels, extra input length is needed to
              insert blanks. If input is too short, losses may be infinite unless
              zero_infinity=True.
            - When using CUDA with CuDNN, this may select a nondeterministic algorithm.
              For reproducible results, set torch.backends.cudnn.deterministic = True.
        """
        super().__init__(blank, reduction="mean", zero_infinity=True)
