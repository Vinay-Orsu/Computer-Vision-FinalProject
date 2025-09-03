import heapq
from typing import List


class TopK:
    """
    A simple Top-K retaining module.
    Uses a max-heap to only save the needed data.

    In case a tuple is used as data, the first tuple entry must be comparable.
    """

    def __init__(self, k):
        self.k = k
        self.heap = []

    def add(self, x):
        """
        Add an item to the heap if it is in the Top-K, otherwise ignore it.
        """
        if len(self.heap) < self.k:
            heapq.heappush(self.heap, x)
        else:
            if x > self.heap[0]:
                heapq.heapreplace(self.heap, x)

    def get_topk(self) -> List:
        """
        Get the Top-K list in correct order.
        """
        return sorted(self.heap, reverse=True)  # largest first

    def __len__(self):
        return len(self.heap)

    def __getitem__(self, pos):
        return self.heap[pos]

    def __setitem__(self, pos, x):
        self.heap[pos] = x
