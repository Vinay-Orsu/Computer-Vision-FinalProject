import heapq


class TopK:
    def __init__(self, k):
        self.k = k
        self.heap = []

    def add(self, x):
        if len(self.heap) < self.k:
            heapq.heappush(self.heap, x)
        else:
            if x > self.heap[0]:
                heapq.heapreplace(self.heap, x)

    def get_topk(self):
        return sorted(self.heap, reverse=True)  # largest first

    def __len__(self):
        return len(self.heap)

    def __getitem__(self, pos):
        return self.heap[pos]

    def __setitem__(self, pos, x):
        self.heap[pos] = x
