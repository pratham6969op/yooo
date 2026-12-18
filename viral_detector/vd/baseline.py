"""Rolling robust baseline (median + MAD) -> z-scores."""
from collections import deque

import numpy as np


class RobustBaseline:
    def __init__(self, maxlen, min_samples, abs_floor, rel_floor, winsor_k):
        self.buf = deque(maxlen=maxlen)
        self.min_samples = min_samples
        self.abs_floor = abs_floor
        self.rel_floor = rel_floor
        self.winsor_k = winsor_k

    def stats(self):
        arr = np.fromiter(self.buf, dtype=float)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        # 1.4826*MAD ~ standard deviation for normal data; floors stop tiny scales
        scale = max(1.4826 * mad, self.rel_floor * abs(med), self.abs_floor)
        return med, scale

    def ready(self):
        return len(self.buf) >= self.min_samples

    def z(self, x):
        if x is None or not self.ready():
            return 0.0
        med, scale = self.stats()
        return (x - med) / scale

    def update(self, x):
        """Add a sample. Big spikes are clipped so a viral moment doesn't become 'normal'."""
        if x is None:
            return
        if self.ready():
            med, scale = self.stats()
            x = min(x, med + self.winsor_k * scale)
        self.buf.append(x)
