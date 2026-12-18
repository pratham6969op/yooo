"""Measures the typical delay between loud-audio moments and chat bursts (cross-correlation)."""
import logging

import numpy as np

log = logging.getLogger("vd.lag")


class LagEstimator:
    def __init__(self, cfg):
        self.c = cfg["lag"]
        self.estimate = None        # seconds, smoothed
        self.corr = 0.0

    def update(self, t_now, audio_series, chat_counts):
        c = self.c
        end = int(t_now) - 1
        start = max(0, end - c["history_s"])
        a, ch = dict(audio_series), dict(chat_counts)
        secs = [s for s in range(start, end + 1)]
        if sum(1 for s in secs if s in a) < c["min_audio_s"]:
            return self.estimate
        A = np.array([min(max(a.get(s, 0.0), 0.0), 8.0) for s in secs])
        C = np.array([float(ch.get(s, 0)) for s in secs])
        if A.std() < 1e-6 or C.std() < 1e-6:
            return self.estimate
        best_lag, best_r = None, c["min_corr"]
        for lag in range(1, c["max_search_s"] + 1):
            r = np.corrcoef(A[:-lag], C[lag:])[0, 1]
            if np.isfinite(r) and r > best_r:
                best_lag, best_r = lag, r
        if best_lag is not None:
            self.estimate = best_lag if self.estimate is None else \
                (1 - c["ewma"]) * self.estimate + c["ewma"] * best_lag
            self.corr = best_r
            log.info("lag_estimate", extra={"data": {"best_lag_s": best_lag, "corr": round(best_r, 3),
                                                     "smoothed_s": round(self.estimate, 1)}})
        return self.estimate
