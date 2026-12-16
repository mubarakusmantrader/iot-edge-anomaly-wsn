"""Lightweight streaming anomaly detector: EWMA z-score plus a stuck-sensor rule.

It needs only a few floats of state, so it fits on a small microcontroller.
"""
import math


class EwmaDetector:
    def __init__(self, alpha=0.02, k=5.0, warmup=300, stuck_n=12, min_sigma=0.05, max_flag_run=300):
        self.alpha, self.k, self.warmup = alpha, k, warmup
        self.stuck_n, self.min_sigma, self.max_flag_run = stuck_n, min_sigma, max_flag_run
        self.m = None
        self.v = min_sigma ** 2
        self.n = 0
        self.last = None
        self.same = 0
        self.flag_run = 0

    def update(self, x):
        """Feed one reading. Returns True if the reading is flagged as anomalous."""
        self.n += 1
        if self.m is None:
            self.m = x
        self.same = self.same + 1 if x == self.last else 0
        self.last = x
        sigma = max(math.sqrt(self.v), self.min_sigma)
        z = abs(x - self.m) / sigma
        stuck = self.same >= self.stuck_n
        flagged = self.n > self.warmup and (z > self.k or stuck)
        self.flag_run = self.flag_run + 1 if flagged else 0
        if flagged and self.flag_run > self.max_flag_run:
            # Safety: after a very long flag, accept the new level instead of locking up.
            self.m, self.flag_run, flagged = x, 0, False
        if not flagged:
            d = x - self.m
            self.m += self.alpha * d
            self.v = (1 - self.alpha) * (self.v + self.alpha * d * d)
        return flagged
