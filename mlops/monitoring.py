"""Metrics for the API: a counter, a gauge and a latency distribution."""
from collections import deque

import numpy as np


class Metrics:
    def __init__(self):
        self.total_predictions = 0                 # counter
        self.total_errors = 0                      # counter
        self.recent_flags = deque(maxlen=100)      # gauge input: last 100 cancel-risk flags
        self.latencies_ms = []                     # latency distribution

    def record(self, latency_ms, flag=None, error=False):
        if error:
            self.total_errors += 1
            return
        self.total_predictions += 1
        self.latencies_ms.append(latency_ms)
        if flag is not None:
            self.recent_flags.append(int(flag))

    def flagged_share(self):
        return float(np.mean(self.recent_flags)) if self.recent_flags else 0.0

    def percentile(self, q):
        return float(np.percentile(self.latencies_ms, q)) if self.latencies_ms else 0.0

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "share_flagged_last_100": self.flagged_share(), "latency_p50_ms": self.percentile(50),
                "latency_p95_ms": self.percentile(95), "latency_p99_ms": self.percentile(99)}


METRICS = Metrics()
