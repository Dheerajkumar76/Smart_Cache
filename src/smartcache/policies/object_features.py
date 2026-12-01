"""Per-object state features for the SmartCache-RL agent.

Each cached object becomes one row of normalised features (log scale):
retrieval cost, recency, hits, time in cache, mean gap between hits,
previous misses, recency-weighted request counts (short and long horizon),
and a long-term request rate. They use only information available at
decision time (never the future), so the agent can be deployed.

Hits are detected from CacheEntry.frequency, which the cache increments on
every hit, so the tracker needs no extra hooks from the cache.
"""
from __future__ import annotations

from math import exp, log1p
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from smartcache.core.interfaces import CacheEntry

FEATURE_NAMES = [
    "log_cost",
    "log_age",
    "log_hits_in_cache",
    "log_time_in_cache",
    "log_mean_gap",
    "log_previous_misses",
    "log_time_since_first_seen",
    "hit_rate_in_cache",
    "log_total_requests",
    "long_term_rate",
    "log_recent_requests_short",
    "log_recent_requests_long",
]
# Time scales (in requests) for the recency-weighted popularity features.
DECAY_SHORT = 500.0
DECAY_LONG = 3000.0
FEATURE_COUNT = len(FEATURE_NAMES)


class ObjectFeatureTracker:
    """Keeps the per-object history needed to build features."""

    def __init__(self) -> None:
        self.insert_time: dict[str, int] = {}
        self.first_seen: dict[str, int] = {}
        self.misses: dict[str, int] = {}
        # Hits from earlier stays in the cache (added when an object leaves).
        self.past_hits: dict[str, int] = {}
        # Hits of the current stay already added to the decayed counters.
        self.counted_hits: dict[str, int] = {}
        # key -> [short value, long value, time of last update]
        self.decayed: dict[str, list[float]] = {}

    def _add_requests(self, key: str, count: int, when: int) -> None:
        """Add requests at time `when` to the exponentially decayed counters."""
        state = self.decayed.setdefault(key, [0.0, 0.0, float(when)])
        elapsed = max(0.0, when - state[2])
        state[0] = state[0] * exp(-elapsed / DECAY_SHORT) + count
        state[1] = state[1] * exp(-elapsed / DECAY_LONG) + count
        state[2] = max(state[2], float(when))

    def _decayed_now(self, key: str, now: int) -> tuple[float, float]:
        state = self.decayed.get(key)
        if state is None:
            return 0.0, 0.0
        elapsed = max(0.0, now - state[2])
        return (
            state[0] * exp(-elapsed / DECAY_SHORT),
            state[1] * exp(-elapsed / DECAY_LONG),
        )

    def observe(self, cache: Sequence[CacheEntry], incoming_key: str, timestamp: int) -> None:
        # Objects we have not seen yet were admitted during warm-up.
        for entry in cache:
            if entry.key not in self.insert_time:
                self.insert_time[entry.key] = entry.last_access - (entry.frequency - 1)
                self.first_seen.setdefault(entry.key, self.insert_time[entry.key])
                self.misses.setdefault(entry.key, 1)
                self.counted_hits[entry.key] = 0
                self._add_requests(entry.key, 1, self.insert_time[entry.key])
            # Hits are seen lazily: credit new ones at the time of the last hit.
            new_hits = entry.frequency - 1 - self.counted_hits.get(entry.key, 0)
            if new_hits > 0:
                self._add_requests(entry.key, new_hits, entry.last_access)
                self.counted_hits[entry.key] = entry.frequency - 1

    def admitted(self, key: str, timestamp: int) -> None:
        """Called for the incoming key: it missed and is inserted now."""
        self.insert_time[key] = timestamp
        self.first_seen.setdefault(key, timestamp)
        self.misses[key] = self.misses.get(key, 0) + 1
        self.counted_hits[key] = 0
        self._add_requests(key, 1, timestamp)

    def evicted(self, entry: CacheEntry) -> None:
        self.insert_time.pop(entry.key, None)
        self.counted_hits.pop(entry.key, None)
        self.past_hits[entry.key] = self.past_hits.get(entry.key, 0) + entry.frequency - 1

    def features(self, cache: Sequence[CacheEntry], timestamp: int) -> np.ndarray:
        rows = np.empty((len(cache), FEATURE_COUNT), dtype=np.float32)
        for i, entry in enumerate(cache):
            inserted = self.insert_time.get(entry.key, entry.last_access)
            hits = entry.frequency - 1
            age = max(0, timestamp - entry.last_access)
            in_cache = max(1, timestamp - inserted)
            total = self.misses.get(entry.key, 1) + self.past_hits.get(entry.key, 0) + hits
            known_for = max(1, timestamp - self.first_seen.get(entry.key, inserted))
            short, long = self._decayed_now(entry.key, timestamp)
            if hits > 0:
                mean_gap = max(1.0, (entry.last_access - inserted) / hits)
            else:
                mean_gap = float(in_cache)
            rows[i] = (
                log1p(entry.retrieval_cost_ms) / 10.0,
                log1p(age) / 10.0,
                log1p(hits) / 5.0,
                log1p(in_cache) / 10.0,
                log1p(mean_gap) / 10.0,
                log1p(self.misses.get(entry.key, 1)) / 5.0,
                log1p(known_for) / 10.0,
                hits / in_cache,
                log1p(total) / 5.0,
                min(1.0, 100.0 * total / known_for),
                log1p(short) / 3.0,
                log1p(long) / 3.0,
            )
        return rows


class NumpyMLP:
    """Tiny multilayer perceptron evaluated with NumPy (fast, no PyTorch)."""

    def __init__(self, weights: Sequence[np.ndarray], biases: Sequence[np.ndarray]):
        self.weights = [np.asarray(w, dtype=np.float32) for w in weights]
        self.biases = [np.asarray(b, dtype=np.float32) for b in biases]

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Return predicted reuse in [0, 1] for each row."""
        hidden = features
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            hidden = np.maximum(hidden @ weight + bias, 0.0)
        logits = hidden @ self.weights[-1] + self.biases[-1]
        return 1.0 / (1.0 + np.exp(-logits[:, 0]))

    def save(self, path: str | Path, metadata: Mapping[str, Any] | None = None) -> None:
        arrays = {}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"w{i}"] = w
            arrays[f"b{i}"] = b
        arrays["metadata"] = np.array(repr(dict(metadata or {})))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> tuple["NumpyMLP", str]:
        data = np.load(path, allow_pickle=False)
        layers = len([name for name in data.files if name.startswith("w")])
        model = cls(
            [data[f"w{i}"] for i in range(layers)],
            [data[f"b{i}"] for i in range(layers)],
        )
        if model.weights[0].shape[0] != FEATURE_COUNT:
            raise ValueError("Model feature count does not match this policy")
        return model, str(data["metadata"])


