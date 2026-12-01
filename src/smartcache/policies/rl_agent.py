"""SmartCache-RL: a deep Q-learning agent for cost-aware cache eviction.

MDP
---
* State   s_t : one row of normalised features per cached object (recency,
                local frequency, retrieval cost, ...), see ObjectFeatureTracker.
* Action  a_t : which cached object to evict (only asked on a miss with a
                full cache).
* Reward  r_t : 0 on a hit, -c_miss (the object's retrieval cost) on a miss.

Q-function
----------
The return -sum(c_miss) splits into one part per object (reward
decomposition, as in Hybrid Reward Architecture, van Seijen et al. 2017):
keeping object j can only change the misses of j itself. Hence

    Q(s, evict i) = const - c_i * U(x_i),     U(x) = E[gamma ** d]

where d is the number of requests until object i is asked for again and
c_i * U(x_i) is the discounted miss penalty that keeping i avoids. The
greedy action is therefore "evict argmin_i c_i * U(x_i)".

One small shared network estimates U for every slot, so the same agent works
for a cache of 3 slots or 10,000, and inference is one tiny MLP pass over the
cache (no sequence model, no full access history).

Learning
--------
U is learned by temporal-difference bootstrapping, the core of DQN, from
rewards the agent actually experiences while it runs the cache:

* if a sampled object is requested again after `d` steps (the reward for
  having kept it arrives), the target is gamma ** d;
* otherwise, at the next decision point after `d` steps, the target is
  gamma ** d * U_target(x'), using a periodically synced target network.

Transitions go into an experience replay buffer and exploration uses
epsilon-greedy evictions. Nothing reads the future of the trace, so the
agent can keep learning online, while it serves traffic.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from smartcache.core.interfaces import CacheEntry
from smartcache.policies.object_features import (
    FEATURE_COUNT,
    NumpyMLP,
    ObjectFeatureTracker,
)


def build_network(hidden: int = 32) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(FEATURE_COUNT, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 1),
    )


def to_numpy_mlp(network: nn.Sequential) -> NumpyMLP:
    layers = [layer for layer in network if isinstance(layer, nn.Linear)]
    return NumpyMLP(
        [layer.weight.detach().cpu().numpy().T.copy() for layer in layers],
        [layer.bias.detach().cpu().numpy().copy() for layer in layers],
    )


def from_numpy_mlp(model: NumpyMLP) -> nn.Sequential:
    hidden = model.weights[0].shape[1]
    network = build_network(hidden)
    layers = [layer for layer in network if isinstance(layer, nn.Linear)]
    with torch.no_grad():
        for layer, weight, bias in zip(layers, model.weights, model.biases):
            layer.weight.copy_(torch.from_numpy(weight.T.copy()))
            layer.bias.copy_(torch.from_numpy(bias.copy()))
    return network


class SmartCacheRLPolicy:
    """Deep Q-learning eviction agent (greedy when `learning` is False)."""

    name = "SmartCache-RL"

    def __init__(
        self,
        model: NumpyMLP | str | Path | None = None,
        *,
        learning: bool = False,
        gamma: float = 0.99,
        epsilon: float = 0.0,
        learning_rate: float = 1e-3,
        batch_size: int = 256,
        replay_capacity: int = 200_000,
        samples_per_decision: int = 8,
        update_every: int = 2,
        target_sync: int = 500,
        hidden: int = 32,
        seed: int = 0,
    ) -> None:
        if not 0 < gamma < 1:
            raise ValueError("gamma must be in (0, 1)")
        self.metadata = ""
        if isinstance(model, (str, Path)):
            model, self.metadata = NumpyMLP.load(model)
        self.network = from_numpy_mlp(model) if model is not None else build_network(hidden)
        self.target = from_numpy_mlp(to_numpy_mlp(self.network))
        self.fast = to_numpy_mlp(self.network)
        self.learning = learning
        self.gamma = gamma
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.samples = samples_per_decision
        self.update_every = update_every
        self.target_sync = target_sync
        # A victim is followed until it is requested again; after this many
        # requests its discounted reward is negligible and it is dropped.
        self.horizon = int(np.ceil(np.log(1e-3) / np.log(gamma)))
        self.rng = random.Random(seed)
        torch.manual_seed(seed)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)
        self.loss_fn = nn.BCEWithLogitsLoss()
        # Ring buffer (a list, so random sampling is O(batch)).
        self.replay: list[tuple[np.ndarray, float, np.ndarray | None, float]] = []
        self.replay_capacity = replay_capacity
        self._replay_next = 0
        self.pending: dict[str, tuple[np.ndarray, int]] = {}
        self.tracker = ObjectFeatureTracker()
        self._last_admit: tuple[str, int] | None = None
        self.decisions = 0
        self.updates = 0
        self.losses: list[float] = []

    # ------------------------------------------------------------------ acting
    def predict_reuse(self, features: np.ndarray) -> np.ndarray:
        return self.fast.predict(features)

    def keep_values(self, cache: Sequence[CacheEntry], timestamp: int) -> np.ndarray:
        """c_i * U(x_i): the miss penalty that keeping each object avoids."""
        features = self.tracker.features(cache, timestamp)
        costs = np.array([e.retrieval_cost_ms for e in cache], dtype=np.float32)
        return costs * self.predict_reuse(features)

    def choose_victim(
        self,
        cache: Sequence[CacheEntry],
        incoming: Mapping[str, object],
        timestamp: int,
        context: Mapping[str, Any] | None = None,
    ) -> str:
        if not cache:
            raise ValueError("Cannot evict from an empty cache")
        incoming_key = str(incoming["key"])
        self.tracker.observe(cache, incoming_key, timestamp)
        features = self.tracker.features(cache, timestamp)
        costs = np.array([e.retrieval_cost_ms for e in cache], dtype=np.float32)

        if self.learning:
            self._bootstrap_pending(cache, features, timestamp)

        if self.learning and self.rng.random() < self.epsilon:
            index = self.rng.randrange(len(cache))
        else:
            index = int(np.argmin(costs * self.predict_reuse(features)))
        victim = cache[index]

        if self.learning:
            for i in self.rng.sample(range(len(cache)), min(self.samples, len(cache))):
                self.pending[cache[i].key] = (features[i], timestamp)
            self.decisions += 1
            if self.decisions % self.update_every == 0:
                self._update()

        self.tracker.evicted(victim)
        # A byte-budget cache may evict several objects for one miss; the
        # incoming object is admitted only once.
        if self._last_admit != (incoming_key, timestamp):
            self.tracker.admitted(incoming_key, timestamp)
            self._last_admit = (incoming_key, timestamp)
        return victim.key

    def record_decision(self, cache, incoming, timestamp, victim_key) -> None:
        """Keep feature history correct when another policy made the decision."""
        self.tracker.observe(cache, str(incoming["key"]), timestamp)
        victim = next(entry for entry in cache if entry.key == victim_key)
        self.tracker.evicted(victim)
        self.tracker.admitted(str(incoming["key"]), timestamp)

    # ---------------------------------------------------------------- learning
    def observe_request(self, key: str, cost: float, hit: bool, timestamp: int) -> None:
        """Called by the simulator for every request: this is where rewards arrive."""
        if not self.learning:
            return
        item = self.pending.pop(key, None)
        if item is not None:
            features, since = item
            # The object came back: keeping it earned its (discounted) reward.
            self._remember((features, self.gamma ** (timestamp - since), None, 0.0))

    def _bootstrap_pending(
        self, cache: Sequence[CacheEntry], features: np.ndarray, timestamp: int
    ) -> None:
        rows = {entry.key: i for i, entry in enumerate(cache)}
        for key in list(self.pending):
            old, since = self.pending[key]
            elapsed = timestamp - since
            if key in rows:
                # Not requested yet: bootstrap from the target network.
                self._remember((old, 0.0, features[rows[key]], self.gamma**elapsed))
                del self.pending[key]
            elif elapsed > self.horizon:
                self._remember((old, 0.0, None, 0.0))
                del self.pending[key]

    def _remember(self, transition) -> None:
        if len(self.replay) < self.replay_capacity:
            self.replay.append(transition)
        else:
            self.replay[self._replay_next] = transition
        self._replay_next = (self._replay_next + 1) % self.replay_capacity

    def _update(self) -> None:
        if len(self.replay) < max(self.batch_size, 2_000):
            return
        batch = self.rng.sample(self.replay, self.batch_size)
        x = torch.from_numpy(np.stack([b[0] for b in batch]))
        reward = torch.tensor([b[1] for b in batch], dtype=torch.float32)
        discount = torch.tensor([b[3] for b in batch], dtype=torch.float32)
        has_next = [i for i, b in enumerate(batch) if b[2] is not None]
        target = reward.clone()
        if has_next:
            nxt = torch.from_numpy(np.stack([batch[i][2] for i in has_next]))
            with torch.no_grad():
                bootstrap = torch.sigmoid(self.target(nxt)).squeeze(1)
            target[has_next] += discount[has_next] * bootstrap
        loss = self.loss_fn(self.network(x).squeeze(1), target.clamp(0.0, 1.0))
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 5.0)
        self.optimizer.step()
        self.updates += 1
        self.losses.append(float(loss.detach()))
        if self.updates % 50 == 0:
            self.fast = to_numpy_mlp(self.network)
        if self.updates % self.target_sync == 0:
            self.target.load_state_dict(self.network.state_dict())

    def reset_episode(self) -> None:
        """Start a new trace: forget per-object history, keep the network and replay."""
        self.pending.clear()
        self.tracker = ObjectFeatureTracker()
        self.fast = to_numpy_mlp(self.network)

    def export(self) -> NumpyMLP:
        return to_numpy_mlp(self.network)

    def save(self, path: str | Path, metadata: Mapping[str, Any] | None = None) -> None:
        self.export().save(path, metadata)
