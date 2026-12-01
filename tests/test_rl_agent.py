from pathlib import Path

import numpy as np
import pytest

from smartcache.core.cache import CacheSimulator
from smartcache.core.interfaces import CacheEntry
from smartcache.environment.chatbot_workload import generate_chatbot_workload
from smartcache.environment.workload import generate_workload
from smartcache.policies.lru import LRUPolicy
from smartcache.policies.rl_agent import SmartCacheRLPolicy

CHATBOT_MODEL = Path("artifacts/rl_agent.npz")
DEMO_MODEL = Path("artifacts/rl_agent_demo.npz")


def entry(key, cost, last_access=1, frequency=1):
    return CacheEntry(key, cost, 100, frequency, last_access)


def test_greedy_agent_evicts_lowest_cost_times_reuse():
    agent = SmartCacheRLPolicy(seed=0)
    cache = [entry("a", 10.0), entry("b", 500.0), entry("c", 200.0)]
    values = agent.keep_values(cache, timestamp=5)
    victim = agent.choose_victim(cache, {"key": "d", "cost": 1.0, "size": 100}, 5)
    assert victim == cache[int(np.argmin(values))].key


def test_learning_agent_collects_reward_and_bootstrap_transitions():
    trace = generate_workload(1500, seed=7)
    agent = SmartCacheRLPolicy(learning=True, epsilon=0.1, samples_per_decision=3, seed=1)
    CacheSimulator(capacity=3).run(trace, agent)
    rewards = [t for t in agent.replay if t[2] is None and t[1] > 0]
    bootstraps = [t for t in agent.replay if t[2] is not None]
    assert rewards, "requests for kept objects must produce reward transitions"
    assert bootstraps, "unresolved objects must produce TD bootstrap transitions"
    # A reward is gamma ** delay, so always in (0, 1].
    assert all(0 < t[1] <= 1 for t in rewards)
    assert agent.updates > 0 and np.isfinite(agent.losses).all()


def test_agent_never_reads_the_future():
    # Two traces share the first 400 requests and then differ. A policy that
    # only uses the past must make identical decisions on the shared part.
    shared = generate_workload(400, seed=3)
    trace_a = shared + generate_workload(400, seed=4)
    trace_b = shared + generate_workload(400, seed=5, drift=True)
    model = SmartCacheRLPolicy(seed=0).export()

    def victims(trace):
        agent = SmartCacheRLPolicy(model)
        chosen = []
        original = agent.choose_victim

        def record(cache, incoming, timestamp, context=None):
            victim = original(cache, incoming, timestamp, context)
            if timestamp <= 400:
                chosen.append(victim)
            return victim

        agent.choose_victim = record
        CacheSimulator(capacity=3).run(trace, agent)
        return chosen

    assert victims(trace_a) == victims(trace_b)


def test_multiple_evictions_admit_incoming_once():
    agent = SmartCacheRLPolicy(seed=0)
    cache = [entry("a", 10.0), entry("b", 20.0), entry("c", 30.0)]
    incoming = {"key": "z", "cost": 50.0, "size": 300}
    first = agent.choose_victim(cache, incoming, 9)
    rest = [e for e in cache if e.key != first]
    agent.choose_victim(rest, incoming, 9)
    assert agent.tracker.misses["z"] == 1


def test_save_and_load_round_trip(tmp_path):
    agent = SmartCacheRLPolicy(seed=4)
    path = tmp_path / "agent.npz"
    agent.save(path, {"capacity": 3})
    loaded = SmartCacheRLPolicy(path)
    cache = [entry("a", 10.0), entry("b", 500.0, frequency=3)]
    assert np.allclose(agent.keep_values(cache, 4), loaded.keep_values(cache, 4))


@pytest.mark.skipif(not CHATBOT_MODEL.is_file(), reason="trained chatbot agent missing")
@pytest.mark.parametrize("capacity", [30, 100])
def test_trained_agent_beats_lru_on_unseen_chatbot_traffic(capacity):
    trace = generate_chatbot_workload(6000, seed=30999)
    simulator = CacheSimulator(capacity=capacity)
    rl = simulator.run(trace, SmartCacheRLPolicy(CHATBOT_MODEL))
    lru = simulator.run(trace, LRUPolicy())
    assert rl["total_miss_cost_ms"] < lru["total_miss_cost_ms"]


@pytest.mark.skipif(not DEMO_MODEL.is_file(), reason="trained demo agent missing")
def test_trained_demo_agent_beats_lru():
    trace = generate_workload(3000, seed=30999, drift=True)
    simulator = CacheSimulator(capacity=3)
    rl = simulator.run(trace, SmartCacheRLPolicy(DEMO_MODEL))
    lru = simulator.run(trace, LRUPolicy())
    assert rl["total_miss_cost_ms"] < 0.6 * lru["total_miss_cost_ms"]
