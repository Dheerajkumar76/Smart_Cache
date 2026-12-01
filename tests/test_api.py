from pathlib import Path
from fastapi.testclient import TestClient

from smartcache.api.app import create_app
from smartcache.api.demo_origin import OriginSpec
from smartcache.api.simulation import build_simulation
from smartcache.policies.lru import LRUPolicy


def test_first_request_misses_and_second_hits():
    specs = {"alpha": OriginSpec(2.0, 10, ord("A"))}
    load_calls = []

    def loader(key):
        load_calls.append(key)
        return b"A" * 10

    app = create_app(
        policy_factory=LRUPolicy,
        origin_specs=specs,
        origin_loader=loader,
        capacity_bytes=100,
        max_objects=4,
        cache_backend="memory",
    )
    with TestClient(app) as client:
        first = client.get("/objects/alpha")
        second = client.get("/objects/alpha")
        assert first.status_code == 200
        assert first.headers["X-Cache"] == "MISS"
        assert len(first.content) == 10
        assert second.status_code == 200
        assert second.headers["X-Cache"] == "HIT"
        assert load_calls == ["alpha"]


def test_home_and_runtime_info_are_available():
    app = create_app(
        policy_factory=LRUPolicy,
        origin_specs={"alpha": OriginSpec(2.0, 10, ord("A"))},
        origin_loader=lambda key: b"A" * 10,
        capacity_bytes=100,
        max_objects=4,
        cache_backend="memory",
    )
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        info = client.get("/runtime-info")
        assert info.status_code == 200
        assert info.json()["origin_backend"] == "demo"
        assert info.json()["objects"] == ["alpha"]
        assert client.get("/catalog").status_code == 200
        assert client.get("/metrics-ui").status_code == 200


def test_origin_failure_is_returned_and_not_cached():
    specs = {"broken": OriginSpec(2.0, 10, ord("B"))}
    app = create_app(
        policy_factory=LRUPolicy,
        origin_specs=specs,
        origin_loader=lambda key: (_ for _ in ()).throw(
            OSError("origin unavailable")
        ),
        capacity_bytes=100,
        max_objects=4,
        cache_backend="memory",
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/objects/broken")
        assert response.status_code == 500
        assert app.state.cache.snapshot_metrics()["objects"] == 0


def test_invalid_checkpoint_uses_explicit_fallback(monkeypatch):
    monkeypatch.setenv("CACHE_POLICY", "dqn-byte")
    monkeypatch.setenv("CACHE_CHECKPOINT", "/tmp/does-not-exist.pt")
    monkeypatch.setenv("CACHE_FALLBACK_POLICY", "lru")
    app = create_app(
        origin_specs={"alpha": OriginSpec(2.0, 10, ord("A"))},
        origin_loader=lambda key: b"A" * 10,
        cache_backend="memory",
        capacity_bytes=100,
        max_objects=4,
    )

    with TestClient(app) as client:
        response = client.get("/objects/alpha")

    assert response.status_code == 200
    assert app.state.cache.policy.name == "LRU"


BASE_SIMULATION_POLICIES = [
    "LRU",
    "LFU",
    "FIFO",
    "SIEVE",
    "S3-FIFO",
    "CostAware",
    "EvictCheapest",
    "GDSF",
    "AdaptiveGDSF",
    "LinUCB_Bandit",
]
ALL_SIMULATION_POLICIES = BASE_SIMULATION_POLICIES + ["DQN", "DuelingDQN", "PPO"]


def test_simulation_uses_fixed_slot_dqn_checkpoint():
    result = build_simulation(
        scenario="stationary",
        seed=2026,
        requests_count=5,
        capacity=3,
        checkpoint="artifacts/dqn_best.pt",
        dueling_checkpoint="artifacts/dueling_dqn_best.pt",
        ppo_checkpoint="artifacts/ppo_best.pt",
    )

    assert [policy["policy"] for policy in result["policies"]] == (
        ALL_SIMULATION_POLICIES
    )
    families = {policy["policy"]: policy["family"] for policy in result["policies"]}
    assert families["LinUCB_Bandit"] == "Contextual bandit"
    assert families["PPO"] == "Deep RL, slot-indexed"


def test_simulation_skips_learned_models_for_other_capacities():
    result = build_simulation(
        scenario="drifting",
        seed=7,
        requests_count=40,
        capacity=4,
        checkpoint="artifacts/dqn_best.pt",
        dueling_checkpoint="artifacts/dueling_dqn_best.pt",
        ppo_checkpoint="artifacts/ppo_best.pt",
    )

    assert [policy["policy"] for policy in result["policies"]] == (
        BASE_SIMULATION_POLICIES
    )


def test_simulation_endpoint_includes_new_policies():
    app = create_app(cache_backend="memory")
    with TestClient(app) as client:
        response = client.get(
            "/simulation",
            params={"scenario": "drifting", "seed": 11, "requests": 60, "capacity": 3},
        )

    assert response.status_code == 200
    names = [policy["policy"] for policy in response.json()["policies"]]
    expected = BASE_SIMULATION_POLICIES + ["DQN", "DuelingDQN", "PPO"]
    if Path("artifacts/rl_agent_demo.npz").is_file():
        expected = BASE_SIMULATION_POLICIES + ["SmartCache-RL", "DQN", "DuelingDQN", "PPO"]
    assert names == expected


def test_simulation_replays_are_independent():
    kwargs = dict(
        scenario="drifting", seed=99, requests_count=120, capacity=3, checkpoint=None
    )
    first = build_simulation(**kwargs)
    second = build_simulation(**kwargs)

    def outcomes(result):
        return [
            (p["policy"], p["summary"]["hits"], p["summary"]["total_miss_cost_ms"])
            for p in result["policies"]
        ]

    assert outcomes(first) == outcomes(second)
