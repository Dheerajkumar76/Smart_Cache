"""Train the SmartCache-RL agent (deep Q-learning, reward = -miss cost).

The agent runs the cache on training traces, choosing evictions
epsilon-greedily. Rewards arrive only when objects are requested again, and
the value network is updated by TD bootstrapping from a replay buffer with a
target network. It never reads the future of a trace.

After every training trace the greedy policy is scored on validation traces
and the best network is kept. Seeds: training 1000+, validation 2000+.
Benchmarks use 30000+, so test traces are never seen during training.

Examples:
    python scripts/train_rl_agent.py --workload chatbot --capacity 100
    python scripts/train_rl_agent.py --workload demo --capacity 3 \
        --requests 5000 --gamma 0.9 --output artifacts/rl_agent_demo.npz
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from statistics import mean

import torch

from smartcache.core.cache import CacheSimulator
from smartcache.environment.chatbot_workload import generate_chatbot_workload
from smartcache.environment.workload import generate_workload
from smartcache.policies.lru import LRUPolicy
from smartcache.policies.rl_agent import SmartCacheRLPolicy

GENERATORS = {"chatbot": generate_chatbot_workload, "demo": generate_workload}


def make_traces(workload: str, seed_start: int, count: int, requests: int):
    generate = GENERATORS[workload]
    # Alternate steady and drifting traffic so both are learned.
    return [
        generate(requests, seed=seed_start + i, drift=i % 2 == 1) for i in range(count)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the SmartCache-RL agent")
    parser.add_argument("--workload", choices=sorted(GENERATORS), default="chatbot")
    parser.add_argument("--capacity", type=int, default=100)
    parser.add_argument("--requests", type=int, default=20000)
    parser.add_argument("--train-traces", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--val-traces", type=int, default=2)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=0.5)
    parser.add_argument("--epsilon-end", type=float, default=0.02)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--samples", type=int, default=8, help="objects sampled per decision")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="artifacts/rl_agent.npz")
    parser.add_argument("--log", default=None, help="CSV learning curve (default: next to output)")
    args = parser.parse_args()
    torch.set_num_threads(1)  # the network is tiny; extra threads only add overhead

    train = make_traces(args.workload, 1000, args.train_traces, args.requests)
    validation = make_traces(args.workload, 2000, args.val_traces, args.requests)
    simulator = CacheSimulator(capacity=args.capacity)

    def validate(policy_factory) -> float:
        return mean(
            simulator.run(trace, policy_factory())["total_miss_cost_ms"]
            for trace in validation
        )

    lru_cost = validate(LRUPolicy)
    print(f"Validation LRU miss cost: {lru_cost:,.0f} ms", flush=True)

    agent = SmartCacheRLPolicy(
        learning=True,
        gamma=args.gamma,
        learning_rate=args.lr,
        hidden=args.hidden,
        samples_per_decision=min(args.samples, args.capacity),
        seed=args.seed,
    )
    untrained = agent.export()
    untrained_cost = validate(lambda: SmartCacheRLPolicy(untrained, gamma=args.gamma))
    rows = [{"episode": 0, "epsilon": "", "train_miss_cost_ms": "", "td_loss": "",
             "updates": 0, "val_miss_cost_ms": round(untrained_cost, 1),
             "val_vs_lru_pct": round((lru_cost - untrained_cost) / lru_cost * 100, 2)}]
    print(f"Untrained agent: {untrained_cost:,.0f} ms", flush=True)

    total = args.epochs * len(train)
    decay_over = max(1, int(total * 0.7))
    best_cost, best_episode = float("inf"), 0
    episode = 0
    for _ in range(args.epochs):
        for trace in train:
            agent.epsilon = max(
                args.epsilon_end,
                args.epsilon_start * (1 - episode / decay_over),
            )
            agent.reset_episode()
            started = time.time()
            result = simulator.run(trace, agent)
            episode += 1
            model = agent.export()
            cost = validate(lambda: SmartCacheRLPolicy(model, gamma=args.gamma))
            loss = mean(agent.losses[-1000:]) if agent.losses else 0.0
            rows.append({
                "episode": episode,
                "epsilon": round(agent.epsilon, 3),
                "train_miss_cost_ms": round(result["total_miss_cost_ms"], 1),
                "td_loss": round(loss, 5),
                "updates": agent.updates,
                "val_miss_cost_ms": round(cost, 1),
                "val_vs_lru_pct": round((lru_cost - cost) / lru_cost * 100, 2),
            })
            print(
                f"episode {episode}/{total} eps={agent.epsilon:.2f} "
                f"train={result['total_miss_cost_ms']:,.0f} loss={loss:.4f} "
                f"val={cost:,.0f} ({(lru_cost - cost) / lru_cost * 100:+.1f}% vs LRU) "
                f"[{time.time() - started:.0f}s]",
                flush=True,
            )
            # On ties keep the later (more trained) network.
            if cost <= best_cost:
                best_cost, best_episode = cost, episode
                agent.save(args.output, {
                    "workload": args.workload,
                    "capacity": args.capacity,
                    "gamma": args.gamma,
                    "hidden": args.hidden,
                    "episode": episode,
                    "validation_miss_cost_ms": round(cost, 1),
                })

    log_path = Path(args.log or Path(args.output).with_suffix(".curve.csv"))
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"\nBest validation miss cost {best_cost:,.0f} ms at episode {best_episode} "
        f"({(lru_cost - best_cost) / lru_cost * 100:+.1f}% vs LRU). "
        f"Saved {args.output}; learning curve {log_path}"
    )


if __name__ == "__main__":
    main()
