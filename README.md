# SmartCache-RL

**Cost-aware cache eviction learned with deep reinforcement learning.**

Classical eviction policies (LRU, LFU, FIFO) assume every miss costs the same,
so they optimise hit ratio. In real services a miss can cost 2 ms (metadata)
or several seconds (an LLM answer, a database aggregation). SmartCache-RL is
a deep Q-learning agent whose reward is **minus the retrieval cost of every
miss**, so it learns to minimise total latency, not miss count.

## Problem statement → what this repository does

| Gap in existing work | Our answer | Where |
|---|---|---|
| **Cost agnosticism**: LRU/LFU/FIFO and hit-rate RL treat every miss as cost 1 | MDP reward `r_t = -c_miss` (0 on a hit). The agent maximises total saved latency | [`rl_agent.py`](src/smartcache/policies/rl_agent.py) |
| **Static heuristics**: GDSF / Cost-LRU use fixed hand-made weights | The trade-off between reuse and cost is *learned* from reward, and can keep learning online while serving (see drift results) | [`train_rl_agent.py`](scripts/train_rl_agent.py) |
| **Heavy RL models**: RNN/Transformer over full access histories | Compact normalised per-object features (recency, local/decayed frequency, cost, ...) and one shared MLP of **1,505 weights** (no sequence model); about 25 µs per decision for 3 slots and 0.6 ms for 100 | [`object_features.py`](src/smartcache/policies/object_features.py) |
| **Adaptive cost–frequency trade-off** | Keeps slow-to-compute answers with moderate demand and evicts fast ones even if slightly more popular (see the chatbot results, where "evict the cheapest" fails badly) | results below |

## The reinforcement-learning formulation

* **State** `s_t`: one row of normalised features per cached object
  (recency, hits, recency-weighted request counts over a short and a long
  horizon, retrieval cost, ...). Only past information is used.
* **Action** `a_t`: which cached object to evict. The agent is asked only on
  a miss with a full cache.
* **Reward** `r_t`: `0` on a hit, `-c_miss` (retrieval cost in ms) on a miss.
* **Q-function.** The return `-Σ c_miss` decomposes per object (reward
  decomposition, as in Hybrid Reward Architecture, van Seijen et al. 2017):
  keeping object *i* only changes *i*'s own future misses. Therefore

  ```text
  Q(s, evict i) = const − c_i · U(x_i),      U(x) ≈ E[γ^d]
  ```

  where `d` is the number of requests until *i* is asked for again. The
  greedy action is `evict argmin_i c_i · U(x_i)`. A single shared network
  estimates `U` for every slot, so the same agent works for 3 slots or 300
  (a slot-indexed Q-network cannot do that).
* **Learning `U` by temporal-difference bootstrapping**, the core of DQN:
  * when a sampled object is requested again after `d` steps (its reward
    arrives), the target is `γ^d`;
  * otherwise, at the next decision point `d` steps later, the target is
    `γ^d · U_target(x')` from a periodically synced **target network**;
  * transitions are stored in an **experience replay** buffer (200k) and
    sampled in batches of 256;
  * exploration is **ε-greedy** over evictions (ε from 0.5 to 0.02).

  The agent never reads the future of a trace, so the same code can keep
  learning online while it serves traffic.

Training uses seeds 1000+ and model selection uses validation seeds 2000+.
Every result below uses **unseen test seeds 30000+** (or 20000+ for the
7-object workload), never used for training or selection.

## Results

All numbers come from the scripts in this repository and are reproducible
with the commands in [Reproduce everything](#reproduce-everything).
[`artifacts/results_summary.md`](artifacts/results_summary.md) holds the full
tables.

### 1. Learning curve

![learning curve](artifacts/figures/fig6_learning_curve.png)

On the chatbot workload the untrained agent (random network) spends 30.8% *more* AI time than LRU. After 16
training episodes it spends 18.4% *less* than LRU on validation traces.
The improvement comes only from the reward signal.

For the 7-object demo agent the curve ([`rl_agent_demo.curve.csv`](artifacts/rl_agent_demo.curve.csv)) is flat: the cost term in `Q = −c·U` already
ranks the objects correctly there (costs differ 125×), so learning `U` is
needed only when popularity and cost are independent, as in the chatbot workload.

### 2. Problem-statement workload: 7 objects, cache of 3 slots (10 unseen seeds)

Gap closed: 0% = LRU, 100% = exact offline optimum (dynamic programming).

| Policy | Type | Steady traffic | Drifting traffic |
|---|---|---:|---:|
| **SmartCache-RL** | Deep RL (ours) | **98.7%** | **95.8%** |
| EvictCheapest | Heuristic | 98.7% | 95.8% |
| LinUCB | Contextual bandit | 96.4% | 93.3% |
| AdaptiveGDSF | Heuristic | 78.1% | 77.9% |
| DQN (slot-indexed) | Deep RL | 50.1% | 61.3% |
| PPO (slot-indexed) | Deep RL | 44.8% | 37.1% |
| Dueling DQN (slot-indexed) | Deep RL | 31.4% | 64.3% |
| GDSF | Heuristic | 31.3% | −13.1% |
| LRU / LFU | Classical | 0% / −11.5% | 0% / −85.5% |

On this small workload costs differ by 125× (2 ms to 250 ms), so cost alone
nearly decides the answer. The agent learns a policy within 1–4% of the
offline optimum. The earlier slot-indexed DQN/PPO agents (one Q-output per
slot position) only reached 31–64%.

### 3. AI chatbot answer cache: 5,000 questions, cache of 100 answers (5 unseen seeds)

Here popularity (Zipf) and answer cost (LLM time for 40–600 tokens) are
independent, so neither "keep the popular" nor "keep the expensive" is enough.
Gap closed: 0% = LRU, 100% = best future-knowing reference (CostBelady).

| Policy | AI time on misses (s) | Hit ratio | AI time saved vs LRU | Gap closed, steady | Gap closed, drifting |
|---|---:|---:|---:|---:|---:|
| CostBelady (sees the future) | 29,649 | 51.2% | 33.0% | 100% | 100% |
| **SmartCache-RL (ours)** | **35,270** | 42.0% | **20.3%** | **61.5%** | **48.1%** |
| S3-FIFO | 37,060 | 42.3% | 16.3% | 49.3% | 42.0% |
| SIEVE | 37,732 | 41.3% | 14.7% | 44.7% | 26.3% |
| LFU | 37,925 | 41.0% | 14.3% | 43.3% | −35.2% |
| AdaptiveGDSF | 39,692 | 37.3% | 10.3% | 31.2% | 19.8% |
| GDSF | 39,904 | 37.6% | 9.8% | 29.8% | 18.7% |
| LRU | 44,254 | 30.9% | 0% | 0% | 0% |
| EvictCheapest | 56,225 | 5.0% | −27.1% | −82.0% | −89.0% |

(AI time and hit ratio: steady traffic, mean of 5 seeds.)

* SmartCache-RL is the best deployable policy and beats S3-FIFO, a strong
  modern baseline, on **5 of 5** unseen seeds in both traffic patterns.
* Its hit ratio is slightly *lower* than S3-FIFO's, yet it spends less AI
  time, because it optimises cost and not hits. This is exactly the gap named
  in the problem statement.
* "Evict the cheapest" collapses here (−82%), so cost-only rules don't
  generalise; the learned cost × reuse trade-off does.
* Decision time is about 0.6 ms for 100 cached answers (measured while other
  benchmarks shared the CPU), small next to a ~3 s LLM call it can avoid.

### 4. One model, any cache size

The same network trained at 100 answers, evaluated at 50 and 200:

| Cache size | Traffic | SmartCache-RL | S3-FIFO | SIEVE | RL beats S3-FIFO |
|---|---|---:|---:|---:|---:|
| 50 | steady | **66.3%** | 53.0% | 49.0% | 5/5 seeds |
| 50 | drifting | **56.5%** | 48.8% | 37.0% | 5/5 |
| 100 | steady | **61.5%** | 49.3% | 44.7% | 5/5 |
| 100 | drifting | **48.1%** | 42.0% | 26.3% | 5/5 |
| 200 | steady | **54.5%** | 43.7% | 40.3% | 5/5 |
| 200 | drifting | **39.0%** | 32.2% | 2.8% | 5/5 |

(Gap closed from LRU to the future-knowing reference.) **30 of 30** runs ahead
of S3-FIFO. A slot-indexed DQN would need retraining for every size.

### 5. Drift and online learning

![drift timeline](artifacts/figures/fig4_drift_timeline.png)

One 30,000-request trace whose hot topics change twice (total AI time on misses):

| Policy | Total | Phase 1 | Phase 2 | Phase 3 |
|---|---:|---:|---:|---:|
| LRU | 66,696 s | 22,374 | 22,105 | 22,217 |
| LFU | 75,586 s | 19,772 | 25,931 | 29,883 |
| S3-FIFO | 57,153 s | 19,185 | 18,793 | 19,175 |
| **SmartCache-RL** | **55,587 s** | 18,346 | 18,175 | 19,066 |
| SmartCache-RL, learning online | 55,731 s | 18,309 | 18,309 | 19,113 |

LFU keeps stale answers after each change; the agent's decayed-frequency
features let it adapt without retraining. Continuing TD learning online
while serving works safely (no degradation), but on this trace it gives no
extra gain over the already-trained agent.

**Safety guard** ([`guarded.py`](src/smartcache/policies/guarded.py)): a shadow
LRU cache tracks what LRU would have paid. A deliberately bad policy is
detected after 2,000 requests and switched to LRU (89,797 s → 68,959 s, LRU
66,283 s). In the test suite the guard does not trigger when it wraps the trained agent.

### 6. Impact

Converting the capacity-100 results with stated assumptions (₹0.5 per 1,000
output tokens, 0.6 Wh per 1,000 tokens, Indian grid 0.727 kg CO₂/kWh). At
1 million questions per day, SmartCache-RL saves, compared with LRU, per year:
**₹63 lakh, 7,600 kWh, 5.5 tonnes CO₂ and 45,500 hours of user waiting**
(steady traffic). The `/impact` page recomputes this for any traffic and price.

Figures: [`artifacts/figures/`](artifacts/figures/) (fig1 to fig6).

## Quick start

Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only torch
pip install -e ".[dev]"

pytest -q                                   # all tests
uvicorn smartcache.api.app:app --port 8000  # dashboard + live cache
```

Open <http://127.0.0.1:8000/>:

| Page | What it shows (use it in a presentation) |
|---|---|
| `/` Overview | The same 300 questions through LRU and SmartCache-RL side by side, the headline savings, and how the agent decides |
| `/explorer` Replay explorer | Step through any trace request by request: every policy's hit/miss, evicted object and running AI time. Switch to the "Original demo (7 objects)" workload with cache size 3 to include the slot-indexed DQN/Dueling DQN/PPO |
| `/impact` Impact | Benchmark results converted to rupees, kWh, CO₂ and user waiting time, for your own traffic and price |
| `/metrics-ui` Live cache | The real HTTP cache (`/objects/{key}`), with evictions by the SmartCache-RL agent, refreshed every second |
| `/catalog` Catalog | The 7 live objects with their cost and size; clicking one sends a real request |

A 30-second terminal comparison for a live demo:

```bash
python scripts/quick_compare.py --seeds 1            # LRU vs S3-FIFO vs SmartCache-RL
python scripts/quick_compare.py --seeds 1 --drift
```

## Reproduce everything

```bash
# 1. Train the agent (about 16 min on CPU) and the 7-object demo agent (1 min)
python scripts/train_rl_agent.py --workload chatbot --capacity 100
python scripts/train_rl_agent.py --workload demo --capacity 3 --requests 5000 \
    --train-traces 6 --val-traces 4 --samples 3 --gamma 0.95 \
    --output artifacts/rl_agent_demo.npz

# 2. Benchmarks on unseen seeds
python scripts/benchmark_comprehensive.py                 # 7 objects, capacity 3
python scripts/benchmark_chatbot.py --skip-linucb         # chatbot, capacity 100
python scripts/benchmark_chatbot.py --skip-linucb --capacity 50  --output artifacts/chatbot_benchmark_c50.csv
python scripts/benchmark_chatbot.py --skip-linucb --capacity 200 --output artifacts/chatbot_benchmark_c200.csv
python scripts/behaviour_experiments.py                   # drift timeline, online learning, safety guard

# 3. Reports
python scripts/impact_report.py
python scripts/make_figures.py
python scripts/results_summary.py
```

The slot-indexed baselines are trained with `scripts/train_dqn.py`,
`train_dueling_dqn.py` and `train_ppo.py` (checkpoints are included).

## Repository layout

```text
src/smartcache/
  policies/rl_agent.py          SmartCache-RL: deep Q-learning agent (ours)
  policies/object_features.py   per-object state features + NumPy MLP for inference
  policies/guarded.py           safety guard: shadow LRU, switches if the agent underperforms
  policies/*.py                 baselines: LRU, LFU, FIFO, SIEVE, S3-FIFO, CostAware,
                                EvictCheapest, GDSF, AdaptiveGDSF, LinUCB, slot-indexed
                                DQN / Dueling DQN / PPO, byte-aware DQN, Belady references
  core/cache.py                 fixed-slot cache simulator (byte_cache.py: byte budget)
  environment/                  workloads (7-object demo, AI chatbot) and Gym environments
  training/                     DQN / Dueling DQN / PPO agents for the slot-indexed baselines
  api/                          FastAPI app, dashboard pages, replay explorer
  runtime/                      thread-safe in-memory and Redis-backed live caches
  impact.py                     cost / energy / CO₂ conversion
scripts/                        training, benchmarks, figures, reports
tests/                          pytest suite
artifacts/                      trained models, benchmark CSVs, figures, results summary
```

## How to read the results

* The objective is **total miss cost** (time spent fetching on misses), not
  hit ratio. A policy can have a lower hit ratio and still be better.
* Every policy sees exactly the same request traces (paired comparison).
* Belady / CostBelady / the DP optimum read the future. They are yardsticks
  for "best possible", not deployable competitors.
* Workloads are synthetic, with stated assumptions (Zipf popularity,
  log-normal answer lengths, LLM time = 300 ms + 12 ms per token). They are
  not measurements of a production system.

## Additional experiments and deployment

These parts are not needed for the core result. They show that the cache
runs as a real service.

### Real SQLite origin

The default API still uses the deterministic simulated origin. To create a
real local SQLite origin and measure actual SQL execution time and serialized
response sizes, run:

```bash
python scripts/init_demo_db.py
python scripts/profile_sqlite_origin.py \
    --database data/origin.sqlite \
    --repeats 15
```

The database contains deterministic synthetic products and purchases. The
adapter executes real read-only SQL for metadata, user profiles, API rows,
aggregations, embeddings, reports, and a search index. This is a local
integration demonstration, not a production database benchmark.

Use the SQLite origin with the API:

```bash
export ORIGIN_BACKEND=sqlite
export SQLITE_DATABASE=data/origin.sqlite
export ORIGIN_PROFILE=configs/sqlite_profile.json
export CACHE_POLICY=rl

uvicorn smartcache.api.app:app \
    --host 127.0.0.1 \
    --port 8000
```

The profile supplies the DQN/cache cost and size estimates while every miss
still measures the actual SQLite load duration.

Generated local files are ignored by Git:

```text
data/origin.sqlite
configs/sqlite_profile.json
```

### Byte-capacity DQN (separate model)

The byte simulator enforces both a byte budget and a maximum object count.
Objects larger than the byte budget are served but bypass cache admission.
An incoming object can evict multiple resident objects.

Run the baseline comparison:

```bash
python scripts/benchmark_byte.py \
    --capacity-bytes 24576 \
    --requests 5000 \
    --seed 2026
```

Train the byte-aware DQN. The fixed feature scales are persisted in the
checkpoint as `byte_cache_v2` metadata:

```bash
python scripts/train_byte_dqn.py \
    --episodes 100 \
    --requests 1000 \
    --capacity-bytes 24576 \
    --max-objects 16 \
    --cost-scale-ms 250 \
    --size-scale-bytes 32768 \
    --batch-size 64 \
    --seed 42
```

Benchmark all byte-capacity policies:

```bash
python scripts/benchmark_byte_rl.py \
    --checkpoint artifacts/byte_dqn_best.pt \
    --capacity-bytes 24576 \
    --max-objects 16 \
    --requests 5000 \
    --seed 2026
```

Run multi-seed evaluation:

```bash
python scripts/evaluate_byte_generalization.py \
    --checkpoint artifacts/byte_dqn_best.pt \
    --capacity-bytes 24576 \
    --max-objects 16 \
    --requests 5000 \
    --seed-start 20000 \
    --seed-count 10
```

For an independent 30-seed report, use a seed range not used for training or
checkpoint selection:

```bash
python scripts/evaluate_byte_generalization.py \
    --checkpoint artifacts/byte_dqn_best.pt \
    --capacity-bytes 24576 \
    --max-objects 16 \
    --requests 5000 \
    --seed-start 30000 \
    --seed-count 30 \
    --output artifacts/byte_generalization_test_results.csv
```

The evaluator reports mean and standard deviation, paired bootstrap 95%
confidence intervals, per-seed win counts for miss cost and net cost, policy
overhead, hit ratio, evictions, peak bytes, and budget-violation flags.

The byte-DQN training script uses episode seeds beginning at the configured
training seed (default `42`) and validation seeds offset by `100000` and
`200000`. Reserve the independent test range beginning at `30000` for final
evaluation, and do not use those results to select a checkpoint.

Do not compare absolute miss costs from the fixed-slot and byte-capacity
benchmarks directly. They use different constraints and therefore represent
different experiments.

The final independent test run reported these DQN-Byte miss-cost reductions:

| Workload | Baseline | Reduction | 95% paired bootstrap CI | Wins |
|---|---|---:|---:|---:|
| Stationary | LRU | 2.16% | 1.30%-2.98% | 25/30 |
| Stationary | LFU | 2.74% | 1.82%-3.64% | 26/30 |
| Stationary | CostAware | 3.12% | 2.28%-3.95% | 26/30 |
| Drifting | LRU | 9.22% | 8.75%-9.70% | 30/30 |
| Drifting | LFU | 25.53% | 24.94%-26.08% | 30/30 |
| Drifting | CostAware | 6.95% | 6.00%-7.84% | 29/30 |

These held-out test results were not used for checkpoint selection.

### FastAPI service

#### SQLite-backed application

Create the database and profile first:

```bash
python scripts/init_demo_db.py
python scripts/profile_sqlite_origin.py \
    --database data/origin.sqlite \
    --repeats 15
```

Then start the application:

```bash
export ORIGIN_BACKEND=sqlite
export SQLITE_DATABASE="$PWD/data/origin.sqlite"
export ORIGIN_PROFILE="$PWD/configs/sqlite_profile.json"
export CACHE_POLICY=rl

uvicorn smartcache.api.app:app \
    --host 127.0.0.1 \
    --port 8000
```

Available endpoints:

```text
GET /
GET /health
GET /objects
GET /objects/{key}
GET /metrics
GET /runtime-info
GET /catalog
GET /metrics-ui
GET /simulation
GET /explorer
GET /docs
```

Browser pages:

```text
http://127.0.0.1:8000/
http://127.0.0.1:8000/catalog
http://127.0.0.1:8000/metrics-ui
http://127.0.0.1:8000/explorer
```

The home page shows the active origin, policy, and cache capacity. The catalog
shows each cacheable object with profiled retrieval cost and response size;
clicking an object issues a real request through the cache. The metrics page
refreshes every second.

`/objects` and `/metrics` remain JSON APIs for scripts and monitoring. Live
metrics count only requests to `/objects/{key}`; opening UI pages does not
generate cache traffic. Metrics reset when the server restarts.

The Simulation Explorer replays one identical request trace through
SmartCache-RL, LRU, LFU, FIFO, SIEVE, S3-FIFO, CostAware, EvictCheapest, GDSF,
AdaptiveGDSF, LinUCB, and the compatible slot-indexed DQN, Dueling DQN, and PPO
checkpoints. SmartCache-RL uses `artifacts/rl_agent.npz` for the chatbot
workload and `artifacts/rl_agent_demo.npz` for the 7-object demo (override
with `CACHE_SIMULATION_RL_MODEL` / `CACHE_SIMULATION_RL_DEMO_MODEL`). It shows each request's hit/miss result,
cache contents, evicted object, reward, policy overhead, and cumulative cost.
Policies are grouped by family and can be hidden; a "Focus policy" selector
chooses which policy's decision and cache are shown in detail; the cumulative
table is ranked by miss cost up to the current request and shows the change
versus LRU. Every replay builds fresh policy instances, so stateful policies
(GDSF, AdaptiveGDSF, LinUCB) do not carry state between replays.

The slot-indexed checkpoints were trained for 3 slots. At any other capacity the
explorer skips DQN, Dueling DQN, and PPO and says so on the page. Checkpoint
paths can be overridden with `CACHE_SIMULATION_CHECKPOINT`,
`CACHE_SIMULATION_DUELING_CHECKPOINT`, and `CACHE_SIMULATION_PPO_CHECKPOINT`. This replay is separate from the live API cache
and does not change `/metrics`.

The byte-aware DQN has a different observation/action space and should be
evaluated with the byte-capacity scripts rather than loaded into the fixed-slot
explorer.

Useful API checks:

```bash
curl http://127.0.0.1:8000/
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/objects
curl http://127.0.0.1:8000/runtime-info
curl -i http://127.0.0.1:8000/objects/aggregation
curl -i http://127.0.0.1:8000/objects/aggregation
curl http://127.0.0.1:8000/metrics
```

The first repeated object request should be a miss and the second a hit. Then
open `/metrics-ui` or call `/metrics` to see the updated counters.

### Shared Redis cache

Install the optional runtime dependencies and start Redis:

```bash
python -m pip install -e ".[dev]"
docker run -d \
  --name smartcache-redis \
  --restart unless-stopped \
  -p 127.0.0.1:6379:6379 \
  redis:7-alpine
docker exec smartcache-redis redis-cli ping
```

Run the API with coordinated shared admission:

```bash
export CACHE_BACKEND=redis
export REDIS_URL=redis://127.0.0.1:6379/0
export CACHE_REDIS_NAMESPACE=smartcache:byte:v2
export CACHE_POLICY=rl          # or dqn-byte with CACHE_CHECKPOINT=artifacts/byte_dqn_best.pt

uvicorn smartcache.api.app:app --host 127.0.0.1 --port 8000
```

Redis is a startup requirement when selected; the API does not silently
pretend that a local cache is shared. The runtime performs a second lookup
after acquiring the admission lock to avoid duplicate admissions.

Run the reconciliation test:

```bash
REDIS_URL=redis://127.0.0.1:6379/15 pytest -q tests/test_redis_store.py
```

### HTTP load testing

With the API running, measure real HTTP behavior:

```bash
python scripts/load_test_http.py \
  --base-url http://127.0.0.1:8000 \
  --requests 5000 \
  --concurrency 20 \
  --output artifacts/http_load.json
```

Repeat with concurrency `1`, `10`, `50`, and `100`. The report records
completed responses, transport errors, error rate, throughput, p50, p95, p99,
HTTP status counts, and cache result headers.

The final SQLite-origin and Redis-cache run used 500 requests at each level.
Every level returned 500 HTTP 200 responses with zero errors:

| Concurrency | Throughput | p50 | p95 | p99 |
|---:|---:|---:|---:|---:|
| 1 | 127.03 req/s | 6.88 ms | 12.05 ms | 16.23 ms |
| 10 | 171.91 req/s | 8.86 ms | 311.04 ms | 520.72 ms |
| 50 | 245.71 req/s | 31.42 ms | 745.08 ms | 1261.50 ms |
| 100 | 227.38 req/s | 188.12 ms | 892.90 ms | 1427.43 ms |

Raw reports are stored as `artifacts/http_load_1.json`,
`artifacts/http_load_10.json`, `artifacts/http_load_50.json`, and
`artifacts/http_load_100.json`.

### Checkpoint registry

The registry keeps versioned checkpoint copies, SHA-256 hashes, and an atomic
active manifest. Fixed-slot and byte-aware checkpoints remain separate:

```bash
python scripts/checkpoint_registry.py promote \
  --source artifacts/dqn_best.pt \
  --model-type fixed_slot
python scripts/checkpoint_registry.py promote \
  --source artifacts/byte_dqn_best.pt \
  --model-type byte
python scripts/checkpoint_registry.py status
python scripts/checkpoint_registry.py rollback --model-type byte
```

With `CACHE_POLICY=dqn-byte` and `CACHE_CHECKPOINT` unset, the API uses and verifies the active byte
registry entry when available. Set `CACHE_FALLBACK_POLICY=lru` (or
`cost-aware` for `dqn-byte`) for an explicit startup fallback when a model file
is missing. Runtime fallback events appear as
`policy_fallback_errors` in `/metrics`.

### Docker Compose

After creating `data/origin.sqlite` and `configs/sqlite_profile.json`:

```bash
docker compose up -d --build
curl -f http://127.0.0.1:8000/health
curl -i http://127.0.0.1:8000/objects/aggregation
curl -i http://127.0.0.1:8000/objects/aggregation
docker compose down
```

### Docker

The Docker image includes the application source and a trained byte-aware
checkpoint:

```bash
docker build -t smart-cache-rl:latest .
docker run --rm \
    --name smart-cache-rl \
    -p 8001:8000 \
    smart-cache-rl:latest
```

The host uses port 8001 in this example so a local Uvicorn server can continue
using port 8000. Verify from another terminal:

```bash
curl http://127.0.0.1:8001/health
curl http://127.0.0.1:8001/metrics
```

The Docker Compose configuration and Redis service were validated. A
standalone application-image build/run and container health probe should be
run before treating the image itself as verified.

#### Infrastructure validation (earlier run)

An earlier infrastructure validation (SQLite, Redis, load tests, rollback) is in
[`runtime-validation-report.md`](runtime-validation-report.md). The core
checklist is complete. Browser rendering remains unverified because Playwright
browser installation requires interactive `sudo` access in the validation
environment. The project intentionally remains on the `byte_cache_v2` feature
schema; `byte_cache_v3` is not implemented or claimed.
