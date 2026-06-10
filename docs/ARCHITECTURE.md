# RoboForge architecture

## Data model

The unit of robot learning data is the **episode**: dense `[T, D]` arrays keyed in the style of
LeRobot datasets (`observation.state`, `observation.velocity`, `observation.imu`, `action`,
plus named extras). Episodes serialize to a single compressed `.npz` with metadata embedded as
JSON, so an episode is always one atomic, self-describing file (`roboforge/schema.py`).

The wire-level unit is the **telemetry frame**: a Pydantic model snapshotting one control tick
(joints, IMU, contacts, battery, faults, status). Frames are validated at the boundary and
serialized straight to JSON for WebSocket clients.

## Live path

```
HumanoidSimulator (50 Hz each) --> TelemetryHub --> WebSocket clients (10 Hz decimated)
                                        |
                                   REST snapshots
```

- `telemetry/simulator.py` — CPG-style gait generator: phase-coupled sinusoids with legs locked
  half a cycle apart, first-order target tracking, encoder noise, a quadratic-heating /
  Newtonian-cooling motor thermal model, battery drain, and three injectable fault modes
  (`overheat`, `imu_dropout`, `encoder_glitch`). Deterministic under a seed, which makes every
  downstream test reproducible.
- `telemetry/hub.py` — single-producer, multi-consumer fan-out. Bounded per-subscriber queues
  drop the *oldest* frame on overflow: lossy-but-live semantics. Drop counts are surfaced in
  `/api/health` so observability of the observability layer is free.
- `api/app.py` — one background task steps the whole fleet; WebSocket handlers are pure
  consumers. Swapping the simulator for a real ingest adapter (ROS 2 bridge, MQTT, Kafka)
  touches only the producer loop.
- `dashboard/` — React 19 + strict TypeScript. The WebSocket hook buffers frames in a ref and
  re-renders on a fixed 10 Hz UI tick, decoupling render rate from stream rate. Charts are a
  zero-dependency canvas strip-chart component (devicePixelRatio-aware, autoscaling).

## Offline path

### Pipeline (`pipeline/`)

Stages are frozen, picklable dataclasses implementing `Episode -> Episode`; rejection is an
exception carrying a reason. The runner maps a module-level worker over episodes using one of
three executors — `serial`, `process` (ProcessPoolExecutor), `ray` (optional extra) — then tars
processed episodes into fixed-size shards and writes a manifest:

```
run-<timestamp>-<id>/
  shard-00000.tar      # N .npz members, WebDataset-convention
  manifest.json        # config, per-shard sha256+bytes, rejects w/ reasons, throughput
```

Scaling story: the per-episode worker is embarrassingly parallel and the manifest is the only
coordination point. Petabyte-scale operation is the same design with object-store paths instead
of local ones — content addressing gives integrity checks, hash-based caching, and diffable
reruns for free.

### Data factory (`datafactory/`)

- **QC** (`qc.py`): six weighted, vectorized checks targeting real collection failure modes —
  non-finite values, joint-limit violations, encoder-glitch velocity spikes (median/MAD robust
  z-scores), jerk-based smoothness, frozen-sensor detection, and commanded-vs-achieved tracking
  error. Aggregated into a 0–100 score and a pass/marginal/fail gate; critical-check failures
  override the score.
- **Annotation** (`annotate.py`): heuristics label everything (activity segments from velocity
  power, gait cycles from foot-contact touchdowns, anomaly windows from spike detection); a VLM
  annotator escalates ambiguous episodes to any OpenAI-compatible endpoint with a compact
  trajectory digest instead of raw arrays.
- **Evaluation** (`report.py`): dataset-level aggregation — pass rates, grade/task/check-failure
  histograms, flagged episode ids — persisted as JSON and served by the API.

### Profiling (`profiling/`)

- **FAST tokenizer** (`tokenizer.py`): orthonormal DCT-II per action dimension over a fixed
  chunk, coefficient quantization, frequency-major flattening with zero-tail truncation, then
  BPE over the symbol stream (arXiv:2501.09747). `evaluate()` reports tokens/step, compression
  vs naive binning, and reconstruction RMSE — the trade-off curve that matters when choosing a
  tokenizer for an autoregressive VLA policy.
- **Benchmark harness** (`benchmark.py`): individually-timed iterations with warmup, reporting
  p50/p95/p99 latency (tails break control loops, means hide tails) and throughput across batch
  sizes. Backend resolution: CUDA (with per-iteration synchronize + NVTX ranges) → torch-CPU →
  NumPy reference implementation of the same MLP.

## Testing strategy

Every subsystem is tested through its public API against simulator-generated data, including
failure paths: corrupt episodes must be rejected (not crash a pipeline run), faults must be
detected by the matching QC check, starved WebSocket consumers must drop oldest-first. The
suite (35 tests) runs in CI on Python 3.11–3.13 with no GPU, no Ray, and no network.
