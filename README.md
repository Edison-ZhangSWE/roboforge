# RoboForge

**A data engine and observability platform for humanoid robot learning.**

![Python](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue)
![TypeScript](https://img.shields.io/badge/dashboard-React%2019%20%2B%20TypeScript-3178c6)
![License](https://img.shields.io/badge/license-MIT-green)
![Lint](https://img.shields.io/badge/lint-ruff-d7ff64)

Training embodied AI models is a data problem before it is a model problem. RoboForge is an
end-to-end toolkit covering the full loop: **stream** live robot telemetry to a real-time
operations dashboard, **profile** policy inference and action-tokenization efficiency,
**preprocess** fleets of recorded episodes into training-ready shards in parallel, and **gate**
what enters the training set with automated QC and annotation.

Everything runs locally with zero external services: a deterministic, physics-inspired 30-DoF
humanoid simulator generates realistically structured telemetry (CPG walking gaits, motor
thermals, battery drain, injectable sensor faults), so every subsystem is exercised the same way
real robot logs would exercise it.

![RoboForge live dashboard demo: streaming joint/IMU/health telemetry with overheat and imu_dropout fault injection](docs/demo.gif)

## Subsystems

| Pillar | Module | What it does |
| --- | --- | --- |
| Fullstack telemetry | `roboforge.telemetry` + `roboforge.api` + `dashboard/` | 50 Hz simulated fleet → async fan-out hub → WebSocket → live React/TS dashboard with canvas strip charts and fault injection |
| Model optimization | `roboforge.profiling` | FAST-style action tokenizer (DCT + quantization + BPE) with compression/fidelity metrics, plus a policy-inference benchmark reporting p50/p95/p99 latency across batch sizes (CUDA via PyTorch when available, NumPy fallback everywhere) |
| MLOps & infra | `roboforge.pipeline` | Parallel validate → resample → filter → normalize pipeline emitting content-addressed, WebDataset-style tar shards with full run manifests |
| Data factory | `roboforge.datafactory` | Automated QC (robust-statistics anomaly detection), two-tier auto-annotation (heuristics + optional VLM escalation), dataset evaluation reports |

## Architecture

```mermaid
flowchart LR
    subgraph live [Live path]
        SIM[Humanoid simulators 50 Hz] --> HUB[Telemetry hub - async fan-out]
        HUB -->|WebSocket 10 Hz| DASH[React dashboard]
        API[FastAPI REST] --> DASH
    end
    subgraph offline [Offline path]
        SIM -->|record| RAW[(raw episodes .npz)]
        RAW --> PIPE[Pipeline: validate, resample, filter, normalize]
        PIPE --> SHARDS[(tar shards + sha256 manifest)]
        RAW --> QC[QC + auto-annotation]
        QC --> REP[(evaluation reports)]
        SHARDS --> TOK[FAST tokenizer profiling]
    end
    REP --> API
    SHARDS --> API
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # .venv\Scripts\activate on Windows
pip install -e .[dev]
```

Run the live stack (two terminals):

```bash
roboforge serve                  # fleet API on :8000 (REST + WebSocket)
cd dashboard && npm install && npm run dev   # dashboard on :5173
```

Open http://localhost:5173 — four simulated humanoids stream live joint/IMU/health
telemetry. Use the per-robot dropdown to inject `overheat`, `imu_dropout`, or
`encoder_glitch` faults and watch status propagate.

Run the offline data path:

```bash
roboforge record --episodes 24 --steps 600    # record raw episodes
roboforge pipeline --workers 4                # preprocess into tar shards + manifest
roboforge qc --input data/raw                 # QC + annotation -> evaluation report
roboforge profile tokenizer                   # action-tokenization efficiency
roboforge profile policy --batches 1,16,128   # inference latency percentiles
```

Or the whole thing in one container:

```bash
docker compose up --build        # API + built dashboard on :8000
```

## Measured results

Reproduce with `roboforge profile tokenizer` / `roboforge profile policy`. Numbers below were
measured on a consumer laptop CPU (NumPy backend) — the harness auto-selects CUDA when
PyTorch sees a GPU (`pip install -e .[gpu]`), synchronizing per iteration and emitting NVTX
ranges for Nsight Systems correlation.

**FAST action tokenizer** (50-step chunks, 30 action dims, 256 BPE merges):

| Metric | Value |
| --- | --- |
| Tokens per timestep | **2.46** (vs 30 for naive per-dim binning) |
| Compression vs naive | **12.2x** |
| Reconstruction RMSE | **0.0048 rad** (~0.3°) |
| Encode throughput | **17,550 steps/s** (single core) |

Fewer tokens per action chunk directly multiplies autoregressive VLA training and inference
throughput — that is the whole point of frequency-space tokenization, and this harness puts a
number on the compression/fidelity trade-off for any `scale` setting.

**Policy inference** (4-layer, 512-wide MLP):

| Batch | Throughput | p50 | p99 | Fits 50 Hz control budget |
| --- | --- | --- | --- | --- |
| 1 | 18,058 samples/s | 0.055 ms | 0.066 ms | yes |
| 16 | 22,188 samples/s | 0.405 ms | 2.75 ms | yes |
| 128 | 93,200 samples/s | 1.34 ms | 2.00 ms | yes |

**Pipeline**: 24 episodes → 3 content-addressed shards in 0.56 s (42.8 ep/s, 4 process workers).

## Design decisions

- **Lossy-but-live streaming.** Each WebSocket subscriber gets a bounded queue that drops the
  oldest frame when full. A slow dashboard tab can never backpressure the control-rate producer
  or other clients — the correct failure mode for an operations view.
- **Spec-based normalization, not dataset statistics.** Joint-space arrays are scaled by the
  robot's published limits, so the mapping is identical across pipeline runs and robots: no
  train/serve skew from drifting normalization stats.
- **Content-addressed shards.** Every shard carries its sha256 in the run manifest. Training
  jobs can verify integrity, cache by hash, and diff reruns. The shard+manifest design is what
  lets the same pipeline scale out: the `ray` executor fans the identical per-episode worker
  across a cluster (`pip install -e .[ray]`, `--executor ray`) with zero code changes.
- **Robust statistics in QC.** Anomaly checks use median/MAD z-scores instead of mean/std —
  a detector hunting for spikes must not let the spike inflate its own threshold.
- **Two-tier annotation.** Deterministic signal-processing heuristics (gait cycles, activity
  segments, anomaly windows) label every episode for free; an OpenAI-compatible VLM endpoint is
  an optional escalation path for the ambiguous long tail — the cost structure of a real data
  factory.
- **Graceful degradation everywhere.** CUDA → torch-CPU → NumPy; Ray → process pool → serial.
  The full test suite runs in CI with zero GPU or cluster dependencies.

## Testing

```bash
pytest          # 35 tests across all subsystems
ruff check src tests
cd dashboard && npm run build    # strict TypeScript
```

CI (GitHub Actions) runs the Python matrix (3.11–3.13) plus the dashboard typecheck/build on
every push.

## Roadmap

- Video modality: per-episode MP4 ingest, frame-level QC (blur/exposure), VLM keyframe captioning
- LeRobot dataset export for direct GR00T/pi0-style VLA fine-tuning
- `torch.profiler` traces + kernel-level tokenizer benchmarks on CUDA
- Dashboard pages for pipeline runs and QC reports (data already served by the API)

## License

MIT
