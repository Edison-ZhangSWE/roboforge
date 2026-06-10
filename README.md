# RoboForge

**A data engine and observability platform for humanoid robot learning.**

RoboForge is an end-to-end toolkit for teams training embodied AI models: stream live robot
telemetry to a real-time dashboard, profile policy inference and action-tokenization efficiency,
run parallel sharded preprocessing over fleets of recorded episodes, and gate training data with
automated quality control and annotation.

## Subsystems

| Subsystem | What it does |
| --- | --- |
| `roboforge.telemetry` | Physics-inspired humanoid telemetry simulator + async fan-out hub |
| `roboforge.api` | FastAPI service: WebSocket telemetry streaming + fleet/pipeline REST API |
| `dashboard/` | React + TypeScript real-time operations dashboard |
| `roboforge.profiling` | Policy inference benchmarks + FAST-style action tokenizer profiling |
| `roboforge.pipeline` | Parallel, content-addressed, sharded episode preprocessing |
| `roboforge.datafactory` | Automated QC, trajectory anomaly detection, auto-annotation |

## Quickstart

```bash
pip install -e .[dev]
roboforge --help
```

More documentation coming as subsystems land.
