"""RoboForge command-line interface."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

app = typer.Typer(name="roboforge", help="Data engine for humanoid robot learning.",
                  no_args_is_help=True)
profile_app = typer.Typer(help="Throughput and tokenization-efficiency benchmarks.",
                          no_args_is_help=True)
app.add_typer(profile_app, name="profile")
console = Console()


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind address."),
    port: int = typer.Option(8000, help="Bind port."),
    fleet_size: int = typer.Option(4, help="Number of simulated robots."),
    stream_hz: float = typer.Option(10.0, help="WebSocket stream rate per robot."),
) -> None:
    """Run the fleet telemetry API (REST + WebSocket)."""
    import uvicorn

    from roboforge.api import create_app

    console.print(f"[bold green]RoboForge[/] fleet API on http://{host}:{port} "
                  f"({fleet_size} robots, {stream_hz} Hz stream)")
    uvicorn.run(create_app(fleet_size=fleet_size, stream_hz=stream_hz), host=host, port=port)


@app.command()
def record(
    out_dir: Path = typer.Option(Path("data/raw"), help="Output directory for episodes."),
    episodes: int = typer.Option(20, help="Number of episodes to record."),
    steps: int = typer.Option(500, help="Control steps per episode (50 Hz)."),
    robots: int = typer.Option(4, help="Number of distinct simulated robots."),
    seed: int = typer.Option(0, help="Base RNG seed."),
) -> None:
    """Record simulated episodes to disk as compressed .npz files."""
    from roboforge.telemetry import HumanoidSimulator

    tasks = ["walk_forward", "walk_turn_left", "walk_turn_right", "march_in_place"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(episodes):
        robot = f"rf-{(i % robots) + 1:02d}"
        sim = HumanoidSimulator(robot, gait_hz=1.1 + 0.1 * (i % robots), seed=seed + i)
        ep = sim.generate_episode(steps, task=tasks[i % len(tasks)])
        path = ep.save(out_dir / f"{ep.meta.episode_id}.npz")
        console.print(f"  [{i + 1}/{episodes}] {robot} {ep.meta.task:>16} -> {path}")
    console.print(f"[bold green]Recorded {episodes} episodes[/] in {out_dir}")


@app.command()
def pipeline(
    input_dir: Path = typer.Option(Path("data/raw"), "--input", help="Raw episode directory."),
    output_dir: Path = typer.Option(Path("data/processed"), "--output", help="Shard output dir."),
    target_fps: float = typer.Option(25.0, help="Resample target rate."),
    shard_size: int = typer.Option(8, help="Episodes per tar shard."),
    workers: int = typer.Option(4, help="Parallel workers."),
    executor: str = typer.Option("process", help="process | serial | ray"),
) -> None:
    """Run the preprocessing pipeline: validate -> resample -> filter -> normalize -> shard."""
    from roboforge.pipeline import PipelineConfig, run_pipeline

    config = PipelineConfig(
        target_fps=target_fps, shard_size=shard_size, workers=workers, executor=executor
    )
    manifest = run_pipeline(input_dir, output_dir, config)
    console.print(
        f"[bold green]run {manifest.run_id}[/]: "
        f"{manifest.episodes_out}/{manifest.episodes_in} episodes -> "
        f"{len(manifest.shards)} shards ({manifest.bytes_out / 1e6:.1f} MB) "
        f"in {manifest.wall_time_s}s ({manifest.episodes_per_s} ep/s, {executor} executor)"
    )
    for name, reason in manifest.rejected.items():
        console.print(f"  [yellow]rejected[/] {name}: {reason}")


@app.command()
def qc(
    input_dir: Path = typer.Option(Path("data/raw"), "--input", help="Episode directory."),
    out: Path = typer.Option(Path("reports/qc/qc.json"), help="Aggregated report path."),
) -> None:
    """Run automated QC + annotation over a dataset and write an evaluation report."""
    from roboforge.datafactory import evaluate_dataset

    report = evaluate_dataset(input_dir, save_to=out)
    color = "green" if report.pass_rate > 0.9 else "yellow"
    console.print(
        f"[bold {color}]{report.episodes} episodes[/]: pass rate "
        f"{report.pass_rate:.0%}, mean score {report.mean_score}, "
        f"grades {report.grade_counts}"
    )
    for episode_id in report.flagged:
        console.print(f"  [red]flagged[/] {episode_id}")
    console.print(f"report written to [bold]{out}[/]")


def _print_results(results: list) -> None:
    from rich.table import Table

    table = Table(title="benchmark results")
    for col in ("name", "device", "params", "throughput", "p50 ms", "p95 ms", "p99 ms", "metrics"):
        table.add_column(col)
    for r in results:
        table.add_row(
            r.name,
            r.device,
            " ".join(f"{k}={v}" for k, v in r.params.items()),
            f"{r.throughput:,.0f}/s",
            f"{r.latency_ms_p50:.3f}",
            f"{r.latency_ms_p95:.3f}",
            f"{r.latency_ms_p99:.3f}",
            " ".join(f"{k}={v}" for k, v in r.metrics.items()),
        )
    console.print(table)


def _save_results(results: list, out: Path) -> None:
    import json

    out.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(out.read_text()) if out.exists() else []
    existing.extend(r.as_dict() for r in results)
    out.write_text(json.dumps(existing, indent=2))
    console.print(f"results appended to [bold]{out}[/]")


@profile_app.command("tokenizer")
def profile_tokenizer(
    chunk_size: int = typer.Option(50, help="Action chunk length (steps @ 50 Hz)."),
    n_merges: int = typer.Option(256, help="BPE merges to learn."),
    scale: float = typer.Option(25.0, help="Coefficient quantization scale (fidelity knob)."),
    out: Path = typer.Option(Path("reports/benchmarks.json"), help="JSON results file."),
) -> None:
    """Profile FAST action-tokenizer compression, fidelity, and throughput."""
    from roboforge.profiling import benchmark_tokenizer

    console.print("[bold]Profiling FAST tokenizer[/] (DCT + quantize + BPE)…")
    result = benchmark_tokenizer(chunk_size=chunk_size, n_merges=n_merges, scale=scale)
    _print_results([result])
    _save_results([result], out)


@profile_app.command("policy")
def profile_policy(
    batches: str = typer.Option("1,16,128", help="Comma-separated batch sizes."),
    hidden: int = typer.Option(512, help="MLP hidden width."),
    layers: int = typer.Option(4, help="MLP depth."),
    iters: int = typer.Option(100, help="Timed iterations per config."),
    device: str = typer.Option("auto", help="auto | cuda | torch-cpu | numpy"),
    out: Path = typer.Option(Path("reports/benchmarks.json"), help="JSON results file."),
) -> None:
    """Profile policy inference latency percentiles and throughput across batch sizes."""
    from roboforge.profiling import benchmark_policy

    batch_sizes = tuple(int(b) for b in batches.split(","))
    console.print(f"[bold]Profiling policy inference[/] on device={device}…")
    results = benchmark_policy(
        batch_sizes=batch_sizes, hidden=hidden, layers=layers, iters=iters, device=device
    )
    _print_results(results)
    _save_results(results, out)


if __name__ == "__main__":
    app()
