"""RoboForge command-line interface."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

app = typer.Typer(name="roboforge", help="Data engine for humanoid robot learning.",
                  no_args_is_help=True)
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


if __name__ == "__main__":
    app()
