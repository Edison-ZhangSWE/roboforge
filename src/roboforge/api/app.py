"""RoboForge fleet API.

Architecture: a single background task steps every robot simulator at control rate
(50 Hz) and publishes decimated frames (default 10 Hz) into a :class:`TelemetryHub`.
Each WebSocket client subscribes to the hub and receives a lossy-but-live stream, so
one slow client can never stall the producer or other clients.

In production the simulator loop would be replaced by an ingest adapter (e.g. a ROS 2
bridge or an MQTT/Kafka consumer); everything downstream of the hub is transport-
agnostic and unchanged.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from pathlib import Path
from typing import get_args

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from roboforge import __version__
from roboforge.schema import HUMANOID_JOINTS, FaultKind, TelemetryFrame
from roboforge.telemetry import HumanoidSimulator, TelemetryHub

VALID_FAULTS: tuple[str, ...] = get_args(FaultKind)


def create_app(
    fleet_size: int = 4,
    control_hz: float = 50.0,
    stream_hz: float = 10.0,
    seed: int | None = 1234,
    data_dir: Path = Path("data"),
    reports_dir: Path = Path("reports"),
) -> FastAPI:
    hub = TelemetryHub()
    fleet: dict[str, HumanoidSimulator] = {
        f"rf-{i:02d}": HumanoidSimulator(
            f"rf-{i:02d}",
            control_hz=control_hz,
            gait_hz=1.2 + 0.15 * i,
            seed=None if seed is None else seed + i,
        )
        for i in range(1, fleet_size + 1)
    }
    decimation = max(1, round(control_hz / stream_hz))

    async def _fleet_loop() -> None:
        tick = 0
        interval = 1.0 / control_hz
        while True:
            tick += 1
            for sim in fleet.values():
                frame = sim.step()
                if tick % decimation == 0:
                    hub.publish(frame)
            await asyncio.sleep(interval)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI):
        task = asyncio.create_task(_fleet_loop())
        yield
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    app = FastAPI(title="RoboForge Fleet API", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.hub = hub
    app.state.fleet = fleet

    # -- REST --------------------------------------------------------------------------

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "hub": hub.stats}

    @app.get("/api/meta")
    def meta() -> dict:
        return {
            "joint_names": list(HUMANOID_JOINTS),
            "control_hz": control_hz,
            "stream_hz": control_hz / decimation,
            "fault_kinds": list(VALID_FAULTS),
        }

    @app.get("/api/fleet")
    def fleet_overview() -> list[dict]:
        out = []
        for robot_id, sim in fleet.items():
            latest = hub.latest(robot_id)
            out.append(
                {
                    "robot_id": robot_id,
                    "status": latest.status if latest else "nominal",
                    "battery_pct": latest.battery_pct if latest else sim.battery_pct,
                    "active_faults": sorted(sim.active_faults),
                    "uptime_s": round(sim.t, 1),
                }
            )
        return out

    @app.get("/api/robots/{robot_id}/state")
    def robot_state(robot_id: str) -> TelemetryFrame:
        if robot_id not in fleet:
            raise HTTPException(404, f"unknown robot '{robot_id}'")
        latest = hub.latest(robot_id)
        if latest is None:
            latest = fleet[robot_id].step()
        return latest

    @app.post("/api/robots/{robot_id}/faults/{kind}")
    def inject_fault(robot_id: str, kind: str) -> dict:
        if robot_id not in fleet:
            raise HTTPException(404, f"unknown robot '{robot_id}'")
        if kind not in VALID_FAULTS:
            raise HTTPException(422, f"unknown fault '{kind}', expected one of {VALID_FAULTS}")
        fleet[robot_id].inject_fault(kind)  # type: ignore[arg-type]
        return {"robot_id": robot_id, "active_faults": sorted(fleet[robot_id].active_faults)}

    @app.delete("/api/robots/{robot_id}/faults")
    def clear_faults(robot_id: str) -> dict:
        if robot_id not in fleet:
            raise HTTPException(404, f"unknown robot '{robot_id}'")
        fleet[robot_id].clear_faults()
        return {"robot_id": robot_id, "active_faults": []}

    # -- Offline artifacts: pipeline runs + dataset QC reports ---------------------------

    @app.get("/api/pipeline/runs")
    def pipeline_runs() -> list[dict]:
        from roboforge.pipeline.runner import load_manifests

        return [m.model_dump() for m in load_manifests(data_dir / "processed")]

    @app.get("/api/datafactory/reports")
    def datafactory_reports() -> list[dict]:
        from roboforge.datafactory.report import load_reports

        # Summaries only; per-episode detail stays on disk.
        return [r.model_dump(exclude={"reports"}) for r in load_reports(reports_dir / "qc")]

    # -- WebSocket streaming -----------------------------------------------------------

    @app.websocket("/ws/telemetry")
    async def telemetry_stream(ws: WebSocket) -> None:
        await ws.accept()
        try:
            async for frame in hub.subscribe():
                await ws.send_text(frame.model_dump_json())
        except WebSocketDisconnect:
            pass

    # Serve the built dashboard (single-container deploys); API routes take precedence.
    dist = Path(os.environ.get("ROBOFORGE_DASHBOARD_DIST", "dashboard/dist"))
    if dist.is_dir():
        from fastapi.staticfiles import StaticFiles

        app.mount("/", StaticFiles(directory=dist, html=True), name="dashboard")

    return app


app = create_app()
