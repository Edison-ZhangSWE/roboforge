import json

from fastapi.testclient import TestClient

from roboforge.api import create_app
from roboforge.schema import NUM_JOINTS


def make_client() -> TestClient:
    return TestClient(create_app(fleet_size=2, stream_hz=50.0))


def test_health_and_meta():
    with make_client() as client:
        assert client.get("/api/health").json()["status"] == "ok"
        meta = client.get("/api/meta").json()
        assert len(meta["joint_names"]) == NUM_JOINTS


def test_fleet_and_robot_state():
    with make_client() as client:
        fleet = client.get("/api/fleet").json()
        assert [r["robot_id"] for r in fleet] == ["rf-01", "rf-02"]

        state = client.get("/api/robots/rf-01/state").json()
        assert state["robot_id"] == "rf-01"
        assert len(state["joints"]["positions"]) == NUM_JOINTS

        assert client.get("/api/robots/nope/state").status_code == 404


def test_fault_injection_roundtrip():
    with make_client() as client:
        resp = client.post("/api/robots/rf-01/faults/overheat")
        assert resp.json()["active_faults"] == ["overheat"]

        assert client.post("/api/robots/rf-01/faults/bogus").status_code == 422

        resp = client.delete("/api/robots/rf-01/faults")
        assert resp.json()["active_faults"] == []


def test_websocket_streams_frames():
    with make_client() as client, client.websocket_connect("/ws/telemetry") as ws:
        frames = [json.loads(ws.receive_text()) for _ in range(4)]
        assert {f["robot_id"] for f in frames} <= {"rf-01", "rf-02"}
        assert all(len(f["joints"]["positions"]) == NUM_JOINTS for f in frames)
