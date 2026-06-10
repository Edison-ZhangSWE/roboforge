import numpy as np

from roboforge.schema import JOINT_LIMIT_RAD, NUM_JOINTS, Episode
from roboforge.telemetry import HumanoidSimulator


def test_step_produces_valid_frame():
    sim = HumanoidSimulator("rf-01", seed=7)
    frame = sim.step()
    assert frame.robot_id == "rf-01"
    assert frame.seq == 1
    assert len(frame.joints.positions) == NUM_JOINTS
    assert all(abs(p) < JOINT_LIMIT_RAD for p in frame.joints.positions)
    assert frame.status == "nominal"


def test_determinism_with_seed():
    a = HumanoidSimulator("rf-01", seed=42)
    b = HumanoidSimulator("rf-01", seed=42)
    for _ in range(20):
        fa, fb = a.step(), b.step()
    assert fa.joints.positions == fb.joints.positions
    assert fa.battery_pct == fb.battery_pct


def test_fault_injection_changes_status():
    sim = HumanoidSimulator("rf-02", seed=0)
    sim.inject_fault("imu_dropout")
    frame = sim.step()
    assert frame.status == "fault"
    assert "imu_dropout" in frame.active_faults
    sim.clear_faults()
    assert sim.step().status == "nominal"


def test_imu_dropout_freezes_readings():
    sim = HumanoidSimulator("rf-03", seed=1)
    sim.inject_fault("imu_dropout")
    f1, f2 = sim.step(), sim.step()
    assert f1.imu.orientation_rpy == f2.imu.orientation_rpy


def test_battery_drains():
    sim = HumanoidSimulator("rf-04", seed=3)
    start = sim.battery_pct
    for _ in range(100):
        sim.step()
    assert sim.battery_pct < start


def test_generate_episode_roundtrip(tmp_path):
    sim = HumanoidSimulator("rf-05", seed=9)
    ep = sim.generate_episode(num_steps=120, task="walk_forward")
    ep.validate_shapes()
    assert ep.state.shape == (120, NUM_JOINTS)
    assert ep.imu.shape == (120, 9)

    path = ep.save(tmp_path / "ep.npz")
    loaded = Episode.load(path)
    assert loaded.meta.task == "walk_forward"
    assert loaded.meta.num_steps == 120
    np.testing.assert_allclose(loaded.state, ep.state)
    np.testing.assert_allclose(loaded.extras["battery_pct"], ep.extras["battery_pct"])
