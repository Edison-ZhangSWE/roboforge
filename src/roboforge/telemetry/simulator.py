"""Physics-inspired humanoid telemetry simulator.

Generates plausible 30-DoF walking telemetry using a central-pattern-generator (CPG)
style gait: phase-coupled sinusoids drive hip/knee/ankle trajectories with the left and
right legs locked half a cycle apart, arms counter-swinging, plus sensor noise, motor
thermal dynamics, battery drain, and injectable fault modes for testing QC tooling.

The goal is not dynamical fidelity; it is a deterministic, dependency-free source of
*realistically structured* telemetry to exercise streaming, storage, profiling, and QC
codepaths the same way real robot logs would.
"""

from __future__ import annotations

import math

import numpy as np

from roboforge.schema import (
    HUMANOID_JOINTS,
    MOTOR_TEMP_FAULT,
    MOTOR_TEMP_WARNING,
    NUM_JOINTS,
    Episode,
    EpisodeMeta,
    FaultKind,
    IMUReading,
    JointTelemetry,
    TelemetryFrame,
)

_IDX = {name: i for i, name in enumerate(HUMANOID_JOINTS)}


def _gait_targets(phase: float) -> np.ndarray:
    """Joint targets (rad) for a walking gait at the given phase in [0, 2pi)."""
    q = np.zeros(NUM_JOINTS)
    for side, sign in (("left", 1.0), ("right", -1.0)):
        leg_phase = phase if side == "left" else phase + math.pi
        s, c = math.sin(leg_phase), math.cos(leg_phase)
        q[_IDX[f"{side}_hip_pitch"]] = 0.45 * s
        q[_IDX[f"{side}_hip_roll"]] = 0.06 * math.sin(phase)  # weight shift, common phase
        q[_IDX[f"{side}_knee_pitch"]] = 0.65 * max(0.0, math.sin(leg_phase + 0.4)) + 0.15
        q[_IDX[f"{side}_ankle_pitch"]] = -0.25 * s - 0.08 * c
        q[_IDX[f"{side}_ankle_roll"]] = -0.05 * math.sin(phase)
        # Arms counter-swing relative to the same-side leg.
        q[_IDX[f"{side}_shoulder_pitch"]] = -0.35 * s
        q[_IDX[f"{side}_elbow_pitch"]] = 0.5 + 0.12 * s
        q[_IDX[f"{side}_shoulder_roll"]] = sign * 0.12
    q[_IDX["torso_yaw"]] = 0.07 * math.sin(phase)
    q[_IDX["torso_pitch"]] = 0.05 + 0.02 * math.sin(2 * phase)
    q[_IDX["neck_pitch"]] = 0.03 * math.sin(2 * phase)
    return q


class HumanoidSimulator:
    """Stateful per-robot telemetry generator with deterministic seeding."""

    def __init__(
        self,
        robot_id: str,
        control_hz: float = 50.0,
        gait_hz: float = 1.4,
        seed: int | None = None,
    ) -> None:
        self.robot_id = robot_id
        self.control_hz = control_hz
        self.dt = 1.0 / control_hz
        self.gait_hz = gait_hz
        self.rng = np.random.default_rng(seed)

        self.seq = 0
        self.t = 0.0
        self.phase = float(self.rng.uniform(0, 2 * math.pi))
        self.battery_pct = float(self.rng.uniform(72.0, 100.0))
        self.temperatures = 35.0 + self.rng.uniform(0, 6, NUM_JOINTS)
        self.positions = _gait_targets(self.phase)
        self.active_faults: set[FaultKind] = set()
        self._imu_frozen: np.ndarray | None = None

    # -- fault injection ---------------------------------------------------------------

    def inject_fault(self, kind: FaultKind) -> None:
        self.active_faults.add(kind)

    def clear_faults(self) -> None:
        self.active_faults.clear()
        self._imu_frozen = None

    # -- stepping ----------------------------------------------------------------------

    def step(self) -> TelemetryFrame:
        """Advance one control tick and return the resulting telemetry frame."""
        self.seq += 1
        self.t += self.dt
        self.phase = (self.phase + 2 * math.pi * self.gait_hz * self.dt) % (2 * math.pi)

        targets = _gait_targets(self.phase)
        prev = self.positions
        # First-order tracking toward target plus encoder noise.
        tracked = prev + 0.55 * (targets - prev)
        noise = self.rng.normal(0.0, 0.002, NUM_JOINTS)
        positions = tracked + noise

        if "encoder_glitch" in self.active_faults and self.rng.random() < 0.15:
            j = int(self.rng.integers(NUM_JOINTS))
            positions[j] += float(self.rng.choice([-1.0, 1.0])) * self.rng.uniform(0.8, 1.6)

        velocities = (positions - prev) / self.dt
        # Crude inverse-dynamics proxy: torque tracks velocity + gravity-ish bias on legs.
        torques = 1.8 * velocities + self.rng.normal(0.0, 0.4, NUM_JOINTS)
        torques[:12] += 9.5  # leg actuators carry body weight

        # Motor thermal model: heat ~ torque^2, Newtonian cooling toward 32C ambient.
        heat = 4e-4 * torques**2
        cooling = 0.012 * (self.temperatures - 32.0)
        self.temperatures = self.temperatures + (heat - cooling) * self.dt * 10
        if "overheat" in self.active_faults:
            hot = int(self.rng.integers(12))  # leg motors overheat in practice
            self.temperatures[hot] += 0.35

        self.battery_pct = max(0.0, self.battery_pct - 0.0008 - 1e-6 * float(np.sum(torques**2)))
        battery_voltage = 43.0 + 9.0 * (self.battery_pct / 100.0) + self.rng.normal(0, 0.05)

        imu = self._imu(velocities)
        self.positions = positions

        max_temp = float(np.max(self.temperatures))
        status = "nominal"
        if self.active_faults or max_temp > MOTOR_TEMP_WARNING or self.battery_pct < 15:
            status = "warning"
        if max_temp > MOTOR_TEMP_FAULT or "imu_dropout" in self.active_faults:
            status = "fault"

        return TelemetryFrame(
            robot_id=self.robot_id,
            seq=self.seq,
            t=round(self.t, 4),
            status=status,
            active_faults=sorted(self.active_faults),
            joints=JointTelemetry(
                positions=np.round(positions, 5).tolist(),
                velocities=np.round(velocities, 4).tolist(),
                torques=np.round(torques, 3).tolist(),
                temperatures=np.round(self.temperatures, 2).tolist(),
            ),
            imu=imu,
            foot_contacts=[math.sin(self.phase) < 0.25, math.sin(self.phase + math.pi) < 0.25],
            battery_pct=round(self.battery_pct, 3),
            battery_voltage=round(float(battery_voltage), 3),
            gait_phase=round(self.phase, 4),
        )

    def _imu(self, velocities: np.ndarray) -> IMUReading:
        s, c = math.sin(self.phase), math.cos(self.phase)
        rpy = np.array([0.025 * s, 0.04 + 0.015 * c, 0.06 * math.sin(self.phase / 2)])
        gyro = np.array([0.18 * c, -0.12 * s, 0.1 * c]) + self.rng.normal(0, 0.01, 3)
        accel = np.array([0.6 * s, 0.4 * c, 9.81 + 0.9 * abs(s)]) + self.rng.normal(0, 0.03, 3)
        if "imu_dropout" in self.active_faults:
            if self._imu_frozen is None:
                self._imu_frozen = np.concatenate([rpy, gyro, accel])
            rpy, gyro, accel = np.split(self._imu_frozen, 3)
        return IMUReading(
            orientation_rpy=np.round(rpy, 5).tolist(),
            angular_velocity=np.round(gyro, 5).tolist(),
            linear_acceleration=np.round(accel, 5).tolist(),
        )

    # -- episode recording -------------------------------------------------------------

    def generate_episode(self, num_steps: int, task: str = "walk_forward") -> Episode:
        """Roll the simulator forward and record a dense :class:`Episode`."""
        state = np.empty((num_steps, NUM_JOINTS), dtype=np.float32)
        action = np.empty((num_steps, NUM_JOINTS), dtype=np.float32)
        velocity = np.empty((num_steps, NUM_JOINTS), dtype=np.float32)
        imu = np.empty((num_steps, 9), dtype=np.float32)
        battery = np.empty(num_steps, dtype=np.float32)
        contacts = np.empty((num_steps, 2), dtype=np.float32)

        for i in range(num_steps):
            frame = self.step()
            state[i] = frame.joints.positions
            velocity[i] = frame.joints.velocities
            action[i] = _gait_targets(self.phase)  # commanded targets at this tick
            imu[i] = (
                frame.imu.orientation_rpy
                + frame.imu.angular_velocity
                + frame.imu.linear_acceleration
            )
            battery[i] = frame.battery_pct
            contacts[i] = frame.foot_contacts

        meta = EpisodeMeta(
            robot_id=self.robot_id,
            task=task,
            fps=self.control_hz,
            num_steps=num_steps,
        )
        return Episode(
            meta=meta,
            state=state,
            action=action,
            velocity=velocity,
            imu=imu,
            extras={"battery_pct": battery, "foot_contacts": contacts},
        )
