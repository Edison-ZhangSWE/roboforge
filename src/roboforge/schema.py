"""Core data contracts shared across telemetry, pipeline, and data-factory subsystems.

Wire-level models (telemetry frames) are Pydantic for validation + JSON serialization.
Bulk episode data is kept in NumPy arrays with an `.npz` + embedded-JSON storage format,
mirroring the layout conventions of LeRobot-style episodic datasets
(`observation.state`, `action`, per-episode metadata).
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

# --------------------------------------------------------------------------------------
# Robot description
# --------------------------------------------------------------------------------------

_LEG_JOINTS = ["hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll"]
_ARM_JOINTS = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "wrist_pitch",
               "wrist_roll", "wrist_yaw"]

#: Canonical 30-DoF humanoid joint ordering used everywhere in RoboForge.
HUMANOID_JOINTS: tuple[str, ...] = tuple(
    [f"left_{j}" for j in _LEG_JOINTS]
    + [f"right_{j}" for j in _LEG_JOINTS]
    + ["torso_yaw", "torso_pitch"]
    + [f"left_{j}" for j in _ARM_JOINTS]
    + [f"right_{j}" for j in _ARM_JOINTS]
    + ["neck_yaw", "neck_pitch"]
)

NUM_JOINTS = len(HUMANOID_JOINTS)

#: Symmetric joint position limits (rad), conservative across all joints.
JOINT_LIMIT_RAD = 2.4
#: Velocity limit (rad/s) used by QC checks.
JOINT_VELOCITY_LIMIT = 12.0
#: Motor temperature thresholds (deg C).
MOTOR_TEMP_WARNING = 70.0
MOTOR_TEMP_FAULT = 90.0

RobotStatus = Literal["nominal", "warning", "fault"]
FaultKind = Literal["overheat", "imu_dropout", "encoder_glitch"]


# --------------------------------------------------------------------------------------
# Wire-level telemetry models (streamed over WebSocket)
# --------------------------------------------------------------------------------------


class IMUReading(BaseModel):
    """Orientation + inertial measurements from the pelvis-mounted IMU."""

    orientation_rpy: list[float] = Field(..., min_length=3, max_length=3)
    angular_velocity: list[float] = Field(..., min_length=3, max_length=3)
    linear_acceleration: list[float] = Field(..., min_length=3, max_length=3)


class JointTelemetry(BaseModel):
    """Per-joint measurements, ordered by :data:`HUMANOID_JOINTS`."""

    positions: list[float]
    velocities: list[float]
    torques: list[float]
    temperatures: list[float]


class TelemetryFrame(BaseModel):
    """One control-rate snapshot of a robot's full state."""

    robot_id: str
    seq: int
    t: float
    status: RobotStatus
    active_faults: list[str] = Field(default_factory=list)
    joints: JointTelemetry
    imu: IMUReading
    foot_contacts: list[bool] = Field(..., min_length=2, max_length=2)
    battery_pct: float
    battery_voltage: float
    gait_phase: float


# --------------------------------------------------------------------------------------
# Episodic dataset format
# --------------------------------------------------------------------------------------


class EpisodeMeta(BaseModel):
    """Metadata sidecar for one recorded episode."""

    episode_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    robot_id: str
    task: str
    fps: float
    num_steps: int
    joint_names: list[str] = Field(default_factory=lambda: list(HUMANOID_JOINTS))
    created_at: float = Field(default_factory=time.time)
    source: str = "simulator"

    @property
    def duration_s(self) -> float:
        return self.num_steps / self.fps if self.fps else 0.0


@dataclass
class Episode:
    """In-memory episode: dense arrays keyed like a LeRobot dataset.

    Arrays:
        state:   [T, NUM_JOINTS] joint positions (rad)
        action:  [T, NUM_JOINTS] commanded joint targets (rad)
        velocity:[T, NUM_JOINTS] joint velocities (rad/s)
        imu:     [T, 9]          rpy + gyro + accel
        extras:  optional named float arrays (battery, contacts, ...)
    """

    meta: EpisodeMeta
    state: np.ndarray
    action: np.ndarray
    velocity: np.ndarray
    imu: np.ndarray
    extras: dict[str, np.ndarray] = field(default_factory=dict)

    def validate_shapes(self) -> None:
        t = self.meta.num_steps
        for name, arr in self.arrays().items():
            if arr.shape[0] != t:
                raise ValueError(f"array '{name}' has {arr.shape[0]} steps, expected {t}")

    def arrays(self) -> dict[str, np.ndarray]:
        out = {
            "observation.state": self.state,
            "observation.velocity": self.velocity,
            "observation.imu": self.imu,
            "action": self.action,
        }
        out.update({f"extras.{k}": v for k, v in self.extras.items()})
        return out

    # -- persistence -------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """Serialize to a single ``.npz`` with the metadata embedded as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k.replace(".", "__"): v for k, v in self.arrays().items()}
        payload["meta_json"] = np.frombuffer(
            self.meta.model_dump_json().encode(), dtype=np.uint8
        )
        np.savez_compressed(path, **payload)
        return path

    @classmethod
    def load(cls, path: str | Path) -> Episode:
        with np.load(Path(path)) as data:
            meta = EpisodeMeta(**json.loads(bytes(data["meta_json"]).decode()))
            extras = {
                k.removeprefix("extras__"): data[k]
                for k in data.files
                if k.startswith("extras__")
            }
            return cls(
                meta=meta,
                state=data["observation__state"],
                action=data["action"],
                velocity=data["observation__velocity"],
                imu=data["observation__imu"],
                extras=extras,
            )
