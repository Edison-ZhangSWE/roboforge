"""Composable preprocessing stages.

Each stage is a pure ``Episode -> Episode`` transform; raising :class:`StageError`
rejects the episode with a recorded reason instead of poisoning the shard. Stages are
deliberately stateless and picklable so the runner can fan them out across processes
(or Ray workers) without shared-state hazards.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from roboforge.schema import JOINT_LIMIT_RAD, JOINT_VELOCITY_LIMIT, Episode


class StageError(Exception):
    """Raised by a stage to reject an episode (with a human-readable reason)."""


@dataclass(frozen=True)
class ValidateStage:
    """Reject structurally broken episodes before they cost any compute."""

    min_steps: int = 50
    joint_limit: float = JOINT_LIMIT_RAD * 1.05  # small tolerance over spec
    velocity_limit: float = JOINT_VELOCITY_LIMIT * 2

    def __call__(self, ep: Episode) -> Episode:
        ep.validate_shapes()
        if ep.meta.num_steps < self.min_steps:
            raise StageError(f"too short: {ep.meta.num_steps} < {self.min_steps} steps")
        for name, arr in ep.arrays().items():
            if not np.isfinite(arr).all():
                raise StageError(f"non-finite values in '{name}'")
        if np.abs(ep.state).max() > self.joint_limit:
            raise StageError(f"joint position exceeds limit {self.joint_limit:.2f} rad")
        if np.abs(ep.velocity).max() > self.velocity_limit:
            raise StageError(f"joint velocity exceeds limit {self.velocity_limit:.1f} rad/s")
        return ep


@dataclass(frozen=True)
class ResampleStage:
    """Decimate to a target control rate (training rarely needs full sensor rate)."""

    target_fps: float = 25.0

    def __call__(self, ep: Episode) -> Episode:
        factor = int(round(ep.meta.fps / self.target_fps))
        if factor <= 1:
            return ep
        sl = slice(None, None, factor)
        new_meta = ep.meta.model_copy(
            update={"fps": ep.meta.fps / factor, "num_steps": len(ep.state[sl])}
        )
        return Episode(
            meta=new_meta,
            state=ep.state[sl],
            action=ep.action[sl],
            velocity=ep.velocity[sl],
            imu=ep.imu[sl],
            extras={k: v[sl] for k, v in ep.extras.items()},
        )


@dataclass(frozen=True)
class LowPassFilter:
    """Exponential moving average over observations to suppress encoder noise."""

    alpha: float = 0.35

    def __call__(self, ep: Episode) -> Episode:
        ep.state = self._ema(ep.state)
        ep.velocity = self._ema(ep.velocity)
        return ep

    def _ema(self, arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(arr)
        out[0] = arr[0]
        for i in range(1, len(arr)):
            out[i] = self.alpha * arr[i] + (1 - self.alpha) * out[i - 1]
        return out


@dataclass(frozen=True)
class NormalizeStage:
    """Scale joint-space arrays into [-1, 1] by the robot's joint limits.

    Uses spec limits rather than per-dataset statistics so the mapping is stable across
    pipeline runs and robots — no train/serve skew from drifting normalization stats.
    """

    joint_limit: float = JOINT_LIMIT_RAD
    velocity_limit: float = JOINT_VELOCITY_LIMIT

    def __call__(self, ep: Episode) -> Episode:
        ep.state = np.clip(ep.state / self.joint_limit, -1, 1)
        ep.action = np.clip(ep.action / self.joint_limit, -1, 1)
        ep.velocity = np.clip(ep.velocity / self.velocity_limit, -1, 1)
        return ep


def build_default_stages(target_fps: float = 25.0) -> list:
    return [ValidateStage(), ResampleStage(target_fps=target_fps), LowPassFilter(),
            NormalizeStage()]
