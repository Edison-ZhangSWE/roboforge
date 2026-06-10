"""Automated quality control for recorded episodes.

Every check is a cheap, vectorized statistical test designed around real failure modes
of robot data collection: encoder glitches, frozen IMUs, actuator saturation, jerky
teleop, and controller divergence. Checks return a score in [0, 1] plus details; the
weighted aggregate gates whether an episode enters the training set.

Robust statistics (median / MAD) are used instead of mean / std wherever a check is
itself hunting for outliers — otherwise a single large glitch inflates the threshold
that is supposed to catch it.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from pydantic import BaseModel

from roboforge.schema import JOINT_LIMIT_RAD, JOINT_VELOCITY_LIMIT, Episode


class CheckResult(BaseModel):
    name: str
    score: float  # [0, 1]
    passed: bool
    details: str


class QCReport(BaseModel):
    episode_id: str
    robot_id: str
    task: str
    num_steps: int
    score: float  # [0, 100]
    grade: str  # pass | marginal | fail
    checks: list[CheckResult]

    @property
    def failed_checks(self) -> list[str]:
        return [c.name for c in self.checks if not c.passed]


# --------------------------------------------------------------------------------------
# Individual checks
# --------------------------------------------------------------------------------------


def check_finite(ep: Episode) -> CheckResult:
    bad = sum(int(np.size(a) - np.isfinite(a).sum()) for a in ep.arrays().values())
    return CheckResult(
        name="finite_values",
        score=1.0 if bad == 0 else 0.0,
        passed=bad == 0,
        details=f"{bad} non-finite values" if bad else "all values finite",
    )


def check_joint_limits(ep: Episode, limit: float = JOINT_LIMIT_RAD) -> CheckResult:
    frac = float(np.mean(np.abs(ep.state) > limit))
    score = max(0.0, 1.0 - 50 * frac)  # any violation is heavily penalized
    return CheckResult(
        name="joint_limits",
        score=score,
        passed=frac < 0.001,
        details=f"{frac:.2%} of samples beyond ±{limit} rad",
    )


def check_velocity_spikes(ep: Episode, z_threshold: float = 8.0) -> CheckResult:
    """Encoder-glitch detector: robust z-score on per-joint velocity."""
    v = ep.velocity
    med = np.median(v, axis=0)
    mad = np.median(np.abs(v - med), axis=0) + 1e-9
    z = np.abs(v - med) / (1.4826 * mad)
    spikes = int(np.sum(z > z_threshold))
    hard = int(np.sum(np.abs(v) > JOINT_VELOCITY_LIMIT))
    frac = (spikes + hard) / v.size
    return CheckResult(
        name="velocity_spikes",
        score=max(0.0, 1.0 - 200 * frac),
        passed=frac < 0.002,
        details=f"{spikes} robust-z spikes, {hard} hard-limit violations",
    )


def check_smoothness(ep: Episode, jerk_threshold: float = 2500.0) -> CheckResult:
    """Mean absolute jerk (3rd derivative); jerky data trains jerky policies."""
    if ep.meta.num_steps < 4:
        return CheckResult(name="smoothness", score=0.0, passed=False, details="too short")
    dt = 1.0 / ep.meta.fps
    jerk = np.diff(ep.state, n=3, axis=0) / dt**3
    mean_jerk = float(np.mean(np.abs(jerk)))
    score = float(np.clip(1.0 - mean_jerk / (2 * jerk_threshold), 0.0, 1.0))
    return CheckResult(
        name="smoothness",
        score=score,
        passed=mean_jerk < jerk_threshold,
        details=f"mean |jerk| = {mean_jerk:.0f} rad/s^3",
    )


def check_sensor_freshness(ep: Episode, max_stale: int = 5) -> CheckResult:
    """Detect frozen sensors: runs of bit-identical consecutive IMU rows."""
    same = np.all(np.diff(ep.imu, axis=0) == 0.0, axis=1)
    longest = 0
    run = 0
    for s in same:
        run = run + 1 if s else 0
        longest = max(longest, run)
    return CheckResult(
        name="sensor_freshness",
        score=1.0 if longest <= max_stale else max(0.0, 1.0 - longest / ep.meta.num_steps * 4),
        passed=longest <= max_stale,
        details=f"longest stale IMU run: {longest} steps",
    )


def check_tracking_error(ep: Episode, rmse_threshold: float = 0.35) -> CheckResult:
    """Controller divergence: commanded action vs achieved state."""
    rmse = float(np.sqrt(np.mean((ep.action - ep.state) ** 2)))
    return CheckResult(
        name="tracking_error",
        score=float(np.clip(1.0 - rmse / (2 * rmse_threshold), 0.0, 1.0)),
        passed=rmse < rmse_threshold,
        details=f"action-state RMSE = {rmse:.3f} rad",
    )


DEFAULT_CHECKS: list[tuple[Callable[[Episode], CheckResult], float]] = [
    (check_finite, 3.0),
    (check_joint_limits, 2.0),
    (check_velocity_spikes, 2.0),
    (check_smoothness, 1.0),
    (check_sensor_freshness, 2.0),
    (check_tracking_error, 1.0),
]


def run_qc(ep: Episode, checks=None) -> QCReport:
    checks = checks or DEFAULT_CHECKS
    results = [fn(ep) for fn, _ in checks]
    weights = np.array([w for _, w in checks])
    scores = np.array([r.score for r in results])
    score = float(100 * np.average(scores, weights=weights))
    critical_failed = any(not r.passed for r in results[:3])  # finite/limits/spikes
    if score >= 85 and not critical_failed:
        grade = "pass"
    elif score >= 60 and not critical_failed:
        grade = "marginal"
    else:
        grade = "fail"
    return QCReport(
        episode_id=ep.meta.episode_id,
        robot_id=ep.meta.robot_id,
        task=ep.meta.task,
        num_steps=ep.meta.num_steps,
        score=round(score, 2),
        grade=grade,
        checks=results,
    )
