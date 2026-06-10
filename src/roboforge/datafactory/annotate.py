"""Automated annotation for episodic robot data.

Two annotation sources, sharing one output schema:

* :class:`HeuristicAnnotator` — fast, deterministic signal-processing labels: gait
  phases from foot-contact transitions, activity segments from joint-velocity power,
  and anomaly windows from velocity spikes. Runs on every episode at ingest.
* :class:`VLMAnnotator` — escalation path for ambiguous episodes: builds a compact
  textual digest of the trajectory and asks any OpenAI-compatible vision-language
  model endpoint (hosted or local) for a natural-language description + task label.
  Network access is strictly optional; nothing else in RoboForge depends on it.

The two-tier design mirrors production data factories: cheap heuristics label
everything, expensive foundation-model calls are reserved for the long tail.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel

from roboforge.schema import Episode


class Span(BaseModel):
    start_step: int
    end_step: int
    label: str
    confidence: float
    source: str  # heuristic | vlm


class Annotation(BaseModel):
    episode_id: str
    description: str
    spans: list[Span]


# --------------------------------------------------------------------------------------
# Heuristic annotator
# --------------------------------------------------------------------------------------


@dataclass
class HeuristicAnnotator:
    activity_power_threshold: float = 0.5  # rad/s RMS separating moving vs idle
    spike_z: float = 8.0

    def annotate(self, ep: Episode) -> Annotation:
        spans = self._activity_spans(ep) + self._gait_spans(ep) + self._anomaly_spans(ep)
        moving = sum(s.end_step - s.start_step for s in spans if s.label == "moving")
        description = (
            f"{ep.meta.task} episode on {ep.meta.robot_id}: {ep.meta.num_steps} steps "
            f"@ {ep.meta.fps:.0f} Hz, {moving / max(ep.meta.fps, 1):.1f}s in motion, "
            f"{sum(1 for s in spans if s.label == 'anomaly')} anomaly window(s)."
        )
        return Annotation(episode_id=ep.meta.episode_id, description=description, spans=spans)

    def _activity_spans(self, ep: Episode) -> list[Span]:
        power = np.sqrt(np.mean(ep.velocity**2, axis=1))
        moving = power > self.activity_power_threshold
        return self._runs_to_spans(moving, "moving", "idle")

    def _gait_spans(self, ep: Episode) -> list[Span]:
        contacts = ep.extras.get("foot_contacts")
        if contacts is None:
            return []
        left = contacts[:, 0] > 0.5
        # Each left-foot touchdown starts a new gait cycle.
        touchdowns = np.nonzero(np.diff(left.astype(int)) == 1)[0] + 1
        return [
            Span(start_step=int(a), end_step=int(b), label="gait_cycle",
                 confidence=0.9, source="heuristic")
            for a, b in zip(touchdowns, touchdowns[1:], strict=False)
        ]

    def _anomaly_spans(self, ep: Episode) -> list[Span]:
        v = ep.velocity
        med = np.median(v, axis=0)
        mad = np.median(np.abs(v - med), axis=0) + 1e-9
        spike_steps = np.nonzero(np.any(np.abs(v - med) / (1.4826 * mad) > self.spike_z, axis=1))[0]
        spans = []
        for step in spike_steps:
            start, end = max(0, int(step) - 2), min(ep.meta.num_steps, int(step) + 3)
            if spans and start <= spans[-1].end_step:
                spans[-1].end_step = end  # merge overlapping windows
            else:
                spans.append(Span(start_step=start, end_step=end, label="anomaly",
                                  confidence=0.8, source="heuristic"))
        return spans

    @staticmethod
    def _runs_to_spans(mask: np.ndarray, on_label: str, off_label: str) -> list[Span]:
        spans: list[Span] = []
        if mask.size == 0:
            return spans
        edges = np.nonzero(np.diff(mask.astype(int)))[0] + 1
        bounds = [0, *edges.tolist(), mask.size]
        for a, b in zip(bounds, bounds[1:], strict=False):
            spans.append(
                Span(start_step=int(a), end_step=int(b),
                     label=on_label if mask[a] else off_label,
                     confidence=0.95, source="heuristic")
            )
        return spans


# --------------------------------------------------------------------------------------
# VLM annotator (OpenAI-compatible endpoint, optional)
# --------------------------------------------------------------------------------------


def build_vlm_prompt(ep: Episode) -> str:
    """Compact trajectory digest a VLM can reason over without raw arrays."""
    v_rms = float(np.sqrt(np.mean(ep.velocity**2)))
    rpy_range = np.ptp(ep.imu[:, :3], axis=0).round(3).tolist()
    battery = ep.extras.get("battery_pct")
    drain = float(battery[0] - battery[-1]) if battery is not None else 0.0
    return (
        "You are labeling humanoid robot training data.\n"
        f"Episode: task hint='{ep.meta.task}', {ep.meta.num_steps} steps @ {ep.meta.fps:.0f} Hz.\n"
        f"Joint velocity RMS: {v_rms:.3f} rad/s. IMU roll/pitch/yaw range: {rpy_range} rad.\n"
        f"Battery drained {drain:.2f}% during the episode.\n"
        "Reply with JSON: {\"label\": <short task label>, \"description\": <one sentence>, "
        "\"quality\": <\"good\"|\"suspect\">}."
    )


@dataclass
class VLMAnnotator:
    """Calls any OpenAI-compatible /chat/completions endpoint (cloud or local)."""

    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-5.2"
    api_key_env: str = "OPENAI_API_KEY"
    timeout_s: float = 30.0

    def annotate(self, ep: Episode) -> Annotation:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": build_vlm_prompt(ep)}],
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {os.environ.get(self.api_key_env, '')}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read())
        content = json.loads(body["choices"][0]["message"]["content"])
        return Annotation(
            episode_id=ep.meta.episode_id,
            description=content.get("description", ""),
            spans=[
                Span(start_step=0, end_step=ep.meta.num_steps,
                     label=content.get("label", "unknown"),
                     confidence=0.6 if content.get("quality") == "suspect" else 0.85,
                     source="vlm")
            ],
        )
