import tarfile

import numpy as np
import pytest

from roboforge.pipeline import (
    LowPassFilter,
    NormalizeStage,
    PipelineConfig,
    ResampleStage,
    StageError,
    ValidateStage,
    run_pipeline,
)
from roboforge.pipeline.runner import load_manifests
from roboforge.telemetry import HumanoidSimulator


def make_episode(steps=200, seed=0):
    return HumanoidSimulator("rf-01", seed=seed).generate_episode(steps)


def test_validate_rejects_nans():
    ep = make_episode()
    ep.state[5, 3] = np.nan
    with pytest.raises(StageError, match="non-finite"):
        ValidateStage()(ep)


def test_validate_rejects_short_episodes():
    with pytest.raises(StageError, match="too short"):
        ValidateStage(min_steps=500)(make_episode(steps=100))


def test_resample_halves_rate():
    ep = ResampleStage(target_fps=25.0)(make_episode(steps=200))
    assert ep.meta.num_steps == 100
    assert ep.meta.fps == 25.0
    assert ep.extras["battery_pct"].shape[0] == 100


def test_lowpass_reduces_noise_power():
    ep = make_episode()
    raw_diff = np.diff(ep.state, axis=0).std()
    filtered = LowPassFilter()(make_episode())
    assert np.diff(filtered.state, axis=0).std() < raw_diff


def test_normalize_bounds():
    ep = NormalizeStage()(make_episode())
    assert np.abs(ep.state).max() <= 1.0
    assert np.abs(ep.action).max() <= 1.0


def test_run_pipeline_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    for i in range(5):
        make_episode(seed=i).save(raw / f"ep{i}.npz")
    # One corrupt episode that must be rejected, not crash the run.
    bad = make_episode(seed=99)
    bad.state[0, 0] = np.inf
    bad.save(raw / "bad.npz")

    manifest = run_pipeline(
        raw, tmp_path / "out", PipelineConfig(shard_size=2, executor="serial")
    )
    assert manifest.episodes_in == 6
    assert manifest.episodes_out == 5
    assert list(manifest.rejected) == ["bad.npz"]
    assert len(manifest.shards) == 3  # ceil(5 / 2)
    assert all(len(s.sha256) == 64 for s in manifest.shards)

    # Shards are valid tars with .npz members.
    run_dir = tmp_path / "out" / f"run-{manifest.run_id}"
    with tarfile.open(run_dir / manifest.shards[0].shard) as tar:
        assert all(n.endswith(".npz") for n in tar.getnames())

    # Manifest is discoverable.
    found = load_manifests(tmp_path / "out")
    assert found[0].run_id == manifest.run_id


def test_run_pipeline_empty_input(tmp_path):
    (tmp_path / "raw").mkdir()
    with pytest.raises(FileNotFoundError):
        run_pipeline(tmp_path / "raw", tmp_path / "out")
