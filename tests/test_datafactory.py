import numpy as np
import pytest

from roboforge.datafactory import (
    HeuristicAnnotator,
    build_vlm_prompt,
    evaluate_dataset,
    run_qc,
)
from roboforge.datafactory.report import load_reports
from roboforge.telemetry import HumanoidSimulator


def make_episode(steps=250, seed=0, fault=None):
    sim = HumanoidSimulator("rf-01", seed=seed)
    if fault:
        sim.inject_fault(fault)
    return sim.generate_episode(steps)


def test_clean_episode_passes_qc():
    report = run_qc(make_episode())
    assert report.grade == "pass"
    assert report.score > 85
    assert report.failed_checks == []


def test_nan_episode_fails_qc():
    ep = make_episode()
    ep.state[10, 0] = np.nan
    report = run_qc(ep)
    assert report.grade == "fail"
    assert "finite_values" in report.failed_checks


def test_encoder_glitch_detected():
    report = run_qc(make_episode(fault="encoder_glitch"))
    assert "velocity_spikes" in report.failed_checks
    assert report.grade == "fail"


def test_imu_freeze_detected():
    report = run_qc(make_episode(fault="imu_dropout"))
    assert "sensor_freshness" in report.failed_checks


def test_heuristic_annotation_spans():
    ep = make_episode()
    ann = HeuristicAnnotator().annotate(ep)
    assert ann.episode_id == ep.meta.episode_id
    labels = {s.label for s in ann.spans}
    assert "moving" in labels or "idle" in labels
    assert "gait_cycle" in labels  # walking data must contain gait cycles
    assert all(0 <= s.start_step <= s.end_step <= ep.meta.num_steps for s in ann.spans)


def test_anomaly_spans_on_glitchy_episode():
    ann = HeuristicAnnotator().annotate(make_episode(fault="encoder_glitch"))
    assert any(s.label == "anomaly" for s in ann.spans)


def test_vlm_prompt_contains_episode_digest():
    ep = make_episode()
    prompt = build_vlm_prompt(ep)
    assert ep.meta.task in prompt
    assert "rad/s" in prompt
    assert "JSON" in prompt


def test_evaluate_dataset_aggregates(tmp_path):
    for i in range(3):
        make_episode(seed=i).save(tmp_path / "eps" / f"good{i}.npz")
    make_episode(seed=9, fault="encoder_glitch").save(tmp_path / "eps" / "bad.npz")

    out_file = tmp_path / "reports" / "qc.json"
    report = evaluate_dataset(tmp_path / "eps", save_to=out_file)

    assert report.episodes == 4
    assert report.grade_counts.get("fail", 0) >= 1
    assert len(report.flagged) == report.grade_counts.get("fail", 0)
    assert report.task_counts == {"walk_forward": 4}

    # Unrelated JSON artifacts in the same directory must be skipped, not crash loading.
    (tmp_path / "reports" / "benchmarks.json").write_text('[{"name": "not_a_report"}]')
    loaded = load_reports(tmp_path / "reports")
    assert len(loaded) == 1
    assert loaded[0].episodes == 4


def test_evaluate_dataset_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        evaluate_dataset(tmp_path)
