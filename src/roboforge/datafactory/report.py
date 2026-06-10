"""Dataset-level evaluation: aggregate QC + annotation over a directory of episodes."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ValidationError

from roboforge.datafactory.annotate import HeuristicAnnotator
from roboforge.datafactory.qc import QCReport, run_qc
from roboforge.schema import Episode


class DatasetReport(BaseModel):
    created_at: float
    input_dir: str
    episodes: int
    pass_rate: float
    mean_score: float
    grade_counts: dict[str, int]
    task_counts: dict[str, int]
    check_failure_counts: dict[str, int]
    flagged: list[str]  # episode ids graded fail
    reports: list[QCReport]


def evaluate_dataset(input_dir: str | Path, save_to: str | Path | None = None) -> DatasetReport:
    """Run QC + heuristic annotation over every episode and aggregate the results."""
    input_dir = Path(input_dir)
    paths = sorted(input_dir.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no .npz episodes found in {input_dir}")

    annotator = HeuristicAnnotator()
    reports: list[QCReport] = []
    failure_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()

    for path in paths:
        ep = Episode.load(path)
        report = run_qc(ep)
        annotator.annotate(ep)  # exercised for side-effect-free labeling; spans could be persisted
        reports.append(report)
        task_counts[ep.meta.task] += 1
        failure_counts.update(report.failed_checks)

    grade_counts = Counter(r.grade for r in reports)
    out = DatasetReport(
        created_at=time.time(),
        input_dir=str(input_dir),
        episodes=len(reports),
        pass_rate=round(grade_counts.get("pass", 0) / len(reports), 4),
        mean_score=round(sum(r.score for r in reports) / len(reports), 2),
        grade_counts=dict(grade_counts),
        task_counts=dict(task_counts),
        check_failure_counts=dict(failure_counts),
        flagged=[r.episode_id for r in reports if r.grade == "fail"],
        reports=reports,
    )
    if save_to is not None:
        save_to = Path(save_to)
        save_to.parent.mkdir(parents=True, exist_ok=True)
        save_to.write_text(json.dumps(out.model_dump(), indent=2))
    return out


def load_reports(reports_dir: str | Path) -> list[DatasetReport]:
    """Load every dataset report in a directory, skipping unrelated JSON artifacts."""
    out = []
    for path in Path(reports_dir).glob("*.json"):
        try:
            out.append(DatasetReport(**json.loads(path.read_text())))
        except (ValidationError, TypeError):
            continue
    return sorted(out, key=lambda r: r.created_at, reverse=True)
