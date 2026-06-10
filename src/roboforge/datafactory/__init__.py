"""Data factory: automated QC, auto-annotation, and dataset evaluation."""

from roboforge.datafactory.annotate import (
    Annotation,
    HeuristicAnnotator,
    Span,
    VLMAnnotator,
    build_vlm_prompt,
)
from roboforge.datafactory.qc import CheckResult, QCReport, run_qc
from roboforge.datafactory.report import DatasetReport, evaluate_dataset

__all__ = [
    "Annotation",
    "Span",
    "HeuristicAnnotator",
    "VLMAnnotator",
    "build_vlm_prompt",
    "CheckResult",
    "QCReport",
    "run_qc",
    "DatasetReport",
    "evaluate_dataset",
]
