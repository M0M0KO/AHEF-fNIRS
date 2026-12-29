"""Evaluation helpers for subject-level fNIRS experiments."""

from src.evaluation.loso import LosoFold, LosoSplit, load_loso_split, select_loso_folds
from src.evaluation.hemobasis_gate import (
    evaluate_development_gate,
    metrics_from_probabilities,
    select_safe_fusion_weight,
)
from src.evaluation.metrics import classification_metrics
from src.evaluation.nested_fusion import (
    fuse_probability_views,
    select_subject_equal_fusion_weight,
)
from src.evaluation.results_io import write_predictions_csv

__all__ = [
    "LosoFold",
    "LosoSplit",
    "classification_metrics",
    "evaluate_development_gate",
    "fuse_probability_views",
    "load_loso_split",
    "metrics_from_probabilities",
    "select_loso_folds",
    "select_safe_fusion_weight",
    "select_subject_equal_fusion_weight",
    "write_predictions_csv",
]
