import hashlib
from pathlib import Path

from scripts.ahef.run_antialias_benchmarks import MODEL_SOURCE_SHA256, MODELS, model_settings
from scripts.manuscript.generate_manuscript_tables import COMPARISONS, TCN_COMPARISONS


def test_model_source_is_the_retained_original():
    root = Path(__file__).resolve().parents[1]
    assert hashlib.sha256((root / "src/models/mechanism_controls.py").read_bytes()).hexdigest() == MODEL_SOURCE_SHA256


def test_fixed_training_budget_is_not_reduced():
    assert len(MODELS) == 3
    mlp = model_settings("joint_feature_mlp")
    assert (mlp["epochs"], mlp["batch_size"], mlp["seed"]) == (100, 256, 2024)
    assert mlp["device"] == "cuda" and mlp["amp"]
    assert mlp["hidden_sizes"] == (128, 64)
    assert model_settings("joint_random_forest")["trees"] == 300
    assert model_settings("joint_linear_svm")["group_folds"] == 3


def test_full_family_has_eight_distinct_comparisons():
    comparisons = [row for row in COMPARISONS if row[0] == "benchmark"] + list(TCN_COMPARISONS)
    assert len(comparisons) == len({row[1] for row in comparisons}) == 8
    assert {row[1] for row in comparisons if "tcn" in row[1]} == {
        "fixed_vs_multiscale_tcn", "multiscale_tcn_vs_event_lr"}
