"""Final-manuscript reproduction contracts; no study models are retrained."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from scripts.ahef import build_hefmi_cohort_cache as builder
from scripts.ahef.run_sensitivity_analyses import load_analysis_cache, write_task_file
from scripts.manuscript import classwise_nitrc_decomposition as decomposition
from scripts.manuscript.generate_manuscript_figures import read_tables
from src.data.hemobasis_dataset import HemoBasisEventMatrix

ROOT = Path(__file__).resolve().parents[1]
TITLE = ("Matched-control evaluation of within-event temporal feature assignment "
         "in cross-participant fNIRS motor-imagery decoding")


def test_classwise_reproduces_all_manuscript_rows(tmp_path):
    output = tmp_path / "analysis" / "classwise.csv"
    subprocess.run([sys.executable, str(Path(decomposition.__file__)), str(ROOT), str(output)],
                   check=True, capture_output=True, text=True)
    actual = pd.read_csv(output)
    expected = pd.read_csv(ROOT / "results/analysis_outputs/classwise_nitrc_decomposition.csv")
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert len(actual) == 55
    assert set(actual["n"]) == {15}


def test_classwise_auc_handles_ties():
    assert decomposition.auc(np.array([0, 1, 0, 1]), np.ones(4)) == 0.5


def test_figure_inputs_include_the_descriptive_decomposition():
    tables, paths = read_tables(ROOT / "results/analysis_outputs")
    assert len(tables["classwise"]) == 55
    assert paths["classwise"].name == "classwise_nitrc_decomposition.csv"


def test_citation_and_bilingual_readmes_use_final_title():
    for name in ("README.md", "README.zh-CN.md", "CITATION.cff"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert TITLE.lower() in text.lower()
        assert "evaluation of temporal assignment in" not in text


def test_hefmi_builder_to_sensitivity_task_list(tmp_path, monkeypatch):
    """Synthetic I/O fixture checks the documented schema and all 17 fold IDs."""
    rows = [{"patient_id": f"HEFMI-H{i % 17 + 1:02d}", "epoch_file": f"epoch{i}.mat",
             "session_order": str(i // 17 + 1)} for i in range(50)]
    monkeypatch.setattr(builder, "load_rows", lambda *args, **kwargs: rows)

    def synthetic_epoch(path, *, patient_id, session_order, session_id, dataset,
                        chromophore_mode):
        return HemoBasisEventMatrix(
            X_raw=np.zeros((30, 2, 3, 30), dtype=np.float32),
            X_basis=np.zeros((30, 2, 3, 8), dtype=np.float32),
            y=np.tile(np.array([0, 1], dtype=np.int64), 15),
            metadata=[{"patient_id": patient_id, "record_id": path.name,
                       "trial_index": j, "label": j % 2} for j in range(30)],
            channel_names=["ch01", "ch02", "ch03"],
            response_times_s=np.arange(30, dtype=np.float32) / 2,
            basis_block_names=[f"block{i}" for i in range(8)], records_loaded=1,
        )

    monkeypatch.setattr(builder, "extract_hefmi_hemobasis_record", synthetic_epoch)
    cache_path = tmp_path / "ahef_event_cache" / "hefmi_ich_healthy.npz"
    monkeypatch.setattr(sys, "argv", ["build_hefmi_cohort_cache.py", "--cohort", "healthy",
                        "--identity-csv", str(tmp_path / "identity.csv"),
                        "--raw-root", str(tmp_path), "--output", str(cache_path)])
    assert builder.main() == 0
    cache = load_analysis_cache(cache_path)
    assert cache.matrix.events_loaded == 1500
    assert cache.dataset == "hefmi_ich_healthy"
    tasks = tmp_path / "tasks.tsv"
    write_task_file(argparse.Namespace(datasets=["hefmi_ich_healthy"],
                                     cache_root=cache_path.parent, write_task_file=tasks))
    with tasks.open(encoding="utf-8", newline="") as handle:
        observed = list(csv.reader(handle, delimiter="\t"))
    assert len(observed) == 17
    assert {row[1] for row in observed} == {f"HEFMI-H{i:02d}" for i in range(1, 18)}


def test_documented_healthy_cache_and_runner_agree():
    text = (ROOT / "docs/FULL_REPRODUCTION.md").read_text(encoding="utf-8")
    assert "--output data/processed/ahef_event_cache/hefmi_ich_healthy.npz" in text
    assert "--dataset hefmi_ich_healthy --test-subject HEFMI-H01" in text
    assert "--datasets hefmi_healthy fine_mi shin_2017" not in text
