from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.ahef.check_mechanism_controls_status import inspect_status
from scripts.ahef.run_mechanism_controls import score_probabilities
from scripts.ahef.summarize_mechanism_controls import build_paired_contrasts
from src.models.mechanism_controls import (
    FeatureMlpConfig,
    JointEventFeatureTransform,
    fit_predict_feature_mlp,
    fit_predict_group_calibrated_linear_svm,
    fit_predict_random_forest,
    fuse_probabilities,
    permute_temporal_families,
)


class AhefMechanismControlTests(unittest.TestCase):
    def test_temporal_permutation_is_deterministic_label_free_and_value_preserving(self) -> None:
        tensor = np.arange(6 * 8 * 2 * 3, dtype=np.float32).reshape(6, 8, 2, 3)
        matrix = tensor.reshape(6, -1)
        metadata = [
            {
                "record": f"record_{index}",
                "subject": f"subject_{index // 2}",
                "session": "session_1",
                "trial_index": index,
                "label": index % 2,
            }
            for index in range(6)
        ]
        first = permute_temporal_families(matrix, metadata, seed=2024)
        second_metadata = [{**item, "label": 99 - index} for index, item in enumerate(metadata)]
        second = permute_temporal_families(matrix, second_metadata, seed=2024)
        np.testing.assert_array_equal(first, second)

        permuted = first.reshape(tensor.shape)
        for row in range(tensor.shape[0]):
            np.testing.assert_array_equal(
                np.sort(permuted[row, :3], axis=0),
                np.sort(tensor[row, :3], axis=0),
            )
            np.testing.assert_array_equal(
                np.sort(permuted[row, 3:], axis=0),
                np.sort(tensor[row, 3:], axis=0),
            )
            self.assertFalse(np.array_equal(permuted[row, :3], tensor[row, :3]))
            self.assertFalse(np.array_equal(permuted[row, 3:], tensor[row, 3:]))

    def test_joint_transform_and_control_models_return_probabilities(self) -> None:
        rng = np.random.default_rng(7)
        groups = np.repeat([f"s{index}" for index in range(6)], 12)
        y = np.tile(np.repeat([0, 1], 6), 6)
        statistics = rng.normal(size=(y.size, 12)).astype(np.float32)
        hrf = rng.normal(size=(y.size, 8 * 2 * 3)).astype(np.float32)
        statistics[:, 0] += y * 0.75
        transform = JointEventFeatureTransform()
        X_train = transform.fit_transform(statistics, hrf)
        X_test = transform.transform(statistics[:8], hrf[:8])

        svm, _ = fit_predict_group_calibrated_linear_svm(
            X_train,
            y,
            groups,
            X_test,
            labels=[0, 1],
            seed=2024,
        )
        forest, _ = fit_predict_random_forest(
            X_train,
            y,
            X_test,
            labels=[0, 1],
            seed=2024,
            trees=10,
        )
        mlp, _ = fit_predict_feature_mlp(
            X_train,
            y,
            X_test,
            labels=[0, 1],
            seed=2024,
            device="cpu",
            config=FeatureMlpConfig(epochs=2, batch_size=32, amp=False),
        )
        for probabilities in (svm, forest, mlp, fuse_probabilities(svm, forest)):
            self.assertEqual(probabilities.shape, (8, 2))
            self.assertTrue(np.all(np.isfinite(probabilities)))
            np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)

    def test_probability_scoring_recomputes_primary_metrics(self) -> None:
        labels = np.asarray([1, 2, 3], dtype=np.int64)
        y_true = np.asarray([1, 2, 3, 1, 2, 3], dtype=np.int64)
        probabilities = np.asarray(
            [
                [0.6, 0.2, 0.2],
                [0.2, 0.6, 0.2],
                [0.2, 0.2, 0.6],
                [0.5, 0.3, 0.2],
                [0.3, 0.4, 0.3],
                [0.3, 0.2, 0.5],
            ],
            dtype=np.float32,
        )
        metrics = score_probabilities(y_true, probabilities, labels, ece_bins=10)
        self.assertEqual(metrics["balanced_accuracy"], 1.0)
        self.assertEqual(metrics["predicted_class_count"], 3)
        self.assertTrue(np.isfinite(metrics["nll"]))
        self.assertTrue(np.isfinite(metrics["brier"]))

    def test_paired_contrasts_use_subject_as_the_unit(self) -> None:
        rows = []
        for subject, offset in (("s1", 0.02), ("s2", -0.01)):
            for model in (
                "event_lr",
                "hemodynamic_branch",
                "fixed_hemodynamic_fusion",
                "temporal_permutation_branch",
                "temporal_permutation_fusion",
                "statistic_sgd_branch",
                "statistic_sgd_fusion",
                "joint_linear_svm",
                "joint_random_forest",
                "joint_feature_mlp",
            ):
                value = 0.5 + (offset if model == "fixed_hemodynamic_fusion" else 0.0)
                rows.append(
                    {
                        "dataset": "nitrc",
                        "test_subject": subject,
                        "model": model,
                        "balanced_accuracy": value,
                        "macro_auc": value,
                        "nll": 1.0 - value,
                        "brier": 1.0 - value,
                        "ece": 1.0 - value,
                    }
                )
        contrasts = build_paired_contrasts(
            pd.DataFrame(rows),
            bootstrap_samples=100,
            seed=2024,
        )
        row = contrasts[
            (contrasts["comparison"] == "fixed_vs_event_lr")
            & (contrasts["metric"] == "balanced_accuracy")
        ].iloc[0]
        self.assertEqual(int(row["n_subjects"]), 2)
        self.assertAlmostEqual(float(row["mean_gain"]), 0.005)

    def test_status_audit_distinguishes_completed_failed_and_pending(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task_file = root / "tasks.tsv"
            output_dir = root / "reports"
            log_dir = root / "logs"
            task_file.write_text(
                "nitrc\tSubject1\nnitrc\tSubject2\nnitrc\tSubject3\n",
                encoding="utf-8",
            )
            completed = output_dir / "folds" / "nitrc" / "Subject1"
            completed.mkdir(parents=True)
            (completed / "result.json").write_text("{}\n", encoding="utf-8")
            (completed / "probabilities.npz").write_bytes(b"data")
            log_dir.mkdir()
            (log_dir / "nitrc_Subject2.failed").write_text("1\n", encoding="utf-8")
            rows = inspect_status(task_file, output_dir, log_dir)
            self.assertEqual(
                {row["test_subject"]: row["status"] for row in rows},
                {
                    "Subject1": "completed",
                    "Subject2": "failed",
                    "Subject3": "pending",
                },
            )


if __name__ == "__main__":
    unittest.main()
