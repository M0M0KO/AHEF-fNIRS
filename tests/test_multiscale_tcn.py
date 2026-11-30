from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

from src.evaluation.factorized_laterality import (
    compose_factorized_probabilities,
    conditional_laterality_metrics,
    conditional_laterality_probabilities,
)
from src.models.factorized_laterality_tcn import (
    FACTORIZED_LATERALITY_MODELS,
    FactorizedLateralityTCN,
    FactorizedLateralityTCNConfig,
)
from src.training.factorized_laterality import (
    RawEventStandardizer,
    build_factorized_class_weights,
    compute_factorized_laterality_loss,
    supervised_contrastive_loss,
)
from src.training.factorized_laterality_trainer import (
    FactorizedArrays,
    FactorizedTrainingConfig,
    predict_factorized_tcn,
    refit_for_selected_epochs,
    train_with_patient_validation,
)
from scripts.tcn.summarize_multiscale_tcn import paired_comparisons
from src.training.trainer import make_validation_split


def _model_config(
    model_key: str = "factorized_laterality_tcn",
    *,
    task_mode: str = "activation_and_laterality",
) -> FactorizedLateralityTCNConfig:
    return FactorizedLateralityTCNConfig(
        n_channels=4,
        n_classes=3 if task_mode == "activation_and_laterality" else 2,
        task_mode=task_mode,
        stem_dim=8,
        hidden_dim=16,
        temporal_blocks=2,
        dilations=(1, 2),
        projection_dim=8,
        dropout=0.0,
        model_key=model_key,
    )


def _raw_labels() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(2024)
    raw = torch.randn(12, 2, 4, 30, generator=generator)
    labels = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])
    return raw, labels


def _synthetic_arrays(seed: int, *, events: int = 36) -> FactorizedArrays:
    generator = np.random.default_rng(seed)
    labels = np.arange(events, dtype=np.int64) % 3
    raw = 0.1 * generator.normal(size=(events, 2, 4, 30)).astype(np.float32)
    for index, label in enumerate(labels):
        if label == 0:
            raw[index, 0, :, 4:12] -= 0.8
        elif label == 1:
            raw[index, 0, 0, 8:20] += 1.4
            raw[index, 1, 0, 10:22] -= 0.7
        else:
            raw[index, 0, 3, 8:20] += 1.4
            raw[index, 1, 3, 10:22] -= 0.7
    patient_ids = np.asarray([f"P{index // 6}" for index in range(events)])
    event_ids = np.asarray([f"event-{seed}-{index}" for index in range(events)])
    return FactorizedArrays(raw=raw, labels=labels, patient_ids=patient_ids, event_ids=event_ids)


class FactorizedLateralityMetricTests(unittest.TestCase):
    def test_conditional_probabilities_ignore_rest_mass_and_normalize(self) -> None:
        probabilities = np.asarray(
            [
                [0.90, 0.08, 0.02],
                [0.05, 0.20, 0.75],
                [0.30, 0.35, 0.35],
            ],
            dtype=np.float64,
        )
        conditional = conditional_laterality_probabilities(
            probabilities,
            classes=(1, 2, 3),
            left_label=2,
            right_label=3,
        )
        np.testing.assert_allclose(conditional.sum(axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(conditional[0], [0.8, 0.2], atol=1e-12)
        np.testing.assert_allclose(conditional[1], [0.2105263158, 0.7894736842], atol=1e-10)
        np.testing.assert_allclose(conditional[2], [0.5, 0.5], atol=1e-12)

    def test_conditional_metrics_select_only_true_mi_events(self) -> None:
        targets = np.asarray([1, 2, 3, 1, 2, 3])
        probabilities = np.asarray(
            [
                [0.9, 0.05, 0.05],
                [0.8, 0.15, 0.05],
                [0.8, 0.05, 0.15],
                [0.9, 0.05, 0.05],
                [0.2, 0.7, 0.1],
                [0.2, 0.1, 0.7],
            ]
        )
        metrics = conditional_laterality_metrics(
            targets,
            probabilities,
            classes=(1, 2, 3),
            left_label=2,
            right_label=3,
        )
        self.assertEqual(metrics["selected_event_count"], 4)
        self.assertEqual(metrics["excluded_event_count"], 2)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["balanced_accuracy"], 1.0)

    def test_factorized_probability_composition_is_exact(self) -> None:
        activation = np.asarray([[0.7, 0.3], [0.1, 0.9]], dtype=np.float64)
        laterality = np.asarray([[0.25, 0.75], [0.6, 0.4]], dtype=np.float64)
        composed = compose_factorized_probabilities(activation, laterality)
        expected = np.asarray([[0.7, 0.075, 0.225], [0.1, 0.54, 0.36]])
        np.testing.assert_allclose(composed, expected, atol=1e-12)
        np.testing.assert_allclose(composed.sum(axis=1), 1.0, atol=1e-12)

    def test_invalid_laterality_labels_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "distinct configured classes"):
            conditional_laterality_probabilities(
                np.asarray([[0.5, 0.5]]),
                classes=(0, 1),
                left_label=1,
                right_label=2,
            )


class FactorizedLateralityModelTests(unittest.TestCase):
    def test_all_model_keys_have_identical_parameter_contract(self) -> None:
        audits = []
        states = []
        for model_key in FACTORIZED_LATERALITY_MODELS:
            torch.manual_seed(2024)
            model = FactorizedLateralityTCN(_model_config(model_key))
            audits.append(model.audit())
            states.append(model.state_dict())
        self.assertEqual(len({item["total_parameters"] for item in audits}), 1)
        self.assertTrue(all(not item["forbidden_parameter_names"] for item in audits))
        self.assertTrue(all(tuple(state) == tuple(states[0]) for state in states[1:]))
        for name in states[0]:
            for state in states[1:]:
                torch.testing.assert_close(states[0][name], state[name], rtol=0.0, atol=0.0)

    def test_forward_probabilities_are_valid_for_both_tasks(self) -> None:
        raw, _ = _raw_labels()
        for task_mode in ("activation_and_laterality", "laterality_only"):
            for model_key in FACTORIZED_LATERALITY_MODELS:
                model = FactorizedLateralityTCN(
                    _model_config(model_key, task_mode=task_mode)
                ).eval()
                with torch.no_grad():
                    output = model(raw)
                expected_classes = 3 if task_mode == "activation_and_laterality" else 2
                self.assertEqual(output["probabilities"].shape, (12, expected_classes))
                self.assertEqual(output["event_embedding"].shape, (12, 16))
                self.assertEqual(output["contrastive_embedding"].shape, (12, 8))
                torch.testing.assert_close(
                    output["probabilities"].sum(dim=1),
                    torch.ones(12),
                    rtol=1e-6,
                    atol=1e-6,
                )

    def test_flat_loss_only_trains_flat_head(self) -> None:
        raw, labels = _raw_labels()
        model = FactorizedLateralityTCN(_model_config("flat_multiscale_tcn")).train()
        weights = build_factorized_class_weights(
            labels.numpy(), n_classes=3, task_mode="activation_and_laterality"
        )
        loss = compute_factorized_laterality_loss(
            model, model(raw), labels, class_weights=weights
        )
        loss.total.backward()
        self.assertIsNotNone(loss.flat_classification)
        self.assertIsNone(loss.activation)
        self.assertGreater(float(model.flat_classification_head.weight.grad.norm()), 0.0)
        self.assertIsNone(model.activation_head.weight.grad)
        self.assertIsNone(model.laterality_head.weight.grad)
        self.assertIsNone(model.contrastive_projection[0].weight.grad)

    def test_factorized_loss_trains_activation_and_laterality_heads(self) -> None:
        raw, labels = _raw_labels()
        model = FactorizedLateralityTCN(
            _model_config("factorized_laterality_tcn_no_contrastive")
        ).train()
        weights = build_factorized_class_weights(
            labels.numpy(), n_classes=3, task_mode="activation_and_laterality"
        )
        loss = compute_factorized_laterality_loss(
            model, model(raw), labels, class_weights=weights
        )
        loss.total.backward()
        self.assertIsNotNone(loss.activation)
        self.assertIsNotNone(loss.laterality)
        self.assertIsNone(loss.contrastive)
        self.assertEqual(loss.mi_items, 8)
        self.assertGreater(float(model.activation_head.weight.grad.norm()), 0.0)
        self.assertGreater(float(model.laterality_head.weight.grad.norm()), 0.0)
        self.assertIsNone(model.flat_classification_head.weight.grad)
        self.assertIsNone(model.contrastive_projection[0].weight.grad)

    def test_full_loss_reaches_contrastive_projection(self) -> None:
        raw, labels = _raw_labels()
        model = FactorizedLateralityTCN(_model_config()).train()
        weights = build_factorized_class_weights(
            labels.numpy(), n_classes=3, task_mode="activation_and_laterality"
        )
        loss = compute_factorized_laterality_loss(
            model, model(raw), labels, class_weights=weights
        )
        loss.total.backward()
        self.assertIsNotNone(loss.contrastive)
        self.assertGreater(float(loss.contrastive.detach()), 0.0)
        self.assertGreater(float(model.contrastive_projection[0].weight.grad.norm()), 0.0)

    def test_hefmi_mode_uses_only_laterality_and_contrastive_losses(self) -> None:
        raw, labels = _raw_labels()
        binary = (labels > 0).long()
        model = FactorizedLateralityTCN(
            _model_config(task_mode="laterality_only")
        ).train()
        weights = build_factorized_class_weights(
            binary.numpy(), n_classes=2, task_mode="laterality_only"
        )
        loss = compute_factorized_laterality_loss(
            model, model(raw), binary, class_weights=weights
        )
        loss.total.backward()
        self.assertIsNone(loss.activation)
        self.assertIsNotNone(loss.laterality)
        self.assertIsNotNone(loss.contrastive)
        self.assertIsNone(model.activation_head.weight.grad)
        self.assertGreater(float(model.laterality_head.weight.grad.norm()), 0.0)

    def test_supervised_contrastive_no_pair_path_is_finite(self) -> None:
        embeddings = torch.randn(3, 8, requires_grad=True)
        labels = torch.tensor([0, 1, 2])
        loss = supervised_contrastive_loss(embeddings, labels, temperature=0.1)
        self.assertEqual(float(loss.detach()), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(embeddings.grad).all())

    def test_raw_standardizer_uses_training_events_only(self) -> None:
        generator = np.random.default_rng(2024)
        raw = generator.normal(size=(10, 2, 4, 30)).astype(np.float32)
        standardizer = RawEventStandardizer.fit(raw[:8])
        transformed = standardizer.transform(raw)
        np.testing.assert_allclose(transformed[:8].mean(axis=(0, 3)), 0.0, atol=1e-6)
        self.assertEqual(transformed.shape, raw.shape)
        self.assertEqual(standardizer.to_dict()["fit_scope"], "active_source_training_partition_only")

    def test_grouped_inner_split_has_no_patient_overlap_and_preserves_classes(self) -> None:
        arrays = _synthetic_arrays(2024, events=36)
        split = make_validation_split(
            arrays.labels,
            val_fraction=0.25,
            random_state=2024,
            groups=arrays.patient_ids,
        )
        train_patients = set(arrays.patient_ids[split.train_indices].tolist())
        validation_patients = set(arrays.patient_ids[split.validation_indices].tolist())
        self.assertTrue(split.validation_used)
        self.assertFalse(train_patients & validation_patients)
        self.assertEqual(set(arrays.labels[split.train_indices].tolist()), {0, 1, 2})
        self.assertEqual(set(arrays.labels[split.validation_indices].tolist()), {0, 1, 2})

    def test_inner_selection_refit_and_prediction_are_auditable(self) -> None:
        train = _synthetic_arrays(1)
        validation = _synthetic_arrays(2, events=18)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = FactorizedTrainingConfig(
                epochs=2,
                min_epochs=1,
                patience=2,
                batch_size=12,
                device="cpu",
                checkpoint_dir=root / "inner",
            )
            torch.manual_seed(2024)
            inner_model = FactorizedLateralityTCN(_model_config())
            inner = train_with_patient_validation(
                inner_model,
                train,
                validation,
                config=config,
                run_contract_sha256="inner-contract",
            )
            self.assertIn(inner["best_epoch"], {1, 2})
            self.assertEqual(inner["selection_scope"], "source_inner_patients_only")
            self.assertTrue((root / "inner" / "best.pt").is_file())

            torch.manual_seed(2024)
            final_model = FactorizedLateralityTCN(_model_config())
            refit = refit_for_selected_epochs(
                final_model,
                train,
                selected_epochs=inner["best_epoch"],
                config=FactorizedTrainingConfig(
                    epochs=2,
                    min_epochs=1,
                    patience=2,
                    batch_size=12,
                    device="cpu",
                    checkpoint_dir=root / "refit",
                ),
                run_contract_sha256="refit-contract",
            )
            self.assertEqual(refit["epochs_completed"], inner["best_epoch"])
            self.assertTrue((root / "refit" / "final.pt").is_file())
            prediction = predict_factorized_tcn(
                final_model,
                validation,
                batch_size=9,
                device="cpu",
                amp=False,
                amp_dtype="bfloat16",
            )
            self.assertEqual(prediction["probabilities"].shape, (18, 3))
            self.assertEqual(prediction["event_embeddings"].shape, (18, 16))
            np.testing.assert_allclose(
                prediction["probabilities"].sum(axis=1), 1.0, atol=1e-6
            )
            self.assertIn("conditional_laterality", prediction["metrics"])

    def test_all_zero_paired_difference_has_unit_wilcoxon_p(self) -> None:
        rows = []
        for patient in ("P1", "P2", "P3"):
            for model_key in FACTORIZED_LATERALITY_MODELS:
                rows.append(
                    {
                        "dataset": "nitrc_stroke_nirs",
                        "target_patient": patient,
                        "model_key": model_key,
                        "balanced_accuracy": 0.5,
                        "conditional_laterality_bacc": 0.5,
                        "macro_f1": 0.5,
                    }
                )
        comparisons = paired_comparisons(
            pd.DataFrame(rows),
            replicates=100,
            seed=2024,
        )
        self.assertFalse(comparisons.empty)
        self.assertTrue(np.allclose(comparisons["mean_difference"], 0.0))
        self.assertTrue(np.allclose(comparisons["wilcoxon_p"], 1.0))


if __name__ == "__main__":
    unittest.main()
