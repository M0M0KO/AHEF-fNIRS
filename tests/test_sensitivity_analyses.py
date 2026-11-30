import unittest

import numpy as np

from scripts.ahef.run_sensitivity_analyses import prior_correct, representation_view
from src.data.hemobasis_dataset import event_reference_key


class SensitivityAnalysisTests(unittest.TestCase):
    def test_hefmi_healthy_uses_the_same_event_identity_contract(self) -> None:
        item = {"record_id": "record.mat", "trial_index": 2, "label": 1}
        self.assertEqual(
            event_reference_key("hefmi_ich_healthy", item),
            ("record.mat", 2, 1),
        )

    def test_representation_views_preserve_expected_layout(self) -> None:
        values = np.arange(4 * 8 * 2 * 3, dtype=np.float32).reshape(4, -1)
        expected = {
            "full": (4, 48, 8, 2, True),
            "hrf_only": (4, 18, 3, 2, True),
            "fir_only": (4, 30, 5, 2, True),
            "hbo_only": (4, 24, 8, 1, True),
            "hbr_only": (4, 24, 8, 1, True),
            "no_stabilization": (4, 48, 8, 2, False),
        }
        for variant, shape in expected.items():
            train, test, blocks, modalities, stabilize = representation_view(values, values, variant)
            self.assertEqual((*train.shape, blocks, modalities, stabilize), shape)
            np.testing.assert_array_equal(train, test)

    def test_prior_correction_is_normalized_and_changes_nonuniform_prior(self) -> None:
        probabilities = np.asarray([[0.5, 0.5], [0.8, 0.2]], dtype=np.float32)
        corrected = prior_correct(probabilities, np.asarray([0.75, 0.25]))
        np.testing.assert_allclose(corrected.sum(axis=1), 1.0)
        self.assertGreater(corrected[0, 0], probabilities[0, 0])


if __name__ == "__main__":
    unittest.main()
