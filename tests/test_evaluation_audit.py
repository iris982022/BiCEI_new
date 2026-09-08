import unittest

import numpy as np

from evaluation_audit_bi_v4 import audit_shared_evaluation


class EvaluationAuditTests(unittest.TestCase):
    def setUp(self):
        self.target = np.array([[0.0, 0.2], [0.4, 0.6]])
        self.mask = np.array([[1, 1], [1, 0]], dtype=np.float32)

    def test_audit_reports_shared_observation_basis(self):
        result = audit_shared_evaluation(
            self.target, {"FullModel": self.target, "Baseline": self.target + 0.1}, self.mask
        )
        self.assertEqual(result["n_evaluated_entries"], 3)
        self.assertEqual(result["evaluated_sample_count"], 2)
        self.assertEqual(result["evaluated_feature_count"], 2)
        self.assertAlmostEqual(result["target_mean"], 0.2)
        self.assertAlmostEqual(result["target_variance_ddof0"], 0.08 / 3)

    def test_rejects_model_specific_dropping_of_valid_prediction(self):
        prediction = self.target.copy()
        prediction[0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "Baseline: non-finite predictions"):
            audit_shared_evaluation(
                self.target, {"FullModel": self.target, "Baseline": prediction}, self.mask
            )

    def test_rejects_infinite_fullmodel_prediction(self):
        prediction = self.target.copy()
        prediction[1, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "FullModel: non-finite predictions"):
            audit_shared_evaluation(self.target, {"FullModel": prediction}, self.mask)

    def test_missing_values_outside_shared_mask_are_allowed(self):
        target = self.target.copy()
        target[1, 1] = np.nan
        prediction = self.target.copy()
        prediction[1, 1] = np.inf
        result = audit_shared_evaluation(target, {"FullModel": prediction}, self.mask)
        self.assertEqual(result["n_evaluated_entries"], 3)

    def test_nonfinite_eligible_target_is_rejected(self):
        target = self.target.copy()
        target[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite targets"):
            audit_shared_evaluation(target, {"FullModel": self.target}, self.mask)

    def test_shape_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "prediction shape"):
            audit_shared_evaluation(self.target, {"Baseline": self.target[:, :1]}, self.mask)
        with self.assertRaisesRegex(ValueError, "mask and target shapes"):
            audit_shared_evaluation(self.target, {"Baseline": self.target}, self.mask[:, :1])

    def test_invalid_and_empty_masks_are_rejected(self):
        for bad in [np.full((2, 2), np.nan), np.full((2, 2), 0.5), np.zeros((2, 2))]:
            with self.subTest(mask=bad):
                with self.assertRaises(ValueError):
                    audit_shared_evaluation(self.target, {"Baseline": self.target}, bad)

    def test_unmasked_expression_evaluation_uses_all_entries(self):
        result = audit_shared_evaluation(self.target, {"FullModel": self.target})
        self.assertEqual(result["n_evaluated_entries"], 4)
        self.assertAlmostEqual(result["target_mean"], 0.3)

    def test_mask_digest_changes_when_entries_change(self):
        first = audit_shared_evaluation(self.target, {"FullModel": self.target}, self.mask)
        second = audit_shared_evaluation(self.target, {"FullModel": self.target}, 1 - self.mask)
        self.assertNotEqual(first["validity_mask_sha256"], second["validity_mask_sha256"])


if __name__ == "__main__":
    unittest.main()
