"""Known-answer, edge-case and optional real-Trainer metric tests.

Core tests also run with unittest, without pytest or torch installed.
"""
import unittest
from functools import partial
import numpy as np
from sklearn.metrics import f1_score
from src.evaluation.metrics import compute_metrics, select_f1_thresholds


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([[0], [0], [1], [1]])
        self.p = np.array([[.1], [.4], [.35], [.8]])

    def test_known_answer_auc_ap_and_f1(self):
        m = compute_metrics(self.y, self.p, thresholds=.5, label_names=["y_NSR"])
        self.assertAlmostEqual(m["macro_auroc"], .75)
        self.assertAlmostEqual(m["macro_auprc"], 5 / 6)
        self.assertAlmostEqual(m["macro_f1"], 2 / 3)
        self.assertEqual(m["y_NSR/n_positive"], 2)
        self.assertEqual(m["auroc_valid_classes"], 1)

    def test_rank_only_does_not_fit_or_report_f1(self):
        m = compute_metrics(self.y, self.p)
        self.assertNotIn("macro_f1", m)
        self.assertTrue(all(isinstance(v, float) for v in m.values()))

    def test_per_label_macro_and_label_order(self):
        y = np.concatenate([self.y, self.y], axis=1)
        p = np.concatenate([self.p, 1 - self.p], axis=1)
        m = compute_metrics(y, p, label_names=["first", "second"])
        self.assertAlmostEqual(m["first/auroc"], .75)
        self.assertAlmostEqual(m["second/auroc"], .25)
        self.assertAlmostEqual(m["macro_auroc"], .5)

    def test_tied_scores_rank_metrics(self):
        m = compute_metrics(self.y, np.full((4, 1), .5))
        self.assertEqual(m["macro_auroc"], .5)
        self.assertEqual(m["macro_auprc"], .5)

    def test_masked_nan_labels_are_ignored(self):
        y = np.vstack([self.y, [[np.nan]]])
        p = np.vstack([self.p, [[.99]]])
        mask = np.array([[1], [1], [1], [1], [0]])
        self.assertEqual(compute_metrics(y, p, mask), compute_metrics(self.y, self.p))
        np.testing.assert_array_equal(select_f1_thresholds(y, p, mask),
                                      select_f1_thresholds(self.y, self.p))

    def test_single_class_and_fully_masked_policy(self):
        y = np.column_stack([self.y[:, 0], np.zeros(4), np.ones(4), np.full(4, np.nan)])
        p = np.tile(self.p, (1, 4))
        mask = np.ones((4, 4)); mask[:, 3] = 0
        m = compute_metrics(y, p, mask, thresholds=.5)
        self.assertEqual(m["auroc_valid_classes"], 1)
        self.assertEqual(m["auprc_valid_classes"], 1)
        self.assertEqual(m["f1_valid_classes"], 3)
        self.assertAlmostEqual(m["macro_auroc"], .75)
        self.assertTrue(np.isnan(m["label_1/auprc"]))
        self.assertTrue(np.isnan(m["label_3/f1"]))
        np.testing.assert_array_equal(select_f1_thresholds(y, p, mask)[1:], [.5, .5, .5])

    def test_all_undefined_macro_is_nan(self):
        m = compute_metrics(np.zeros((3, 1)), np.zeros((3, 1)), thresholds=.5)
        self.assertTrue(np.isnan(m["macro_auroc"]))
        self.assertTrue(np.isnan(m["macro_auprc"]))
        self.assertEqual(m["macro_f1"], 0)
        self.assertEqual(m["auroc_valid_classes"], 0)

    def test_threshold_known_optimum_and_frozen_test_application(self):
        threshold = select_f1_thresholds(self.y, self.p)
        np.testing.assert_array_equal(threshold, [.35])
        self.assertAlmostEqual(compute_metrics(self.y, self.p, thresholds=threshold)["macro_f1"], .8)
        before = threshold.copy()
        compute_metrics(1 - self.y, self.p, thresholds=threshold)
        np.testing.assert_array_equal(threshold, before)

    def test_threshold_tie_prefers_fallback(self):
        np.testing.assert_array_equal(select_f1_thresholds([[0], [1]], [[.2], [.8]]), [.5])

    def test_threshold_search_matches_brute_force(self):
        rng = np.random.default_rng(31)
        for _ in range(25):
            y = rng.integers(0, 2, (20, 3))
            p = np.round(rng.random((20, 3)), 1)
            fitted = select_f1_thresholds(y, p)
            for j in range(3):
                candidates = np.unique(np.append(p[:, j], .5))
                scores = [f1_score(y[:, j], p[:, j] >= t, zero_division=0) for t in candidates]
                best = [t for t, s in zip(candidates, scores) if s == max(scores)]
                self.assertEqual(fitted[j], min(best, key=lambda t: (abs(t - .5), -t)))

    def test_repeated_calls_and_input_permutation(self):
        y, p = self.y.copy(), self.p.copy()
        first = compute_metrics(y, p, thresholds=.5)
        self.assertEqual(first, compute_metrics(y[::-1], p[::-1], thresholds=.5))
        np.testing.assert_array_equal(y, self.y)
        np.testing.assert_array_equal(p, self.p)

    def test_invalid_shapes_labels_probabilities_and_masks(self):
        cases = [([], [], None), ([0, 1], [.2, .8], None),
                 (self.y, np.zeros((3, 1)), None),
                 ([[2]], [[.5]], None), ([[np.nan]], [[.5]], None),
                 ([[1]], [[np.nan]], None), ([[1]], [[np.inf]], None),
                 ([[1]], [[-1]], None), ([[1]], [[1.1]], None),
                 ([[1]], [[.5]], [[.5]]), ([[1]], [[.5]], [[np.nan]]),
                 ([[1]], [[.5]], [[1, 1]])]
        for y, p, mask in cases:
            with self.subTest(y=y, p=p, mask=mask), self.assertRaises(ValueError):
                compute_metrics(y, p, mask)
        with self.assertRaises(ValueError):
            compute_metrics([[np.nan]], [[np.nan]], [[0]])

    def test_invalid_thresholds_and_label_names(self):
        for t in ([.1, .2], np.nan, -1, 2, [[.5]]):
            with self.subTest(t=t), self.assertRaises(ValueError):
                compute_metrics(self.y, self.p, thresholds=t)
        for names in ([], [""], [1], ["a", "b"]):
            with self.subTest(names=names), self.assertRaises(ValueError):
                compute_metrics(self.y, self.p, label_names=names)
        with self.assertRaises(ValueError):
            compute_metrics([[0, 1]], [[.1, .9]], label_names=["same", "same"])
        with self.assertRaises(ValueError):
            select_f1_thresholds(self.y, self.p, fallback=np.nan)

    def test_probability_endpoints_and_batch_one(self):
        m = compute_metrics([[0], [1]], [[0], [1]], thresholds=1)
        self.assertEqual(m["macro_auroc"], 1)
        self.assertEqual(m["macro_f1"], 1)
        self.assertTrue(np.isnan(compute_metrics([[1]], [[1]])["macro_auroc"]))


class TrainerIntegrationTests(unittest.TestCase):
    def test_actual_trainer_callback_mask_and_five_leads(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed; run this test in the project environment")
        from src.training.trainer import Trainer
        from src.training.losses import build_multilabel_loss

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(12, 2)
            def forward(self, x):
                return self.fc(x.mean(dim=-1))

        torch.manual_seed(7)
        model = Model()
        trainer = Trainer(model=model, optimizer=torch.optim.SGD(model.parameters(), lr=.01),
                          criterion=build_multilabel_loss(), device="cpu",
                          metric_fn=partial(compute_metrics, label_names=["a", "b"]))
        y = torch.tensor([[0., 0.], [1., 1.], [0., 1.], [1., float("nan")]])
        mask = torch.ones(4, 2); mask[-1, -1] = 0
        batch = {"waveform": torch.randn(4, 12, 32), "labels": y, "label_mask": mask,
                 "record_key": [f"source/{i}" for i in range(4)]}
        for leads, result in trainer.validate_lead_conditions([batch]).items():
            self.assertIn(leads, [12, 6, 4, 3, 2])
            expected = compute_metrics(result["y_true"], result["y_prob"], result["label_mask"],
                                       label_names=["a", "b"])
            self.assertEqual(result["macro_auroc"], expected["macro_auroc"])
            self.assertEqual(result["b/n_observed"], 3)
        batch["label_mask"] = torch.ones(4, 2)
        batch["labels"] = torch.nan_to_num(y)
        self.assertTrue(np.isfinite(trainer.validate([batch])["macro_auroc"]))


if __name__ == "__main__":
    unittest.main()
