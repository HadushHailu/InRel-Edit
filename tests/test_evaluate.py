"""Checks for evaluation masks, paired effects, and whole-world summaries."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import (masked_world_mse, observed_action_colors, response_masks,
                      single_edit_metrics, summarize, validate_branches, evaluate_models)
from models import HistoryEncoder, ResponseDecoder, ResidualEditor, MeanMemoryEditor


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.edges = np.array([[[0, 1], [2, 3]], [[0, 2], [1, 3]]])
        self.actions = np.tile(np.arange(4), (2, 2))
        self.masks = response_masks(self.edges, self.actions)
        self.shape = (2, 2, 8, 3, 4, 2)

    def test_partner_is_other_endpoint_on_relevant_queries(self):
        partner = self.masks["partner"]
        self.assertTrue(partner[0, 0, 0, 1])
        self.assertTrue(partner[0, 0, 1, 0])
        self.assertFalse(partner[0, 0, 2].any())
        self.assertTrue(partner[1, 0, 0, 2])
        self.assertFalse(partner[1, 0, 1].any())
        np.testing.assert_array_equal(partner.sum((1, 2, 3)), [8, 8])
        np.testing.assert_array_equal(self.masks["driven"].sum((1, 2, 3)), [8, 8])

    def test_masked_mean_counts_horizons_and_coordinates(self):
        error = np.full(self.shape, 99.)
        mask = self.masks["partner"]
        expanded = np.broadcast_to(mask[:, :, :, None, :, None], self.shape)
        error[expanded] = 2.
        np.testing.assert_allclose(masked_world_mse(error, mask), [4., 4.])
        error[1][expanded[1]] = 3.
        np.testing.assert_allclose(masked_world_mse(error, mask), [4., 9.])

    def test_unaffected_is_complement_of_selected_pair_all_queries(self):
        mask = self.masks["unaffected"]
        self.assertTrue(mask[0, 0, :, 2:].all())
        self.assertFalse(mask[0, 0, :, :2].any())
        np.testing.assert_array_equal(mask.sum((1, 2, 3)), [32, 32])

    def test_effect_subtracts_same_factual_baseline(self):
        truth0 = np.zeros((2, 8, 3, 4, 2))
        base = np.full_like(truth0, 3.)
        target = np.ones(self.shape)
        prediction = np.full(self.shape, 4.)
        values = single_edit_metrics(prediction, target, base, truth0, self.masks)
        np.testing.assert_allclose(values["effect_all_mse"], 0.)
        np.testing.assert_allclose(values["endpoint_all_mse"], 9.)
        np.testing.assert_allclose(values["leakage_unaffected_mse"], 1.)

    def test_action_identity_is_derived_from_observed_centers(self):
        centers = np.array([[[.1, .2], [.9, .2], [.1, .8], [.9, .8]]])
        command = np.array([[.89, .79, 1., 0.]])
        np.testing.assert_array_equal(observed_action_colors(centers, command), [3])
        swapped = centers[:, [3, 1, 2, 0]]
        np.testing.assert_array_equal(observed_action_colors(swapped, command), [0])

    def test_branch_mismatch_is_rejected(self):
        raw = {"q_before": np.zeros((2, 4, 8, 4, 2)),
               "q_command": np.zeros((2, 4, 8, 4)), "world_id": np.array([2, 3])}
        validate_branches(raw)
        raw["q_command"][0, 2, 1, 0] = 1.
        with self.assertRaises(AssertionError):
            validate_branches(raw)

    def test_paired_bootstrap_ratio_uses_shared_whole_world_resamples(self):
        numerator = np.array([[1., 4., 9.], [4., 9., 16.]])
        metrics = {"single_learned_endpoint_all_mse": numerator,
                   "single_no_edit_endpoint_all_mse": numerator * 4}
        result = summarize(metrics, [10, 20, 30], [0, 1], bootstrap_draws=200)
        ratio = result["ratios"]["learned_vs_no_edit_endpoint_all"]
        self.assertAlmostEqual(ratio["ratio"], .5)
        np.testing.assert_allclose(ratio["ci95"], [.5, .5])
        expected = np.sqrt(numerator.mean())
        self.assertAlmostEqual(result["metrics"]["single_learned_endpoint_all_mse"]["rmse_px"], expected)
        np.testing.assert_allclose(result["metrics"]["single_learned_endpoint_all_mse"]["per_seed_rmse_px"],
                                   np.sqrt(numerator.mean(1)))

    def test_empty_mask_and_negative_mse_rejected(self):
        with self.assertRaises(ValueError):
            masked_world_mse(np.ones(self.shape), np.zeros((2, 2, 8, 4), bool))
        with self.assertRaises(ValueError):
            summarize({"bad": np.array([[-1.]])}, [1], [0], bootstrap_draws=2)

    def test_full_evaluation_preserves_identity_editor_controls(self):
        # No final dataset or checkpoint access: two synthetic observed worlds.
        centers = np.array([[.2, .2], [.8, .2], [.2, .8], [.8, .8]], np.float32)
        positions = np.broadcast_to(centers, (2, 4, 8, 4, 2)).copy()
        commands = np.zeros((2, 4, 8, 4), np.float32)
        for q in range(8):
            commands[:, :, q, :2] = centers[q % 4]
            commands[:, :, q, 2] = 1.
        raw = {"h_before": positions, "h_after": np.zeros(self.shape[:1] + (4, 8, 3, 4, 2), np.float32),
               "h_command": commands, "q_before": positions.copy(), "q_command": commands.copy(),
               "y_true": np.zeros((2, 4, 8, 3, 4, 2), np.float32),
               "y_visual": np.zeros((2, 4, 8, 3, 4, 2), np.float32),
               "edges": self.edges, "world_id": np.array([100, 101])}
        metrics, examples = evaluate_models(raw, HistoryEncoder(), ResponseDecoder(),
                                           ResidualEditor(), MeanMemoryEditor(),
                                           torch.zeros(4, 32), batch_size=2)
        # Different batched GEMM shapes can differ by float32 rounding.
        np.testing.assert_allclose(metrics["single_learned_endpoint_all_mse"],
                                   metrics["single_no_edit_endpoint_all_mse"],
                                   rtol=1e-6, atol=1e-10)
        for key in ("repetition_delta_from_single_mse", "composition_order_delta_mse",
                    "absent_edit_delta_mse"):
            np.testing.assert_allclose(metrics[key], 0., atol=1e-14)
        self.assertTrue(all(value.shape == (2,) for value in metrics.values()))
        self.assertEqual(examples["example_learned_single"].shape, (2, 2, 8, 3, 4, 2))


if __name__ == "__main__":
    unittest.main()
