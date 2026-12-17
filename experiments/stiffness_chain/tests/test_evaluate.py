"""Synthetic checks for chain masks, common baselines, and paired summaries."""
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import evaluate
from evaluate import (SCOPES, evaluate_models, masked_world_mse, observed_action_colors,
                      permute_query_geometry, physical_effect_metrics, response_masks,
                      single_edit_metrics, summarize, two_hop_horizon_metrics,
                      validate_branches)
from models import HistoryEncoder, ResponseDecoder, ResidualEditor, MeanMemoryEditor


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        # Shared middle changes identity and edge orientation between worlds.
        self.edges = np.array([[[0, 1], [1, 2]], [[3, 2], [0, 3]]])
        self.actions = np.tile(np.arange(4), (2, 2))
        self.masks = response_masks(self.edges, self.actions)
        self.shape = (2, 2, 8, 3, 4, 2)

    def raw_fixture(self):
        centers = np.array([[.2, .2], [.8, .2], [.2, .8], [.8, .8]], np.float32)
        positions = np.broadcast_to(centers, (2, 4, 8, 4, 2)).copy()
        commands = np.zeros((2, 4, 8, 4), np.float32)
        for q in range(8):
            commands[:, :, q, :2] = centers[q % 4]
            commands[:, :, q, 2] = 1.
        y = np.zeros((2, 4, 8, 3, 4, 2), np.float32)
        return dict(h_before=positions, h_after=y.copy(), h_command=commands,
                    q_before=positions.copy(), q_command=commands.copy(),
                    y_true=y.copy(), y_visual=y.copy(), edges=self.edges,
                    world_id=np.array([100, 101]))

    def test_scope_membership_and_exact_counts(self):
        counts = dict(all=64, chain=36, selected_pair=24, remote=12,
                      two_hop=4, isolated=16, driven=12)
        for scope, expected in counts.items():
            self.assertEqual(self.masks[scope].shape, (2, 2, 8, 4))
            np.testing.assert_array_equal(self.masks[scope].sum((1, 2, 3)), [expected]*2)
        self.assertTrue(self.masks['remote'][0, 0, 0, 2])  # AB / A -> C
        self.assertTrue(self.masks['remote'][0, 0, 2, 2])  # force C remains chain-relevant
        self.assertFalse(self.masks['remote'][0, 0, 3].any())  # force D excluded
        self.assertTrue(self.masks['isolated'][0, :, :, 3].all())
        self.assertTrue(self.masks['isolated'][1, :, :, 1].all())
        self.assertTrue(self.masks['two_hop'][1, 0, 2, 0])  # edit 3-2 / force2 / read0
        self.assertTrue(self.masks['two_hop'][1, 1, 0, 2])  # edit 0-3 / force0 / read2

    def test_two_hop_is_strict_remote_subset_with_outer_force(self):
        self.assertTrue(np.all(self.masks['two_hop'] <= self.masks['remote']))
        self.assertFalse(self.masks['two_hop'][0, 0, 1].any())  # middle force excluded
        self.assertFalse(self.masks['two_hop'][0, 0, 2].any())  # remote force excluded
        self.assertTrue(self.masks['two_hop'][0, 1, 2, 0])
        np.testing.assert_array_equal(self.masks['chain'],
                                      self.masks['selected_pair'] | self.masks['remote'])

    def test_invalid_graph_and_empty_queries_rejected(self):
        with self.assertRaises(ValueError):
            response_masks(np.array([[[0, 1], [2, 3]]]), np.arange(4)[None])
        with self.assertRaises(ValueError):
            response_masks(self.edges[:1], np.full((1, 8), 3))

    def test_mask_denominator_counts_edges_queries_horizons_and_coordinates(self):
        mask = self.masks['two_hop']
        error = np.full(self.shape, 99.)
        expanded = np.broadcast_to(mask[:, :, :, None, :, None], self.shape)
        error[expanded] = 2.
        error[1][expanded[1]] = 3.
        np.testing.assert_allclose(masked_world_mse(error, mask), [4., 9.])
        error = np.zeros(self.shape)
        error[0, 0, 0, 0, 2, 0] = 2.
        # Four selected E/Q/B entries, three horizons, two coordinates.
        self.assertAlmostEqual(masked_world_mse(error, mask)[0], 4/24)
        with self.assertRaises(ValueError):
            masked_world_mse(error, np.zeros_like(mask))

    def test_exact_no_edit_effect_equals_true_physical_magnitude(self):
        rng = np.random.default_rng(3)
        truth0 = rng.normal(size=(2, 8, 3, 4, 2))
        target = rng.normal(size=self.shape)
        base = rng.normal(size=truth0.shape)
        no_edit = np.broadcast_to(base[:, None], self.shape)
        observed = single_edit_metrics(no_edit, target, base, truth0, self.masks)
        physical = physical_effect_metrics(target, truth0, self.masks)
        for scope in SCOPES:
            np.testing.assert_array_equal(observed[f'effect_{scope}_mse'],
                                          physical[f'physical_effect_{scope}_mse'])
        horizon = two_hop_horizon_metrics(no_edit, target, base, truth0, self.masks['two_hop'])
        for h in range(3):
            np.testing.assert_array_equal(horizon[f'effect_two_hop_h{h}_mse'],
                                          physical[f'physical_effect_two_hop_h{h}_mse'])

    def test_effect_uses_common_original_factual_baseline(self):
        truth0 = np.zeros((2, 8, 3, 4, 2)); base = np.full_like(truth0, 3.)
        target = np.ones(self.shape); prediction = np.full(self.shape, 4.)
        values = single_edit_metrics(prediction, target, base, truth0, self.masks)
        np.testing.assert_allclose(values['effect_all_mse'], 0.)
        np.testing.assert_allclose(values['endpoint_all_mse'], 9.)
        np.testing.assert_allclose(values['leakage_isolated_mse'], 1.)
        # A matched-geometry baseline is a distinct, explicitly named diagnostic.
        matched = single_edit_metrics(prediction, target, base+1, truth0, self.masks)
        np.testing.assert_allclose(matched['effect_all_mse'], 1.)

    def test_physical_chain_has_remote_effect_but_isolated_body_is_unchanged(self):
        from data import simulate_response
        anchors = np.array([[.2, .3], [.5, .3], [.8, .3], [.5, .8]])
        args = (anchors, np.ones(4), np.full(4, .2), np.ones(4), self.edges[0])
        intact = simulate_response(*args, np.array([6., 8.]), 0, np.array([1., 0.]))
        half = simulate_response(*args, np.array([3., 8.]), 0, np.array([1., 0.]))
        self.assertGreater(abs((half-intact)[-1, 2, 0]), 1e-5)
        np.testing.assert_array_equal((half-intact)[:, 3], 0.)

    def test_observed_recipient_and_geometry_permutation_are_separate(self):
        centers = np.array([[[.1, .2], [.9, .2], [.1, .8], [.9, .8]]])
        command = np.array([[.89, .79, 1., 0.]])
        np.testing.assert_array_equal(observed_action_colors(centers, command), [3])
        np.testing.assert_array_equal(permute_query_geometry(centers), centers[:, [1, 2, 3, 0]])
        np.testing.assert_array_equal(centers[:, 0], [[.1, .2]])

    def test_branch_mismatch_rejected(self):
        raw = self.raw_fixture(); validate_branches(raw)
        raw['q_command'][0, 2, 1, 0] = 1.
        with self.assertRaises(AssertionError): validate_branches(raw)

    def test_paired_world_bootstrap_and_zero_denominator(self):
        numerator = np.array([[1., 4., 9.], [4., 9., 16.], [9., 16., 25.]])
        metrics = {'single_learned_endpoint_two_hop_mse': numerator,
                   'single_no_edit_endpoint_two_hop_mse': numerator*4,
                   'single_learned_effect_isolated_mse': numerator,
                   'single_no_edit_effect_isolated_mse': np.zeros_like(numerator)}
        result = summarize(metrics, [10, 20, 30], [0, 1, 2], bootstrap_draws=200)
        ratio = result['ratios']['learned_vs_no_edit_endpoint_two_hop']
        self.assertAlmostEqual(ratio['ratio'], .5)
        np.testing.assert_allclose(ratio['ci95'], [.5, .5])
        self.assertAlmostEqual(result['metrics']['single_learned_endpoint_two_hop_mse']['rmse_px'],
                               np.sqrt(numerator.mean()))
        self.assertIsNone(result['ratios']['learned_vs_no_edit_effect_isolated']['ratio'])
        for bad in (-1., np.nan):
            with self.assertRaises(ValueError):
                summarize({'bad': np.array([[bad]])}, [1], [0], bootstrap_draws=2)

    def test_full_synthetic_evaluation_has_controls_and_no_repetition(self):
        torch.manual_seed(2)
        raw = self.raw_fixture()
        metrics, examples = evaluate_models(raw, HistoryEncoder(), ResponseDecoder(),
                                           ResidualEditor(), MeanMemoryEditor(),
                                           torch.zeros(4, 32), batch_size=2)
        np.testing.assert_allclose(metrics['single_learned_endpoint_all_mse'],
                                   metrics['single_no_edit_endpoint_all_mse'], rtol=1e-6, atol=1e-10)
        for key in ('composition_order_delta_mse', 'absent_edit_delta_mse'):
            np.testing.assert_allclose(metrics[key], 0., atol=1e-14)
        self.assertFalse(any('repetition' in k or 'idempot' in k for k in metrics))
        for scope in SCOPES:
            self.assertIn(f'wrong_geometry_matched_effect_{scope}_mse', metrics)
            self.assertIn(f'single_wrong_geometry_endpoint_{scope}_mse', metrics)
        self.assertTrue(all(v.shape == (2,) for v in metrics.values()))
        self.assertEqual(examples['example_learned_single'].shape, self.shape)
        self.assertGreater(metrics['single_wrong_geometry_effect_all_mse'].sum(), 0.)
        np.testing.assert_allclose(metrics['wrong_geometry_matched_effect_all_mse'], 0., atol=1e-14)

    def test_final_data_hash_guard_runs_before_data_loading(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root/'results').mkdir(); (root/'data').mkdir()
            (root/'data/test.npz').write_bytes(b'not-the-sealed-data')
            (root/'results/test_manifest.json').write_text(json.dumps({'sha256': {'test': 'wrong'}}))
            verify = mock.Mock()
            with mock.patch.object(evaluate, 'ROOT', root), \
                 mock.patch.dict(sys.modules, {'seal': types.SimpleNamespace(verify=verify)}), \
                 mock.patch.object(evaluate, 'load') as loader:
                with self.assertRaisesRegex(AssertionError, 'hash mismatch'):
                    evaluate.evaluate_split('test', [0])
                verify.assert_called_once(); loader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
