"""Portable scoring tests; no final seeds, fitted checkpoints, or saved datasets."""
from itertools import combinations
from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from evaluate import (SCOPES, evaluate_models, graph_structure, intervention_metrics,
                      masked_world_mse, nearest_trained_strength, response_masks,
                      save_results, summarize, wrong_actual_pairs)


class GraphScoringTests(unittest.TestCase):
    def setUp(self):
        self.slots = np.asarray(list(combinations(range(6), 2)))
        self.weights = np.zeros((2, 15))
        for pair in [(0,1), (1,2), (2,3), (3,4)]:
            self.weights[:, np.flatnonzero((self.slots == pair).all(-1))[0]] = 4.
        self.pairs = np.array([[[0,1],[2,3]], [[1,0],[3,2]]])
        self.force = np.zeros((2, 6, 6, 2))
        self.force[:, np.arange(6), np.arange(6), 0] = 1.
        self.masks = response_masks(self.weights, self.pairs, self.force)
        self.shape = (2, 2, 6, 6, 6, 2)

    def test_masks_and_denominators(self):
        counts = {'all':72, 'connected':50, 'selected':20, 'remote':30,
                  'remote_distant':15, 'isolated':12, 'driven':10}
        for scope, count in counts.items():
            np.testing.assert_array_equal(self.masks[scope].sum((1,2,3)), [count]*2)
        self.assertTrue(np.all(self.masks['remote_distant'] <= self.masks['remote']))
        self.assertTrue(self.masks['remote_distant'][0,0,0,2])
        self.assertFalse(self.masks['remote_distant'][0,0,1,2])
        self.assertFalse(self.masks['remote'][0,0,5].any())
        self.assertTrue(self.masks['isolated'][:,:,:,5].all())
        error = np.zeros(self.shape); error[0,0,0,0,2,0] = 3.
        value, count = masked_world_mse(error, self.masks['remote_distant'], return_counts=True)
        self.assertEqual(count[0], 15*6*2)
        self.assertAlmostEqual(value[0], 9/(15*6*2))

    def test_empty_scope_is_missing_not_zero(self):
        weights = np.zeros_like(self.weights)
        weights[:, self.slots[:,1] < 5] = 1.  # complete connected five-body component
        masks = response_masks(weights, self.pairs, self.force)
        value, count = masked_world_mse(np.ones(self.shape), masks['remote_distant'], return_counts=True)
        self.assertTrue(np.isnan(value).all()); np.testing.assert_array_equal(count, 0)

    def test_variable_absent_pair_counts_do_not_dilute_world_error(self):
        weights = self.weights.copy()
        weights[1, np.flatnonzero((self.slots == [0,2]).all(-1))[0]] = 4.
        valid = weights == 0
        shape = (2,15,6,6,6,2)
        mask = np.broadcast_to(valid[:,:,None,None], (2,15,6,6))
        expanded = np.broadcast_to(mask[:,:,:,None,:,None], shape)
        error = np.full(shape,999.)
        error[0][expanded[0]] = 2.; error[1][expanded[1]] = 3.
        values, counts = masked_world_mse(error,mask,return_counts=True)
        np.testing.assert_array_equal(valid.sum(1),[11,10])
        np.testing.assert_allclose(values,[4.,9.])
        np.testing.assert_array_equal(counts,[11*6*6*6*2,10*6*6*6*2])

    def test_invalid_force_and_graph_inputs_rejected(self):
        forces = self.force.copy(); forces[0,0,1,0] = 1.
        with self.assertRaises(ValueError): response_masks(self.weights, self.pairs, forces)
        with self.assertRaises(ValueError): graph_structure(-np.ones_like(self.weights), 6)
        with self.assertRaises(ValueError): masked_world_mse(np.full(self.shape, np.nan), self.masks['all'])

    def test_no_edit_error_equals_true_effect_and_common_baseline(self):
        rng = np.random.default_rng(87)
        true_base = rng.normal(size=(2,6,6,6,2)); base = rng.normal(size=true_base.shape)
        target = rng.normal(size=self.shape)
        pred = np.broadcast_to(base[:,None], self.shape)
        scores = intervention_metrics(pred, target, base, true_base, self.masks)
        for scope, mask in self.masks.items():
            np.testing.assert_array_equal(scores[f'single_correct_effect_{scope}_mse'],
                                          masked_world_mse(target-true_base[:,None], mask))
        perfect_delta = base[:,None]+target-true_base[:,None]
        scores = intervention_metrics(perfect_delta, target, base, true_base, self.masks)
        np.testing.assert_allclose(scores['single_correct_effect_all_mse'], 0., atol=1e-28)
        self.assertGreater(scores['single_correct_endpoint_all_mse'].sum(), 0.)

    def test_wrong_edge_is_other_selected_and_nearest_ties_choose_lower(self):
        wrong = wrong_actual_pairs(self.weights, self.pairs)
        np.testing.assert_array_equal(wrong[0], [[2,3],[0,1]])
        np.testing.assert_array_equal(wrong[1], [[2,3],[0,1]])
        np.testing.assert_array_equal(nearest_trained_strength([.625,.875,1.125,1.375]), [.5,.75,1.25,1.25])

    def test_paired_bootstrap_uses_joint_eligible_worlds(self):
        numerator = np.array([[1.,4.,np.nan,16.], [4.,9.,np.nan,25.]])
        denominator = numerator*4
        denominator[:,3] = np.nan  # the ratio must exclude world3 in BOTH arrays
        scores = {'single_correct_effect_remote_mse':numerator,
                  'single_no_edit_effect_remote_mse':denominator,
                  'empty':np.full((2,4),np.nan)}
        result = summarize(scores, [1,2,3,4], [0,1], bootstrap_draws=100)
        ratio = result['ratios']['correct_vs_no_edit_effect_remote']
        self.assertEqual(ratio['n_eligible_worlds'], 2)
        self.assertAlmostEqual(ratio['ratio'], .5)
        np.testing.assert_allclose(ratio['ci95'], [.5,.5])
        self.assertEqual(result['metrics']['empty']['status'], 'empty_scope')
        self.assertIsNone(result['metrics']['empty']['rmse'])
        self.assertEqual(result['metrics']['single_correct_effect_remote_mse']['n_eligible_worlds'], 3)

    def test_undefined_zero_denominator_and_invalid_seed_eligibility(self):
        result = summarize({'single_correct_effect_isolated_mse':np.ones((2,3)),
                            'single_no_edit_effect_isolated_mse':np.zeros((2,3))},
                           [1,2,3], [0,1], bootstrap_draws=30)
        self.assertEqual(result['ratios']['correct_vs_no_edit_effect_isolated']['status'], 'zero_denominator')
        with self.assertRaises(ValueError):
            summarize({'bad':np.array([[1.,np.nan],[1.,2.]])}, [1,2], [0,1])

    def test_save_outputs_preserves_arrays_and_json_nulls(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'scores'
            save_results(path, {'empty':np.full((2,3),np.nan)}, [1,2,3], [0,1], bootstrap_draws=10)
            result = json.loads(path.with_suffix('.json').read_text())
            self.assertIsNone(result['metrics']['empty']['rmse'])
            self.assertTrue(np.isnan(np.load(path.with_suffix('.npz'))['empty']).all())


class GraphEvaluationSmoke(unittest.TestCase):
    def test_shuffled_effect_only_cancels_wrong_factual_baseline(self):
        from data import make_split
        from models import HistoryEncoder, ResponseDecoder, LatentEditor
        torch.set_num_threads(2); torch.manual_seed(87024)
        raw = make_split(3, 87024)
        # Identity edits have zero effect under every memory, while factual
        # predictions can still change under a complete history permutation.
        raw['alphas'] = np.ones_like(raw['alphas'])
        raw['y'] = np.repeat(raw['y'][:, :1], 3, axis=1)
        scores, _ = evaluate_models(raw, HistoryEncoder(), ResponseDecoder(), LatentEditor(),
                                   batch_size=2, include_composition=False, include_reencoded=False)
        # Expanded edited batches can differ in float32 GEMM roundoff from
        # the unexpanded factual batch, even for an identity edit.
        np.testing.assert_allclose(scores['single_shuffled_effect_only_effect_all_mse'], 0., atol=1e-13)
        np.testing.assert_allclose(scores['single_shuffled_effect_only_endpoint_all_mse'],
                                  scores['single_no_edit_endpoint_all_mse'], rtol=1e-6, atol=1e-10)
        self.assertGreater(scores['single_shuffled_memory_effect_all_mse'].sum(), 0.)

    def test_real_models_targets_composition_and_all_absent_pairs(self):
        from data import make_split, targets_for_edits
        from models import HistoryEncoder, ResponseDecoder, LatentEditor, DirectEffect
        torch.set_num_threads(2); torch.manual_seed(3)
        raw = make_split(3, 87021)
        original_pairs = raw['pairs'].copy()
        # Expanded unseen strengths do not change available base history.
        factors = np.array([.625,.875,1.125,1.375], np.float32)
        raw['pairs'] = np.repeat(raw['pairs'], 4, axis=1)
        raw['alphas'] = np.tile(factors, (3,2))
        raw['y'] = np.concatenate([raw['y'][:,:1], targets_for_edits(raw,raw['pairs'],raw['alphas'])],1)
        calls = []
        def audited_targets(data, pairs, alphas):
            calls.append((pairs.copy(),alphas.copy(),data['q_pos'].shape[1]))
            return targets_for_edits(data,pairs,alphas)
        cache = {}
        scores, diagnostics = evaluate_models(raw,HistoryEncoder(),ResponseDecoder(),LatentEditor(),
                                              target_fn=audited_targets,direct_model=DirectEffect(),
                                              batch_size=2,target_cache=cache)
        self.assertTrue(all(v.shape == (3,) for v in scores.values()))
        np.testing.assert_array_equal(diagnostics['absent_pair_count'],(raw['edge_weights']==0).sum(-1))
        self.assertTrue(np.all(diagnostics['absent_pair_count'] >= 10))
        np.testing.assert_array_equal(calls[0][1],raw['alphas'])  # wrong edge retains requested alpha
        np.testing.assert_array_equal(calls[0][0][:,0],np.sort(original_pairs[:,1],axis=-1))
        np.testing.assert_allclose(scores['identity_response_drift_mse'],0.,atol=1e-12)
        for factor in ('075','050'):
            for mode in ('sequential','product','single','direct_product','no_edit'):
                self.assertIn(f'repeat_{factor}_{mode}_endpoint_all_mse',scores)
        for mode in ('forward','reverse','single','best_single','no_edit'):
            self.assertIn(f'distinct_{mode}_effect_all_mse',scores)
        self.assertTrue(np.all(scores['distinct_best_single_endpoint_all_mse'] <=
                               scores['distinct_single_endpoint_all_mse']+1e-12))
        np.testing.assert_array_equal(scores['single_no_edit_effect_remote_mse'],scores['physical_effect_remote_mse'])
        self.assertGreater(scores['physical_target_separation_all_mse'].sum(),0.)
        self.assertTrue(any(call[2] == raw['h_pos'].shape[1] for call in calls))
        self.assertIn('single_reencoded_post_history_effect_all_mse',scores)
        self.assertEqual(diagnostics['example_reencoded_post_history'].shape,raw['y'][:,1:].shape)
        changed = {**raw, 'alphas': raw['alphas']*1.01}
        with self.assertRaisesRegex(ValueError,'different dataset or edit conditions'):
            evaluate_models(changed,HistoryEncoder(),ResponseDecoder(),LatentEditor(),target_cache=cache)


if __name__ == '__main__':
    unittest.main()
