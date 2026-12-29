"""Independent physical and data-contract checks for variable spring graphs."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import (ALL_PAIRS, EDIT_ALPHAS, HORIZONS, LEARNER_INPUT_KEYS, RESPONSE_SCALE,
                  TOPOLOGY_EDGES, apply_weight_edits, geometry, make_split,
                  simulate_response, targets_for_edits, targets_for_edit_sequences)


def rk4_reference(pos, mass, anchor, gamma, weights, force, dt=.0005):
    """Independent body/edge force accumulation; no modal/matrix helper reuse."""
    q, v = np.zeros((6, 2)), np.zeros((6, 2))
    direction = pos[ALL_PAIRS[:, 1]] - pos[ALL_PAIRS[:, 0]]
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    def acceleration(displacement, velocity, applied):
        total = -anchor[:, None] * displacement - gamma * mass[:, None] * velocity + applied
        for pair, strength, axis in zip(ALL_PAIRS, weights, direction):
            a, b = pair
            spring_force = strength * np.dot(displacement[b] - displacement[a], axis) * axis
            total[a] += spring_force
            total[b] -= spring_force
        return total / mass[:, None]
    results = []
    t = 0.
    for horizon in HORIZONS:
        while t < horizon - 1e-12:
            boundary = min(horizon, .2) if t < .2 - 1e-12 else horizon
            step = min(dt, boundary - t)
            applied = force if t < .2 - 1e-12 else 0.
            k1q, k1v = v, acceleration(q, v, applied)
            k2q = v + step * k1v / 2
            k2v = acceleration(q + step * k1q / 2, k2q, applied)
            k3q = v + step * k2v / 2
            k3v = acceleration(q + step * k2q / 2, k3q, applied)
            k4q = v + step * k3v
            k4v = acceleration(q + step * k3q, k4q, applied)
            q = q + step * (k1q + 2*k2q + 2*k3q + k4q) / 6
            v = v + step * (k1v + 2*k2v + 2*k3v + k4v) / 6
            t += step
        results.append(q.copy())
    return np.stack(results)


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(91)
        self.positions, self.forces = [x[0, 0] for x in geometry(rng, 1, 6)]
        self.mass = np.array([.7, .9, 1.1, 1.3, 1.5, 1.6])
        self.anchor = np.linspace(.8, 2.2, 6)
        self.gamma = .47
        self.weights = np.zeros(15)
        for pair, strength in zip(TOPOLOGY_EDGES[3], [2, 4, 7, 10, 12]):
            self.weights[np.all(ALL_PAIRS == np.sort(pair), axis=-1)] = strength

    def run_sim(self, **changes):
        inputs = dict(positions=self.positions, mass=self.mass, anchor=self.anchor,
                      gamma=self.gamma, edge_weights=self.weights, forces=self.forces)
        inputs.update(changes)
        return simulate_response(**inputs)

    def test_modal_response_matches_independent_rk4(self):
        # Simultaneous forces exercise all modal projections, including the
        # isolated oscillator. Parameters span the stated physical range.
        force = np.random.default_rng(19).normal(size=(6, 2))
        exact = self.run_sim(forces=force)
        reference = rk4_reference(self.positions, self.mass, self.anchor,
                                  self.gamma, self.weights, force)
        np.testing.assert_allclose(exact, reference, atol=1e-9, rtol=1e-8)

    def test_free_particle_matches_pulse_analytic_solution(self):
        result = self.run_sim(anchor=np.zeros(6), gamma=0., edge_weights=np.zeros(15))
        expected = (.2 * HORIZONS - .5*.2**2)[:, None, None] * self.forces / self.mass[:, None]
        np.testing.assert_allclose(result, expected, atol=1e-13)

    def test_damped_free_particle_matches_analytic_solution(self):
        result = self.run_sim(anchor=np.zeros(6), edge_weights=np.zeros(15))
        def step(t):
            return t/self.gamma + np.expm1(-self.gamma*t)/self.gamma**2
        pulse = step(HORIZONS) - step(HORIZONS-.2)
        expected = pulse[:, None, None] * self.forces / self.mass[:, None]
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_critical_and_overdamped_modes_match_reference(self):
        for gamma in [2., 3.]:
            exact = self.run_sim(mass=np.ones(6), anchor=np.ones(6),
                                 gamma=gamma, edge_weights=np.zeros(15))
            reference = rk4_reference(self.positions, np.ones(6), np.ones(6),
                                      gamma, np.zeros(15), self.forces, dt=.001)
            np.testing.assert_allclose(exact, reference, atol=1e-10)

    def test_isolated_body_invariant_under_connected_edits(self):
        force = np.zeros((6, 2)); force[5] = [.7, -.4]
        intact = self.run_sim(forces=force)
        changed = self.run_sim(forces=force, edge_weights=self.weights*.5)
        np.testing.assert_allclose(intact[:, 5], changed[:, 5], atol=1e-13, rtol=0)
        np.testing.assert_allclose(intact[:, :5], 0., atol=1e-13)
        self.assertGreater(np.linalg.norm(intact[-1, 5]), .01)

    def test_force_linearity(self):
        other = np.random.default_rng(3).normal(size=(6, 2))
        expected = self.run_sim() * .3 + self.run_sim(forces=other) * 1.7
        actual = self.run_sim(forces=.3*self.forces + 1.7*other)
        np.testing.assert_allclose(actual, expected, atol=1e-13)

    def test_rotation_equivariance(self):
        angle = .79
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        actual = self.run_sim(positions=self.positions@rot.T, forces=self.forces@rot.T)
        np.testing.assert_allclose(actual, self.run_sim()@rot.T, atol=1e-12)

    def test_body_permutation_equivariance(self):
        perm = np.array([4, 2, 5, 0, 3, 1])
        matrix = np.zeros((6, 6)); matrix[ALL_PAIRS[:, 0], ALL_PAIRS[:, 1]] = self.weights
        matrix += matrix.T
        permuted_weights = matrix[np.ix_(perm, perm)][ALL_PAIRS[:, 0], ALL_PAIRS[:, 1]]
        actual = self.run_sim(positions=self.positions[perm], mass=self.mass[perm],
                             anchor=self.anchor[perm], forces=self.forces[perm], edge_weights=permuted_weights)
        np.testing.assert_allclose(actual, self.run_sim()[:, perm], atol=1e-12)

    def test_geometry_controls_directional_response(self):
        pos = np.array([[-1., 0.], [0., 0.], [0., 1.], [1., 1.], [1., 0.], [-1., 1.]])
        weights = np.zeros(15); weights[0] = 6.
        force = np.zeros((6, 2)); force[0, 0] = 1.
        horizontal = self.run_sim(positions=pos, edge_weights=weights, forces=force)
        rot = np.array([[0., -1.], [1., 0.]])
        vertical = self.run_sim(positions=pos@rot.T, edge_weights=weights, forces=force)
        self.assertGreater(np.max(np.abs(horizontal[:, 1])), .01)
        np.testing.assert_allclose(vertical[:, 1], 0., atol=1e-13)

    def test_broadcast_matches_individual_cases(self):
        batch = self.run_sim(edge_weights=np.stack([self.weights, self.weights*.5]))
        self.assertEqual(batch.shape, (2, 6, 6, 2))
        np.testing.assert_allclose(batch[0], self.run_sim(), atol=0)
        np.testing.assert_allclose(batch[1], self.run_sim(edge_weights=self.weights*.5), atol=0)

    def test_wrong_actual_edge_changes_distinguishable_full_targets(self):
        force = np.eye(12).reshape(12, 6, 2)
        pairs = np.array([[[0, 1]], [[3, 4]]])
        weights = apply_weight_edits(self.weights, pairs, np.full((2, 1), .5))
        outputs = self.run_sim(forces=force[None], edge_weights=weights[:, None])
        # Separation exceeds 0.01 output units across the complete response,
        # rather than relying on a selected body, horizon, or strong query.
        self.assertGreater(RESPONSE_SCALE*np.sqrt(np.mean((outputs[0]-outputs[1])**2)), .01)

    def test_invalid_inputs_rejected(self):
        for changes in [dict(mass=np.zeros(6)), dict(gamma=-.1),
                        dict(edge_weights=-np.ones(15)), dict(positions=np.zeros((6, 2)))]:
            with self.assertRaises(ValueError): self.run_sim(**changes)


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_split(4, 83)
        cls.heldout = make_split(2, 84, heldout_topology=True)

    def test_contract_and_scaffold_separation(self):
        d = self.data
        self.assertEqual(d['h_pos'].shape, (4, 24, 6, 2))
        self.assertEqual(d['h_force'].shape, (4, 24, 6, 2))
        self.assertEqual(d['h_y'].shape, (4, 3, 24, 6, 6, 2))
        self.assertEqual(d['q_pos'].shape, (4, 12, 6, 2))
        self.assertEqual(d['q_force'].shape, (4, 12, 6, 2))
        self.assertEqual(d['y'].shape, (4, 3, 12, 6, 6, 2))
        self.assertEqual(d['pairs'].shape, (4, 2, 2))
        self.assertEqual(d['alphas'].shape, (4, 2))
        self.assertFalse(set(LEARNER_INPUT_KEYS) & {'mass', 'anchor', 'gamma', 'edge_weights', 'topology_id'})
        for key in LEARNER_INPUT_KEYS:
            self.assertEqual(d[key].dtype, np.float32)
            self.assertTrue(np.isfinite(d[key]).all())

    def test_recipients_balanced_and_forces_localized(self):
        for prefix, trials in [('h', 24), ('q', 12)]:
            force = self.data[prefix+'_force']
            active = np.linalg.norm(force, axis=-1) > 0
            np.testing.assert_array_equal(active.sum(-1), np.ones((4, trials)))
            np.testing.assert_array_equal(active.sum(1), np.full((4, 6), trials//6))
            magnitudes = np.linalg.norm(force, axis=-1)[active]
            self.assertGreaterEqual(magnitudes.min(), 1.2-1e-6)
            self.assertLessEqual(magnitudes.max(), 2.+1e-6)

    def test_geometry_separated_and_rearranged(self):
        pos = self.data['h_pos']
        distances = np.linalg.norm(pos[..., ALL_PAIRS[:, 0], :]-pos[..., ALL_PAIRS[:, 1], :], axis=-1)
        self.assertGreater(distances.min(), .5)
        self.assertGreater(np.max(np.abs(pos[:, 1:]-pos[:, :1])), 1.)

    def test_hidden_graph_has_one_isolated_and_five_connected(self):
        for weights, isolated, topology in zip(self.data['edge_weights'], self.data['isolated_body'], self.data['topology_id']):
            edges = ALL_PAIRS[weights>0]
            self.assertEqual(len(edges), len(TOPOLOGY_EDGES[topology]))
            degree = np.bincount(edges.ravel(), minlength=6)
            self.assertEqual(np.flatnonzero(degree==0).tolist(), [isolated])
            reached = {int(edges[0, 0])}
            for _ in range(5):
                for a,b in edges:
                    if a in reached or b in reached: reached.update([int(a),int(b)])
            self.assertEqual(len(reached), 5)

    def test_heldout_topology_same_degree_but_nonisomorphic(self):
        self.assertTrue(np.all(self.data['topology_id']<4))
        self.assertTrue(np.all(self.heldout['topology_id']==4))
        matrices = []
        for edges in TOPOLOGY_EDGES[3:5]:
            adjacency = np.zeros((6, 6), dtype=int)
            adjacency[edges[:, 0], edges[:, 1]] = 1
            adjacency |= adjacency.T
            matrices.append(adjacency)
        np.testing.assert_array_equal(np.sort(matrices[0].sum(0)), np.sort(matrices[1].sum(0)))
        self.assertEqual(matrices[0].sum(), matrices[1].sum())
        self.assertEqual(np.trace(np.linalg.matrix_power(matrices[0], 3))//6, 1)
        self.assertEqual(np.trace(np.linalg.matrix_power(matrices[1], 3))//6, 0)

    def test_selected_edits_distinct_actual_and_supported(self):
        for weights, pairs in zip(self.data['edge_weights'], self.data['pairs']):
            self.assertFalse(np.array_equal(pairs[0], pairs[1]))
            for pair in pairs:
                self.assertLess(pair[0], pair[1])
                self.assertGreater(weights[np.all(ALL_PAIRS==pair,axis=1)][0], 0)
        self.assertTrue(np.isin(self.data['alphas'], EDIT_ALPHAS).all())

    def test_recomputed_single_edits_match_saved_branch_targets(self):
        recomputed = targets_for_edits(self.data, self.data['pairs'], self.data['alphas'])
        np.testing.assert_array_equal(recomputed, self.data['y'][:, 1:])

    def test_composition_commutes_and_repeated_half_is_quarter(self):
        pairs = self.data['pairs']
        sequence = np.stack([pairs, pairs[:, ::-1]], axis=1)
        alpha = np.full((4, 2, 2), .5)
        targets = targets_for_edit_sequences(self.data, sequence, alpha)
        np.testing.assert_array_equal(targets[:, 0], targets[:, 1])
        repeat = np.repeat(pairs[:, :1, None], 2, axis=2)
        repeated = targets_for_edit_sequences(self.data, repeat, np.full((4, 1, 2), .5))
        quarter = targets_for_edits(self.data, pairs[:, :1], np.full((4, 1), .25))
        np.testing.assert_array_equal(repeated, quarter)

    def test_absent_edit_preserves_base_and_isolated_invariant(self):
        pairs = np.stack([ALL_PAIRS[np.flatnonzero(w==0)[0]] for w in self.data['edge_weights']])[:, None]
        absent = targets_for_edits(self.data, pairs, np.full((4, 1), 1.5))
        np.testing.assert_array_equal(absent[:, 0], self.data['y'][:, 0])
        for w, isolated in enumerate(self.data['isolated_body']):
            difference = (self.data['y'][w, 1:, ..., isolated, :]
                          - self.data['y'][w, :1, ..., isolated, :])
            np.testing.assert_allclose(difference, 0., atol=1e-11)

    def test_generator_repeatability(self):
        again = make_split(4, 83)
        for key in self.data:
            np.testing.assert_array_equal(again[key], self.data[key], err_msg=key)


if __name__ == '__main__':
    unittest.main()
