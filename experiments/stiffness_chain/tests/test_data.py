"""Physics, observation and pairing checks for nonzero chain stiffness edits."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import (HORIZONS, STATE_KEEP, LEARNER_INPUT_KEYS, PAIR_DEFINITIONS, PIXELS_PER_PHYSICS_UNIT,
                  extract_centroids, make_split, render_positions, simulate_response)


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.anchors = np.array([[-0.6, 0.], [0., 0.], [0.6, 0.], [0.2, 0.8]])
        self.edges = np.array([[0, 1], [1, 2]])
        self.mass = np.ones(4)
        self.damping = np.zeros(4)
        self.anchor_k = np.zeros(4)

    def run_sim(self, coupling=(6., 6.), force=(1.7, 0.), anchors=None, **kwargs):
        return simulate_response(self.anchors if anchors is None else anchors,
                                 kwargs.pop("mass", self.mass), kwargs.pop("damping", self.damping),
                                 kwargs.pop("anchor_stiffness", self.anchor_k), self.edges,
                                 np.asarray(coupling), kwargs.pop("action_target", 0),
                                 np.asarray(force), **kwargs)

    def test_uncoupled_free_particle_matches_analytic_pulse(self):
        result = self.run_sim(coupling=(0, 0), force=(1.7, -0.8), dt=0.007)
        scalar = 0.2 * HORIZONS - 0.5 * 0.2 ** 2
        np.testing.assert_allclose(result[:, 0], scalar[:, None] * np.array([1.7, -0.8]), atol=1e-12)
        np.testing.assert_allclose(result[:, 1:], 0, atol=1e-14)

    def test_uncoupled_anchored_particle_matches_analytic_pulse(self):
        mass = np.full(4, 1.1)
        anchor_k = np.full(4, 1.6)
        result = self.run_sim(coupling=(0, 0), mass=mass, anchor_stiffness=anchor_k)
        omega = np.sqrt(1.6 / 1.1)
        expected = 1.7 / 1.6 * (np.cos(omega * (HORIZONS - 0.2)) - np.cos(omega * HORIZONS))
        np.testing.assert_allclose(result[:, 0, 0], expected, atol=1e-10)

    def test_rotation_equivariance(self):
        angle = 0.73
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        first = self.run_sim(force=(1.2, -0.8), damping=np.full(4, .3), anchor_stiffness=np.full(4, 1.4))
        second = self.run_sim(anchors=self.anchors @ rotation.T, force=np.array([1.2, -0.8]) @ rotation.T,
                              damping=np.full(4, .3), anchor_stiffness=np.full(4, 1.4))
        np.testing.assert_allclose(second, first @ rotation.T, atol=1e-12)

    def test_geometry_changes_response_to_same_push(self):
        horizontal = self.run_sim()
        rotation = np.array([[0., -1.], [1., 0.]])
        vertical = self.run_sim(anchors=self.anchors @ rotation.T)
        self.assertGreater(abs(horizontal[-1, 1, 0]), .01)
        np.testing.assert_allclose(vertical[:, 1], 0, atol=1e-14)

    def test_halving_ab_changes_remote_c_while_link_stays_active(self):
        parameters = dict(damping=np.full(4, .3), anchor_stiffness=np.full(4, 1.4))
        intact = self.run_sim(coupling=(6, 7), **parameters)
        half_ab = self.run_sim(coupling=(3, 7), **parameters)
        cut_ab = self.run_sim(coupling=(0, 7), **parameters)
        self.assertGreater(np.linalg.norm(intact[-1, 2]), .01)
        self.assertGreater(np.linalg.norm(half_ab[-1, 2]), .01)
        self.assertGreater(np.linalg.norm(half_ab[-1, 2] - intact[-1, 2]), .001)
        np.testing.assert_array_equal(cut_ab[:, 1:3], 0.)
        self.assertGreater(np.linalg.norm(half_ab[-1, 1:3] - cut_ab[-1, 1:3]), .01)

    def test_isolated_d_exactly_invariant_even_when_d_is_forced(self):
        for target in (0, 3):
            branches = self.run_sim(coupling=np.array([[6, 7], [3, 7], [6, 3.5], [3, 3.5]]),
                                    action_target=target, damping=np.full(4, .3),
                                    anchor_stiffness=np.full(4, 1.4))
            for state in range(1, 4):
                np.testing.assert_array_equal(branches[state, :, 3], branches[0, :, 3])
            if target == 3:
                self.assertGreater(np.linalg.norm(branches[0, -1, 3]), .1)
                np.testing.assert_array_equal(branches[..., :3, :], 0.)

    def test_halving_adjacent_bc_also_changes_a_for_fixed_push(self):
        first = self.run_sim(coupling=(6, 7))
        other = self.run_sim(coupling=(6, 3.5))
        self.assertGreater(np.linalg.norm(first[-1, 0] - other[-1, 0]), .001)

    def test_blocking_bc_eliminates_remote_ab_edit_effect(self):
        # Cutting BC is an evaluator physics fixture, not the learned edit.
        # Driving A can affect C through AB only while the BC path exists.
        active = self.run_sim(coupling=(6, 7))
        active_half = self.run_sim(coupling=(3, 7))
        blocked = self.run_sim(coupling=(6, 0))
        blocked_half = self.run_sim(coupling=(3, 0))
        self.assertGreater(np.linalg.norm(active_half[-1, 2] - active[-1, 2]), .001)
        np.testing.assert_array_equal(blocked[:, 2], 0.)
        np.testing.assert_array_equal(blocked_half[:, 2], 0.)
        np.testing.assert_array_equal(blocked_half[:, 2] - blocked[:, 2], 0.)

    def test_orthogonal_chain_suppresses_remote_effect_despite_active_links(self):
        # With isotropic anchors/damping, AB transmits only x motion while the
        # orthogonal BC link responds only to y motion. Connectivity alone is
        # therefore insufficient to predict a nonzero two-hop response.
        anchors = np.array([[-.6, 0.], [0., 0.], [0., .6], [.7, .8]])
        parameters = dict(anchors=anchors, damping=np.full(4, .3),
                          anchor_stiffness=np.full(4, 1.4))
        intact = self.run_sim(coupling=(6, 7), **parameters)
        half_ab = self.run_sim(coupling=(3, 7), **parameters)
        self.assertGreater(np.linalg.norm(intact[-1, 1]), .01)
        self.assertGreater(np.linalg.norm(half_ab[-1, 1] - intact[-1, 1]), .001)
        np.testing.assert_array_equal(intact[:, 2], 0.)
        np.testing.assert_array_equal(half_ab[:, 2], 0.)

    def test_rk4_timestep_refinement_at_longest_horizon(self):
        # Stress the fastest permitted response with low masses and high
        # stiffness, checking both aligned and asymmetric shared-body chains.
        anchors = np.stack([self.anchors,
                            np.array([[-.62, -.52], [.48, -.38],
                                      [-.42, .57], [.67, .64]])])
        parameters = dict(anchors=anchors, mass=np.full(4, .8),
                          damping=np.full(4, .15),
                          anchor_stiffness=np.full(4, 2.2),
                          coupling=(9, 9), force=(1.2, 1.6),
                          horizons=np.array([1.2]))
        coarse = self.run_sim(dt=.005, **parameters)
        fine = self.run_sim(dt=.0025, **parameters)
        self.assertLess(np.max(np.abs(coarse - fine)), 1e-7)

    def test_batch_and_single_simulation_match(self):
        batched = self.run_sim(coupling=np.array([[6, 7], [0, 7]]))
        np.testing.assert_allclose(batched[0], self.run_sim(coupling=(6, 7)), atol=0)
        np.testing.assert_allclose(batched[1], self.run_sim(coupling=(0, 7)), atol=0)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            self.run_sim(mass=np.zeros(4))
        with self.assertRaises(ValueError):
            self.run_sim(dt=0)


class VisualTests(unittest.TestCase):
    def test_color_centroids_are_subpixel_accurate(self):
        rng = np.random.default_rng(155)
        base = np.array([[.2, .2], [.8, .2], [.2, .8], [.8, .8]])
        positions = base + rng.uniform(-.045, .045, (100, 4, 2))
        rgb = render_positions(positions)
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertEqual(rgb.shape, (100, 3, 64, 64))
        inferred = extract_centroids(rgb)
        self.assertLess(np.max(np.abs(inferred - positions)) * 63, .025)

    def test_renderer_does_not_take_mechanism_inputs(self):
        import inspect
        self.assertEqual(list(inspect.signature(render_positions).parameters), ["positions"])
        self.assertEqual(list(inspect.signature(extract_centroids).parameters), ["images"])


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_split(3, 77)
        cls.ood = make_split(3, 77, "ood")

    def test_contract_and_finite_observations(self):
        self.assertEqual(self.data["h_before"].shape, (3, 4, 8, 4, 2))
        self.assertEqual(self.data["h_after"].shape, (3, 4, 8, 3, 4, 2))
        self.assertEqual(self.data["q_command"].shape, (3, 4, 8, 4))
        self.assertEqual(self.data["y_visual"].shape, (3, 4, 8, 3, 4, 2))
        for key in LEARNER_INPUT_KEYS:
            self.assertTrue(np.isfinite(self.data[key]).all(), key)
        self.assertFalse(set(LEARNER_INPUT_KEYS) & {"edges", "coupling", "mass", "state_coupling", "y_true", "chain_roles", "position_bounds"})
        np.testing.assert_array_equal(self.data["pair_definitions"], PAIR_DEFINITIONS)

    def test_preintervention_inputs_matched_exactly(self):
        for key in ("h_before", "h_command", "q_before", "q_command"):
            for state in range(1, 4):
                np.testing.assert_array_equal(self.data[key][:, 0], self.data[key][:, state])

    def test_probe_coverage_and_palette_chain(self):
        for key in ("h_action_color", "q_action_color"):
            for block in (slice(0, 4), slice(4, 8)):
                np.testing.assert_array_equal(np.sort(self.data[key][:, block], -1), np.broadcast_to(np.arange(4), (3, 4)))
        for edges, roles in zip(self.data["edges"], self.data["chain_roles"]):
            a, b, c, isolated = roles
            np.testing.assert_array_equal(np.sort(roles), np.arange(4))
            self.assertTrue(np.all(edges[:, 0] < edges[:, 1]))
            self.assertEqual({tuple(edge) for edge in edges},
                             {tuple(sorted([a, b])), tuple(sorted([b, c]))})
            np.testing.assert_array_equal(np.bincount(edges.ravel(), minlength=4)[roles], [1, 2, 1, 0])
            self.assertNotIn(isolated, edges)

    def test_counterfactual_stiffness_is_halved_never_cut(self):
        expected = self.data["coupling"][:, None, :] * STATE_KEEP[None]
        np.testing.assert_array_equal(self.data["state_coupling"], expected)
        self.assertGreater(self.data["state_coupling"].min(), 0.)
        np.testing.assert_array_equal(self.data["state_coupling"][:, 1, 1], self.data["coupling"][:, 1])
        np.testing.assert_array_equal(self.data["state_coupling"][:, 2, 0], self.data["coupling"][:, 0])

    def test_ood_changes_only_query_geometry(self):
        for key in ("h_before", "h_after", "h_command", "world_id", "edges", "chain_roles", "mass", "damping", "anchor_stiffness", "coupling", "state_coupling", "q_action_color"):
            np.testing.assert_array_equal(self.data[key], self.ood[key], err_msg=key)
        np.testing.assert_array_equal(self.data["q_command"][..., 2:], self.ood["q_command"][..., 2:])
        self.assertGreater(np.max(np.abs(self.data["q_before"] - self.ood["q_before"])), .05)
        self.assertGreater(np.max(np.abs(self.data["y_true"] - self.ood["y_true"])), .1)

    def test_visual_measurement_error_small(self):
        self.assertLess(self.data["visual_error"][1], .1)
        self.assertLess(self.ood["visual_error"][1], .1)
        self.assertGreater(np.max(np.abs(self.data["y_true"])), 1.)

    def test_isolated_body_locality_from_physics(self):
        for world in range(3):
            isolated = self.data["chain_roles"][world, 3]
            for state in (1, 2, 3):
                before = self.data["y_true"][world, 0][..., isolated, :]
                after = self.data["y_true"][world, state][..., isolated, :]
                np.testing.assert_array_equal(before, after)

    def test_two_hop_effect_is_present_in_generated_queries(self):
        values = []
        for world in range(3):
            a, b, c, _ = self.data["chain_roles"][world]
            edge = np.flatnonzero(np.all(self.data["edges"][world] == np.sort([a, b]), axis=-1))[0]
            queries = self.data["q_action_color"][world] == a
            difference = (self.data["y_true"][world, edge + 1, queries, :, c, :]
                          - self.data["y_true"][world, 0, queries, :, c, :])
            values.extend(difference.ravel())
        self.assertGreater(np.sqrt(np.mean(np.square(values))), .01)


if __name__ == "__main__":
    unittest.main()
