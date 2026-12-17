"""Physics, observation and branch-consistency checks for latent edits."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import (HORIZONS, LEARNER_INPUT_KEYS, PAIR_DEFINITIONS, PIXELS_PER_PHYSICS_UNIT,
                  extract_centroids, make_split, render_positions, simulate_response)


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.anchors = np.array([[-0.6, -0.6], [0.6, -0.6], [-0.6, 0.6], [0.6, 0.6]])
        self.edges = np.array([[0, 1], [2, 3]])
        self.mass = np.ones(4)
        self.damping = np.zeros(4)
        self.anchor_k = np.zeros(4)

    def run_sim(self, coupling=(6., 6.), force=(1.7, 0.), anchors=None, **kwargs):
        return simulate_response(self.anchors if anchors is None else anchors,
                                 kwargs.pop("mass", self.mass), kwargs.pop("damping", self.damping),
                                 kwargs.pop("anchor_stiffness", self.anchor_k), self.edges,
                                 np.asarray(coupling), 0, np.asarray(force), **kwargs)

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

    def test_cut_is_selective_and_both_cut_composes(self):
        first = self.run_sim(coupling=(6, 7))
        cut_other = self.run_sim(coupling=(6, 0))
        cut_target = self.run_sim(coupling=(0, 7))
        cut_both = self.run_sim(coupling=(0, 0))
        np.testing.assert_array_equal(first[:, :2], cut_other[:, :2])
        np.testing.assert_array_equal(cut_target, cut_both)
        np.testing.assert_array_equal(first[:, 2:], cut_target[:, 2:])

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
        self.assertFalse(set(LEARNER_INPUT_KEYS) & {"edges", "coupling", "mass", "state_coupling", "y_true"})
        np.testing.assert_array_equal(self.data["pair_definitions"], PAIR_DEFINITIONS)

    def test_preintervention_inputs_matched_exactly(self):
        for key in ("h_before", "h_command", "q_before", "q_command"):
            for state in range(1, 4):
                np.testing.assert_array_equal(self.data[key][:, 0], self.data[key][:, state])

    def test_probe_coverage_and_palette_pairs(self):
        for key in ("h_action_color", "q_action_color"):
            for block in (slice(0, 4), slice(4, 8)):
                np.testing.assert_array_equal(np.sort(self.data[key][:, block], -1), np.broadcast_to(np.arange(4), (3, 4)))
        for edges in self.data["edges"]:
            np.testing.assert_array_equal(np.sort(edges.ravel()), np.arange(4))

    def test_ood_changes_only_query_geometry(self):
        for key in ("h_before", "h_after", "h_command", "world_id", "edges", "mass", "coupling", "q_action_color"):
            np.testing.assert_array_equal(self.data[key], self.ood[key], err_msg=key)
        np.testing.assert_array_equal(self.data["q_command"][..., 2:], self.ood["q_command"][..., 2:])
        self.assertGreater(np.max(np.abs(self.data["q_before"] - self.ood["q_before"])), .05)
        self.assertGreater(np.max(np.abs(self.data["y_true"] - self.ood["y_true"])), .1)

    def test_visual_measurement_error_small(self):
        self.assertLess(self.data["visual_error"][1], .1)
        self.assertLess(self.ood["visual_error"][1], .1)
        self.assertGreater(np.max(np.abs(self.data["y_true"])), 1.)

    def test_counterfactual_locality_from_physics(self):
        for world in range(3):
            for cut in (0, 1):
                untouched = self.data["edges"][world, 1 - cut]
                before = self.data["y_true"][world, 0][..., untouched, :]
                after = self.data["y_true"][world, 1 + cut][..., untouched, :]
                np.testing.assert_array_equal(before, after)


if __name__ == "__main__":
    unittest.main()
