"""Shape, information-flow, and declared inductive-bias checks."""

import inspect
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import (HistoryEncoder, MeanMemoryEditor, ResidualEditor,
                        ResponseDecoder, body_forces_from_commands,
                        history_tokens, parameter_count)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(1024)
        self.centers = torch.tensor([[.2, .2], [.8, .2], [.2, .8], [.8, .8]],
                                    dtype=torch.float32).expand(2, 8, 4, 2).clone()
        self.commands = torch.cat((self.centers[:, :, 2], torch.randn(2, 8, 2)), dim=-1)
        self.responses = torch.randn(2, 8, 3, 4, 2)
        self.tokens = history_tokens(self.centers, self.commands, self.responses)
        self.query = torch.rand(2, 5, 4, 2)
        self.forces = torch.randn(2, 5, 4, 2)
        self.memory = torch.randn(2, 32)
        self.pair = torch.tensor([[1., 1., 0., 0.], [0., 1., 0., 1.]])

    def test_nearest_observed_centroid_selects_force_recipient(self):
        forces = body_forces_from_commands(self.centers, self.commands)
        torch.testing.assert_close(forces[:, :, 2], self.commands[:, :, 2:])
        self.assertEqual(forces[:, :, [0, 1, 3]].abs().sum().item(), 0)
        # Moving the command to another observed center changes selection.
        moved = self.commands.clone()
        moved[:, :, :2] = self.centers[:, :, 0]
        rerouted = body_forces_from_commands(self.centers, moved)
        torch.testing.assert_close(rerouted[:, :, 0], self.commands[:, :, 2:])

    def test_history_token_and_encoder_shapes(self):
        self.assertEqual(self.tokens.shape, (2, 8, 40))
        encoder = HistoryEncoder()
        memory = encoder(self.tokens)
        self.assertEqual(memory.shape, (2, 32))
        torch.testing.assert_close(memory, encoder.from_observations(
            self.centers, self.commands, self.responses), rtol=0, atol=0)
        memory.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in encoder.parameters()))

    def test_history_order_is_irrelevant_for_reset_trials(self):
        encoder = HistoryEncoder()
        torch.testing.assert_close(encoder(self.tokens),
                                   encoder(self.tokens[:, [7, 2, 4, 0, 6, 1, 3, 5]]),
                                   rtol=1e-5, atol=1e-6)

    def test_decoder_broadcasts_same_memory_over_multiple_queries(self):
        decoder = ResponseDecoder()
        pred = decoder(self.memory, self.query, self.forces)
        self.assertEqual(pred.shape, (2, 5, 3, 4, 2))
        self.assertEqual(decoder.response_matrix(self.memory, self.query).shape,
                         (2, 5, 3, 8, 8))
        for q in range(5):
            torch.testing.assert_close(pred[:, q], decoder(
                self.memory, self.query[:, q], self.forces[:, q]),
                rtol=1e-5, atol=1e-6)
        self.assertEqual(decoder(self.memory[0], self.query[0, 0],
                                 self.forces[0, 0]).shape, (3, 4, 2))

    def test_decoder_zero_force_and_linearity_are_exact_biases(self):
        decoder = ResponseDecoder()
        zero = decoder(self.memory, self.query, torch.zeros_like(self.forces))
        self.assertEqual(zero.abs().sum().item(), 0)
        other = torch.randn_like(self.forces)
        left = decoder(self.memory, self.query, 2.5 * self.forces - .7 * other)
        right = (2.5 * decoder(self.memory, self.query, self.forces)
                 - .7 * decoder(self.memory, self.query, other))
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)

    def test_editor_has_no_future_query_input_and_starts_as_identity(self):
        editor = ResidualEditor()
        self.assertEqual(list(inspect.signature(editor.forward).parameters),
                         ["memory", "pair_mask"])
        torch.testing.assert_close(editor(self.memory, self.pair), self.memory,
                                   rtol=0, atol=0)
        with self.assertRaises(TypeError):
            editor(self.memory, self.pair, self.query)

    def test_frozen_decoder_transmits_gradient_to_editor_only(self):
        encoder, decoder, editor = HistoryEncoder(), ResponseDecoder(), ResidualEditor()
        encoder.requires_grad_(False).eval()
        decoder.requires_grad_(False).eval()
        with torch.no_grad():
            memory = encoder(self.tokens)
        prediction = decoder(editor(memory, self.pair), self.query, self.forces)
        loss = (prediction - torch.randn_like(prediction)).square().mean()
        loss.backward()
        self.assertTrue(all(p.grad is None for p in encoder.parameters()))
        self.assertTrue(all(p.grad is None for p in decoder.parameters()))
        self.assertGreater(editor.delta_mlp[-1].weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in editor.parameters()))

    def test_editor_training_cannot_change_frozen_response_decoder(self):
        decoder, editor = ResponseDecoder().requires_grad_(False), ResidualEditor()
        before = {key: value.clone() for key, value in decoder.state_dict().items()}
        optimizer = torch.optim.Adam(editor.parameters(), lr=.01)
        optimizer.zero_grad()
        pred = decoder(editor(self.memory, self.pair), self.query, self.forces)
        (pred - 1).square().mean().backward()
        optimizer.step()
        for key, value in decoder.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        self.assertGreater((editor(self.memory, self.pair) - self.memory).abs().sum().item(), 0)

    def test_mean_memory_baseline_ignores_sample_memory_values(self):
        mean = torch.randn(32)
        baseline = MeanMemoryEditor(mean)
        # Nonzero editor parameters make this an invariance test beyond identity init.
        with torch.no_grad():
            baseline.editor.delta_mlp[-1].weight.normal_(std=.1)
        first = baseline(self.memory, self.pair)
        second = baseline(self.memory * 300 + 17, self.pair)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.assertFalse(baseline.mean_memory.requires_grad)
        torch.testing.assert_close(baseline.mean_memory, mean, rtol=0, atol=0)
        self.assertEqual(parameter_count(baseline), parameter_count(ResidualEditor()))

    def test_invalid_shapes_and_dtypes_are_rejected(self):
        with self.assertRaises(ValueError):
            HistoryEncoder()(self.tokens[:, :0])
        with self.assertRaises(TypeError):
            HistoryEncoder()(self.tokens.double())
        with self.assertRaises(ValueError):
            history_tokens(self.centers, self.commands[:, :3], self.responses)
        with self.assertRaises(ValueError):
            ResidualEditor()(self.memory, self.pair[:, :3])
        with self.assertRaises(ValueError):
            MeanMemoryEditor(torch.zeros(2, 32))


if __name__ == "__main__":
    unittest.main()
