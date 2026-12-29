import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import torch
import unittest
from models import HistoryEncoder, ResponseDecoder, LatentEditor, DirectEffect

torch.set_num_threads(2)

def inputs():
    torch.manual_seed(12)
    pos = torch.randn(3, 12, 6, 2)
    forces = torch.zeros_like(pos)
    forces[:, :, 2] = torch.randn(3, 12, 2)
    return pos, forces

def test_history_order_invariant():
    enc = HistoryEncoder().eval()
    p, f = inputs(); y = torch.randn(3, 12, 6, 6, 2)
    permutation = torch.randperm(12)
    torch.testing.assert_close(enc(p, f, y), enc(p[:, permutation], f[:, permutation], y[:, permutation]))

def test_decoder_force_linearity_and_zero():
    p, f = inputs(); m = torch.randn(3, 96); dec = ResponseDecoder()
    assert dec(m, p, f).shape == (3, 12, 6, 6, 2)
    torch.testing.assert_close(dec(m, p, 2*f), 2*dec(m, p, f))
    assert torch.count_nonzero(dec(m, p, torch.zeros_like(f))) == 0

def test_editor_pair_symmetry_identity_and_reuse():
    editor = LatentEditor(); m = torch.randn(3, 96); pairs = torch.tensor([[0, 1], [2, 4], [1, 5]])
    a = torch.tensor([.5, .75, 1.5])
    torch.testing.assert_close(editor(m, pairs, a), editor(m, pairs.flip(-1), a))
    torch.testing.assert_close(editor(m, pairs, torch.ones(3)), m, rtol=0, atol=0)
    assert editor(m, pairs, a).shape == m.shape

def test_direct_effect_shapes_identity():
    p, f = inputs(); m = torch.randn(3, 96); pairs = torch.tensor([[0, 1], [2, 4], [1, 5]])
    model = DirectEffect()
    assert model(m, p, f, pairs, torch.tensor([.5, .75, 1.5])).shape == (3, 12, 6, 6, 2)
    assert torch.count_nonzero(model(m, p, f, pairs, torch.ones(3))) == 0


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(fn) for name, fn in globals().items()
                              if name.startswith('test_') and callable(fn))
