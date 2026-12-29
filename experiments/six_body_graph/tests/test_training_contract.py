"""Tests cover scientific contracts, not optimizer implementation details."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import unittest
import numpy as np
import torch
from models import HistoryEncoder, ResponseDecoder, LatentEditor
from train import tensors, absent_pairs
from data import make_split, ALL_PAIRS


class Contracts(unittest.TestCase):
    def test_only_observations_are_packed_for_models(self):
        raw=make_split(2,39091)
        selected=tensors(raw)
        self.assertEqual(set(selected), {'h_pos','h_force','h_y','q_pos','q_force','y'})
        changed={**raw,'mass':raw['mass']*2,'edge_weights':raw['edge_weights']*3}
        for key,value in tensors(changed).items():
            torch.testing.assert_close(value,selected[key],rtol=0,atol=0)

    def test_effect_loss_has_zero_error_target_despite_factual_bias(self):
        base=torch.tensor([3.]); actual_base=torch.tensor([2.]); actual_changed=torch.tensor([1.])
        edited_prediction=torch.tensor([2.])
        self.assertEqual(((edited_prediction-base)-(actual_changed-actual_base)).square().item(),0.)
        self.assertNotEqual((edited_prediction-actual_changed).square().item(),0.)

    def test_frozen_decoder_can_train_editor_without_updating_physics_predictor(self):
        torch.manual_seed(0); raw=make_split(2,39092); t=tensors(raw)
        enc=HistoryEncoder(); dec=ResponseDecoder(); editor=LatentEditor()
        for module in (enc,dec):
            for parameter in module.parameters(): parameter.requires_grad_(False)
        before={key:value.clone() for key,value in dec.state_dict().items()}
        memory=enc(t['h_pos'],t['h_force'],t['h_y'][:,0])
        pair=torch.from_numpy(raw['pairs'][:,0]); alpha=torch.from_numpy(raw['alphas'][:,0])
        base=dec(memory,t['q_pos'],t['q_force'])
        pred=dec(editor(memory,pair,alpha),t['q_pos'],t['q_force'])
        loss=((pred-base)-(t['y'][:,1]-t['y'][:,0])).square().mean()
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in editor.parameters()))
        self.assertTrue(all(p.grad is None for p in dec.parameters()))
        for key,value in dec.state_dict().items(): torch.testing.assert_close(value,before[key],rtol=0,atol=0)

    def test_absent_pair_sampling_is_really_absent(self):
        raw=make_split(8,39093)
        for weights,pairs in zip(raw['edge_weights'],absent_pairs(raw)):
            for pair in pairs:
                index=np.flatnonzero(np.all(ALL_PAIRS==pair,axis=1))[0]
                self.assertEqual(weights[index],0.)


if __name__=='__main__': unittest.main()
