import sys
import unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train import tensors, target_states
from data import make_split

class TrainingContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.raw=make_split(3,81341)

    def test_pixel_inputs_suffice_and_history_units_are_preserved(self):
        keys=['h_before','h_after','h_command','q_before','q_command','y_visual']
        visible={k:self.raw[k] for k in keys}
        expected=tensors(self.raw); actual=tensors(visible)
        for key in expected: self.assertTrue(torch.equal(expected[key],actual[key]))
        self.assertTrue(torch.equal(actual['disp'],torch.from_numpy(self.raw['h_after'])))

    def test_supervision_selects_only_matching_halved_branch(self):
        labels=target_states(np.array([[[0,1],[1,2]],[[0,3],[1,3]]]))
        self.assertTrue(torch.equal(labels,torch.tensor([[1,0,0,2,0,0],[0,0,1,0,2,0]])))

if __name__=='__main__': unittest.main()
