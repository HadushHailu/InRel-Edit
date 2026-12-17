"""Fail closed when required final evidence is missing or undefined."""
import copy
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from assess import evaluate_criteria, SINGLE_KEYS

class DecisionTests(unittest.TestCase):
    def fixture(self):
        keys=SINGLE_KEYS+['learned_vs_no_edit_effect_two_hop','learned_vs_no_edit_endpoint_isolated']
        one={'ratios':{key:{'ratio':.8,'ci95':[.7,.9],'status':'defined'} for key in keys}}
        return {'test':copy.deepcopy(one),'test_ood':copy.deepcopy(one)}

    def test_both_splits_are_required(self):
        for summaries in ({},{'test':self.fixture()['test']}):
            with self.assertRaises(ValueError):evaluate_criteria(summaries)

    def test_undefined_interval_is_not_success(self):
        summaries=self.fixture()
        summaries['test_ood']['ratios']['learned_vs_no_edit_effect_two_hop']={
            'ratio':None,'ci95':None,'status':'undefined'}
        result=evaluate_criteria(summaries)
        self.assertFalse(result['all_three_claims_pass'])
        self.assertFalse(result['criteria']['two_hop_propagation']['passes'])

    def test_equality_cannot_claim_improvement_but_preservation_allows_margin(self):
        summaries=self.fixture()
        summaries['test']['ratios']['learned_vs_no_edit_effect_two_hop']['ci95'][1]=1.
        summaries['test']['ratios']['learned_vs_no_edit_endpoint_isolated']['ci95'][1]=1.10
        result=evaluate_criteria(summaries)
        self.assertFalse(result['criteria']['two_hop_propagation']['passes'])
        self.assertTrue(result['criteria']['independent_body_preservation']['passes'])

if __name__=='__main__':unittest.main()
