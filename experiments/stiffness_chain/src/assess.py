"""Apply the predeclared criteria to saved final-world summaries."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SINGLE_KEYS=[
    'learned_vs_no_edit_endpoint_all',
    'learned_vs_no_edit_effect_all',
    'learned_vs_wrong_actual_pair_endpoint_all',
    'learned_vs_reset_endpoint_all',
    'factual_full_vs_shuffled_intact',
]

def evaluate_criteria(summaries):
    if set(summaries) != {'test','test_ood'}:
        raise ValueError('Both final splits, test and test_ood, are required.')
    criteria={}
    for claim,keys,threshold,inclusive in [
        ('single_edit',SINGLE_KEYS,1.,False),
        ('two_hop_propagation',['learned_vs_no_edit_effect_two_hop'],1.,False),
        ('independent_body_preservation',['learned_vs_no_edit_endpoint_isolated'],1.10,True),
    ]:
        checks=[]
        for split,summary in summaries.items():
            for key in keys:
                ratio=summary['ratios'][key]
                interval=ratio['ci95']
                upper=interval[1] if interval is not None else None
                checks.append({'split':split,'ratio_name':key,'ratio':ratio['ratio'],
                               'ci95':ratio['ci95'],'upper_limit':threshold,
                               'status':ratio.get('status','defined'),
                               'passes':False if upper is None else bool(upper<=threshold if inclusive else upper<threshold)})
        criteria[claim]={'passes':all(check['passes'] for check in checks),'checks':checks}
    return {'criteria':criteria,'all_three_claims_pass':all(x['passes'] for x in criteria.values()),
            'scope':'Predeclared tests in this simulation only; conditional world-bootstrap intervals. No inference of unique latent causal factors or real-world transfer.'}

def main():
    from seal import verify
    verify()
    summaries={split:json.loads((ROOT/'results'/f'evaluation_{split}.json').read_text())
               for split in ['test','test_ood']}
    result=evaluate_criteria(summaries)
    (ROOT/'results'/'decision.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:value['passes'] for key,value in result['criteria'].items()}))

if __name__=='__main__':main()
