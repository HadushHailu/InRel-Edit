"""Seal the complete experiment before creating final physical worlds."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from train import ROOT, load, load_models, save_json, sha
from data import make_split, targets_for_edits
from evaluate import evaluate_models, summarize

SEEDS = [0,1,2]
SEEN = [.5,.75,1.25,1.5]
UNSEEN = [.625,.875,1.125,1.375]


def verify_seal():
    seal=json.loads((ROOT/'results'/'seal.json').read_text())
    for relative,expected in seal['sha256'].items():
        if sha(ROOT/relative)!=expected:
            raise AssertionError(f'Sealed input changed: {relative}')
    return seal


def seal():
    path=ROOT/'results'/'seal.json'
    if path.exists():
        verify_seal(); print('Existing seal verified',flush=True); return
    if any((ROOT/'data'/f'test_{split}.npz').exists() for split in ('iid','topology')):
        raise AssertionError('Final worlds already exist before freeze')
    for seed in SEEDS:
        folder=ROOT/'results'/f'seed_{seed}'
        for name,steps in [('factual',40000),('editor_short',3000),('editor_long',12000),('direct_long',12000)]:
            entries=json.loads((folder/f'{name}_log.json').read_text())
            if entries[-1]['step']!=steps: raise AssertionError(f'{seed} {name} incomplete')
        for budget in ('short','long'):
            import torch
            for kind in (['editor','direct'] if budget=='long' else ['editor']):
                ck=torch.load(folder/f'{kind}_{budget}.pt',weights_only=True)
                if ck['factual_sha256']!=sha(folder/f'factual_{budget}.pt'):
                    raise AssertionError('Factual checkpoint/editor mismatch')
    timestamp=datetime.now(timezone.utc).isoformat()
    protocol=json.loads((ROOT/'protocol.json').read_text())
    protocol['status']='Frozen after all training and before final test world generation. See results/seal.json.'
    protocol['frozen_at_utc']=timestamp
    save_json(ROOT/'protocol.json',protocol)
    paths=list((ROOT/'src').glob('*.py'))+list((ROOT/'tests').glob('*.py'))
    paths += [ROOT/'protocol.json',ROOT/'run_python.sh',ROOT/'requirements.txt',
              ROOT/'data'/'train.npz',ROOT/'data'/'validation.npz']
    for seed in SEEDS:
        paths+=list((ROOT/'results'/f'seed_{seed}').glob('*.pt'))
        paths+=list((ROOT/'results'/f'seed_{seed}').glob('*_log.json'))
    save_json(path,{'timestamp_utc':timestamp,
        'status':'All training and evaluation choices frozen before final world generation',
        'sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)}})
    print(f'Sealed {len(paths)} files',flush=True)


def prepare_final():
    verify_seal(); manifest={}
    for name,seed,heldout in [('iid',39103,False),('topology',39104,True)]:
        path=ROOT/'data'/f'test_{name}.npz'
        if not path.exists(): np.savez_compressed(path,**make_split(384,seed,heldout_topology=heldout))
        manifest[name]={'seed':seed,'worlds':384,'sha256':sha(path),'heldout_topology':heldout}
    target=ROOT/'results'/'test_manifest.json'
    if target.exists():
        previous=json.loads(target.read_text())
        if previous!=manifest: raise AssertionError('Final data changed')
    else: save_json(target,manifest)


def verify_final_data():
    manifest=json.loads((ROOT/'results'/'test_manifest.json').read_text())
    for name,entry in manifest.items():
        if sha(ROOT/'data'/f'test_{name}.npz')!=entry['sha256']:
            raise AssertionError(f'Final data changed: {name}')


def conditions(raw, strengths):
    """Each of two selected real edges receives every requested factor."""
    pairs=np.repeat(raw['pairs'],len(strengths),axis=1)
    alphas=np.broadcast_to(np.tile(strengths,2),(len(pairs),2*len(strengths))).copy().astype(np.float32)
    targets=targets_for_edits(raw,pairs,alphas)
    return {**raw,'pairs':pairs,'alphas':alphas,'y':np.concatenate([raw['y'][:,:1],targets],axis=1)}


def comparisons(metrics):
    values={'factual_full_vs_shuffled':('factual_full_mse','factual_shuffled_mse')}
    for factor in ('075','050'):
        for scope in ('all','remote_distant','isolated'):
            for measure in ('effect','endpoint'):
                num=f'repeat_{factor}_sequential_{measure}_{scope}_mse'
                for mode in ('no_edit','product','single','direct_product'):
                    den=f'repeat_{factor}_{mode}_{measure}_{scope}_mse'
                    if num in metrics and den in metrics:
                        values[f'repeat_{factor}_sequential_vs_{mode}_{measure}_{scope}']=(num,den)
    for measure in ('effect','endpoint'):
        for mode in ('no_edit','best_single'):
            num=f'distinct_forward_{measure}_all_mse'; den=f'distinct_{mode}_{measure}_all_mse'
            if num in metrics and den in metrics: values[f'distinct_forward_vs_{mode}_{measure}_all']=(num,den)
    return values


def evaluate_final():
    verify_seal(); prepare_final()
    for split in ('iid','topology'):
        original=load(f'test_{split}')
        for strength_name,strengths in [('seen',SEEN),('unseen',UNSEEN)]:
            raw=conditions(original,strengths); cache={}
            for budget in (('long','short') if strength_name=='seen' else ('long',)):
                label=f'{split}_{strength_name}_{budget}'
                all_metrics=[]; diagnostics=[]
                for seed in SEEDS:
                    enc,dec,editor=load_models(seed,budget,'editor')
                    direct=load_models(seed,budget,'direct')[2] if budget=='long' else None
                    metrics,diag=evaluate_models(raw,enc,dec,editor,direct_model=direct,
                        target_cache=cache,include_composition=True,batch_size=32)
                    all_metrics.append(metrics); diagnostics.append(diag)
                    print(json.dumps({'stage':'evaluate','condition':label,'seed':seed,
                        'factual_rmse':float(np.sqrt(metrics['factual_full_mse'].mean())),
                        'effect_rmse':float(np.sqrt(metrics['single_correct_effect_all_mse'].mean()))}),flush=True)
                stacked={k:np.stack([v[k] for v in all_metrics]) for k in all_metrics[0]}
                output=summarize(stacked,raw['world_id'],SEEDS,comparisons=comparisons(stacked))
                output.update(split=split,strengths=strengths,budget=budget,
                    protocol_sha256=sha(ROOT/'protocol.json'),seal_sha256=sha(ROOT/'results'/'seal.json'))
                save_json(ROOT/'results'/f'evaluation_{label}.json',output)
                np.savez_compressed(ROOT/'results'/f'world_metrics_{label}.npz',world_id=raw['world_id'],**stacked)
                np.savez_compressed(ROOT/'results'/f'examples_{label}.npz',**diagnostics[0])
    compare_budgets(); verify_seal(); verify_final_data()


def compare_budgets():
    outputs={}
    for split in ('iid','topology'):
        long=dict(np.load(ROOT/'results'/f'world_metrics_{split}_seen_long.npz',allow_pickle=False))
        short=dict(np.load(ROOT/'results'/f'world_metrics_{split}_seen_short.npz',allow_pickle=False))
        if not np.array_equal(long['world_id'],short['world_id']): raise AssertionError('Unpaired budget comparison')
        keys=['factual_full_mse','single_correct_endpoint_all_mse','single_correct_effect_all_mse',
              'single_correct_effect_remote_distant_mse','single_correct_leakage_isolated_mse']
        combined={f'{budget}_{k}':data[k] for budget,data in [('long',long),('short',short)] for k in keys}
        pairs={f'long_vs_short_{k}':(f'long_{k}',f'short_{k}') for k in keys}
        outputs[split]=summarize(combined,long['world_id'],SEEDS,comparisons=pairs)
    save_json(ROOT/'results'/'budget_comparison.json',outputs)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['seal','evaluate','verify']);a=p.parse_args()
    if a.stage=='seal':seal()
    elif a.stage=='verify':
        verify_seal()
        if (ROOT/'results'/'test_manifest.json').exists(): verify_final_data()
        print('Seal and available final data verified')
    else:evaluate_final()
