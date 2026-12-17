"""Seal the recipe before final-world generation; verify the seal on evaluation."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
import torch
from data import make_split
ROOT=Path(__file__).resolve().parents[1]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def freeze():
    path=ROOT/'results'/'seal.json'
    if path.exists(): raise RuntimeError('Existing seal: preserve it; do not overwrite after final evaluation.')
    protocol=json.loads((ROOT/'protocol.json').read_text())
    for seed in protocol['training_recipe']['seeds']:
        d=ROOT/'results'/f'seed_{seed}'
        for kind in ['learned','reset']:
            ck=torch.load(d/f'{kind}.pt',weights_only=True)
            assert ck['factual_sha256']==sha(d/'factual.pt')
    protocol['status']='Frozen before final test generation. Validation-only development complete.'
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    paths=[ROOT/'protocol.json',ROOT/'Makefile',ROOT/'run_python.sh',ROOT/'requirements.txt',*sorted((ROOT/'src').glob('*.py')),*sorted((ROOT/'tests').glob('*.py')),*sorted((ROOT/'results').glob('seed_*/*.pt')),ROOT/'data/train.npz',ROOT/'data/validation.npz']
    manifest={'timestamp_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths},'test_existed_at_seal':any((ROOT/'data'/f'{n}.npz').exists() for n in ['test','test_ood'])}
    assert not manifest['test_existed_at_seal']
    path.write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({'sealed':len(paths),'timestamp':manifest['timestamp_utc']}),flush=True)

def verify():
    seal=json.loads((ROOT/'results/seal.json').read_text())
    for p,expected in seal['sha256'].items(): assert sha(ROOT/p)==expected, f'Sealed artifact changed: {p}'
    return seal

def generate():
    verify();cfg=json.loads((ROOT/'protocol.json').read_text())['data'];splits={}
    for name,layout in [('test','iid'),('test_ood','ood')]:
        path=ROOT/'data'/f'{name}.npz'
        if path.exists(): raise RuntimeError('Final data already exists; do not regenerate silently.')
        splits[name]=make_split(cfg['test_worlds'],cfg['test_seed'],layout)
        np.savez_compressed(path,**splits[name]);print(json.dumps({'generated':name,'worlds':cfg['test_worlds']}),flush=True)
    for key in ['world_id','mass','damping','anchor_stiffness','coupling','edges','h_before','h_after','h_command']:
        assert np.array_equal(splits['test'][key],splits['test_ood'][key]),key
    assert not np.array_equal(splits['test']['q_before'],splits['test_ood']['q_before'])
    metadata={'same_world_paired_ood':True,'sha256':{n:sha(ROOT/'data'/f'{n}.npz') for n in splits}}
    (ROOT/'results/test_manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    verify()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','generate','verify']);a=p.parse_args()
    if a.action=='freeze':freeze()
    elif a.action=='generate':generate()
    else:verify();print('Seal verified')
