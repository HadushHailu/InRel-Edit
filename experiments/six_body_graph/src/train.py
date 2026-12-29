"""CPU training, validation selection, and reproducible short/long checkpoints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from models import HistoryEncoder, ResponseDecoder, LatentEditor, DirectEffect

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(int(os.environ.get('INREL_THREADS', 2)))


def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load(name):
    return dict(np.load(ROOT/'data'/f'{name}.npz', allow_pickle=False))


def tensors(raw):
    return {k: torch.from_numpy(np.asarray(raw[k])).to(dtype=torch.float32)
            for k in ('h_pos', 'h_force', 'h_y', 'q_pos', 'q_force', 'y')}


@torch.no_grad()
def encode_all(enc, t, batch=128):
    outputs = []
    for start in range(0, len(t['y']), batch):
        end = min(start+batch, len(t['y']))
        outputs.append(torch.stack([enc(t['h_pos'][start:end], t['h_force'][start:end],
                                       t['h_y'][start:end,s]) for s in range(t['h_y'].shape[1])],1))
    return torch.cat(outputs)


@torch.no_grad()
def factual_validation(enc, dec, t):
    enc.eval(); dec.eval(); total = 0.; count = 0
    for start in range(0, len(t['y']), 128):
        stop = start+128
        for state in range(t['y'].shape[1]):
            memory = enc(t['h_pos'][start:stop], t['h_force'][start:stop], t['h_y'][start:stop,state])
            prediction = dec(memory, t['q_pos'][start:stop], t['q_force'][start:stop])
            total += (prediction-t['y'][start:stop,state]).square().sum().item()
            count += prediction.numel()
    return total/count


def factual(seed, steps=40000, batch=64):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    tr = tensors(load('train')); val = tensors(load('validation'))
    enc = HistoryEncoder(); dec = ResponseDecoder()
    params = list(enc.parameters())+list(dec.parameters())
    opt = torch.optim.AdamW(params, lr=.001, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0001)
    out = ROOT/'results'/f'seed_{seed}'; out.mkdir(parents=True, exist_ok=True)
    best = {'short':float('inf'), 'long':float('inf')}; logs=[]; start=time.time()
    for step in range(1,steps+1):
        enc.train(); dec.train()
        ix = rng.integers(len(tr['y']), size=batch); state=rng.integers(3,size=batch)
        memory = enc(tr['h_pos'][ix], tr['h_force'][ix], tr['h_y'][ix,state])
        pred = dec(memory, tr['q_pos'][ix], tr['q_force'][ix])
        loss = (pred-tr['y'][ix,state]).square().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params,5)
        opt.step(); schedule.step()
        if step==1 or step%1000==0 or step==steps:
            mse = factual_validation(enc,dec,val)
            rec={'stage':'factual','seed':seed,'step':step,'train_mse':loss.item(),
                 'validation_mse':mse,'seconds':time.time()-start}
            logs.append(rec); print(json.dumps(rec),flush=True)
            for budget in ('short','long'):
                if (budget=='short' and step>10000) or mse>=best[budget]: continue
                best[budget]=mse
                torch.save({'encoder':enc.state_dict(),'decoder':dec.state_dict(),'seed':seed,
                            'step':step,'validation_mse':mse,'budget':budget},out/f'factual_{budget}.pt')
            save_json(out/'factual_log.json',logs)
    save_json(out/'parameter_counts.json',{'encoder':sum(p.numel() for p in enc.parameters()),
        'decoder':sum(p.numel() for p in dec.parameters()),
        'editor':sum(p.numel() for p in LatentEditor().parameters()),
        'direct':sum(p.numel() for p in DirectEffect().parameters())})


def load_models(seed, budget='long', kind='editor'):
    out=ROOT/'results'/f'seed_{seed}'
    enc=HistoryEncoder(); dec=ResponseDecoder()
    ck=torch.load(out/f'factual_{budget}.pt',weights_only=True)
    enc.load_state_dict(ck['encoder']); dec.load_state_dict(ck['decoder'])
    model=LatentEditor() if kind=='editor' else DirectEffect()
    path=out/f'{kind}_{budget}.pt'
    if path.exists(): model.load_state_dict(torch.load(path,weights_only=True)['model'])
    enc.eval(); dec.eval(); model.eval()
    return enc,dec,model


def absent_pairs(raw):
    from data import ALL_PAIRS
    values=[]
    for weights in raw['edge_weights']:
        values.append(np.asarray(ALL_PAIRS)[weights==0])
    return values


@torch.no_grad()
def edit_validation(model,dec,m,t,pairs,alphas,absent,kind):
    total=0.; count=0.
    for start in range(0,len(m),64):
        stop=start+64; memory=m[start:stop,0]; q=t['q_pos'][start:stop]; f=t['q_force'][start:stop]
        base=dec(memory,q,f)
        for condition in range(3):
            if condition<2:
                p=pairs[start:stop,condition]; a=alphas[start:stop,condition]
                target=t['y'][start:stop,condition+1]-t['y'][start:stop,0]; weight=.375
            else:
                p=torch.from_numpy(np.stack([x[0] for x in absent[start:stop]])).long()
                a=alphas[start:stop,0]; target=torch.zeros_like(base); weight=.25
            delta = dec(model(memory,p,a),q,f)-base if kind=='editor' else model(memory,q,f,p,a)
            total+=weight*(delta-target).square().sum().item(); count+=weight*delta.numel()
    return total/count


def edit(seed,budget='long',kind='editor',steps=None,batch=64):
    steps = steps or (12000 if budget=='long' else 3000)
    torch.manual_seed(seed+1000); rng=np.random.default_rng(seed+1000)
    raw=load('train'); rv=load('validation'); tr=tensors(raw); val=tensors(rv)
    enc,dec,_=load_models(seed,budget,kind)
    for module in (enc,dec):
        for param in module.parameters(): param.requires_grad_(False)
    model=LatentEditor() if kind=='editor' else DirectEffect()
    tm=encode_all(enc,tr); vm=encode_all(enc,val)
    pairs=torch.from_numpy(raw['pairs']).long(); alphas=torch.from_numpy(raw['alphas']).float()
    vp=torch.from_numpy(rv['pairs']).long(); va=torch.from_numpy(rv['alphas']).float()
    absent=absent_pairs(raw); av=absent_pairs(rv)
    # Cache the frozen baseline to avoid repeated decoder work during training.
    with torch.no_grad():
        baseline=torch.cat([dec(tm[i:i+128,0],tr['q_pos'][i:i+128],tr['q_force'][i:i+128])
                            for i in range(0,len(tm),128)])
    out=ROOT/'results'/f'seed_{seed}'; frozen_sha=sha(out/f'factual_{budget}.pt')
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    best=float('inf'); logs=[]; start=time.time()
    for step in range(1,steps+1):
        model.train(); ix=rng.integers(len(tm),size=batch); condition=rng.integers(2,size=batch)
        p=pairs[ix,condition].clone(); a=alphas[ix,condition].clone()
        target=tr['y'][ix,condition+1]-tr['y'][ix,0]
        noop=rng.random(batch)<.25
        for row in np.flatnonzero(noop):
            choices=absent[ix[row]]; p[row]=torch.from_numpy(choices[rng.integers(len(choices))])
        target[noop]=0
        memory=tm[ix,0]; q=tr['q_pos'][ix]; force=tr['q_force'][ix]
        delta=dec(model(memory,p,a),q,force)-baseline[ix] if kind=='editor' else model(memory,q,force,p,a)
        loss=(delta-target).square().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5)
        opt.step(); schedule.step()
        if step==1 or step%1000==0 or step==steps:
            model.eval(); mse=edit_validation(model,dec,vm,val,vp,va,av,kind)
            rec={'stage':kind,'budget':budget,'seed':seed,'step':step,'train_effect_mse':loss.item(),
                 'validation_effect_mse':mse,'seconds':time.time()-start}
            logs.append(rec); print(json.dumps(rec),flush=True)
            if mse<best:
                best=mse; torch.save({'model':model.state_dict(),'seed':seed,'step':step,
                    'validation_effect_mse':mse,'factual_sha256':frozen_sha,'budget':budget,'kind':kind},out/f'{kind}_{budget}.pt')
            save_json(out/f'{kind}_{budget}_log.json',logs)
    assert sha(out/f'factual_{budget}.pt')==frozen_sha
    assert all(p.grad is None for p in dec.parameters())


def prepare():
    from data import make_split
    (ROOT/'data').mkdir(parents=True,exist_ok=True)
    (ROOT/'results').mkdir(parents=True,exist_ok=True)
    for name,n,seed in [('train',16384,39101),('validation',256,39102)]:
        path=ROOT/'data'/f'{name}.npz'
        if path.exists():
            print(f'Keeping {path}',flush=True); continue
        start=time.time(); raw=make_split(n,seed)
        np.savez_compressed(path,**raw)
        print(json.dumps({'split':name,'worlds':n,'seconds':time.time()-start,'sha256':sha(path)}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['prepare','factual','editor','direct','all'])
    parser.add_argument('--seed',type=int,default=0); parser.add_argument('--steps',type=int)
    parser.add_argument('--budget',choices=['short','long'],default='long'); parser.add_argument('--batch',type=int,default=64)
    a=parser.parse_args()
    if a.stage=='prepare': prepare()
    elif a.stage=='factual': factual(a.seed,a.steps or 40000,a.batch)
    elif a.stage=='all':
        factual(a.seed,40000,a.batch)
        edit(a.seed,'short','editor',3000,a.batch)
        edit(a.seed,'long','editor',12000,a.batch)
        edit(a.seed,'long','direct',12000,a.batch)
    else: edit(a.seed,a.budget,a.stage,a.steps,a.batch)
