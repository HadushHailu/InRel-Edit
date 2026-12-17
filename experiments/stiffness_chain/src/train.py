"""Validation-only development and frozen-decoder latent-edit training."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from models import HistoryEncoder, ResponseDecoder, ResidualEditor, MeanMemoryEditor, body_forces_from_commands

ROOT=Path(__file__).resolve().parents[1]
PAIRS=np.array([(i,j) for i in range(4) for j in range(i+1,4)])
PAIR_MASKS=torch.from_numpy(np.eye(4,dtype=np.float32)[PAIRS].sum(1))
torch.set_num_threads(2)


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,indent=2)+'\n')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name): return dict(np.load(ROOT/'data'/f'{name}.npz',allow_pickle=False))


def tensors(raw):
    """Only measured pixels and recorded action commands enter the models."""
    before=torch.from_numpy(raw['h_before']).float()
    # data.py stores completed history responses as pixel displacements.
    disp=torch.from_numpy(raw['h_after']).float()
    command=torch.from_numpy(raw['h_command']).float()
    q=torch.from_numpy(raw['q_before']).float()
    qcommand=torch.from_numpy(raw['q_command']).float()
    forces=body_forces_from_commands(q,qcommand)
    return {'before':before,'command':command,'disp':disp,'q':q,'force':forces,
            'y':torch.from_numpy(raw['y_visual']).float()}


def flat(t): return {k:v.flatten(0,1) for k,v in t.items()}


def encode(enc,t): return enc.from_observations(t['before'],t['command'],t['disp'])


@torch.no_grad()
def memories(enc,t,batch=128):
    f=flat(t)
    m=torch.cat([encode(enc,{k:v[i:i+batch] for k,v in f.items()}) for i in range(0,len(f['y']),batch)])
    return m.reshape(*t['y'].shape[:2],-1)


@torch.no_grad()
def factual_validation(enc,dec,t):
    f=flat(t); total=0.;count=0
    for i in range(0,len(f['y']),128):
        b={k:v[i:i+128] for k,v in f.items()}
        p=dec(encode(enc,b),b['q'],b['force'])
        total+=(p-b['y']).square().sum().item();count+=p.numel()
    return total/count


def factual(seed,steps=12000,batch=64):
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    train=tensors(load('train')); val=tensors(load('validation')); tr=flat(train)
    enc=HistoryEncoder(); dec=ResponseDecoder()
    opt=torch.optim.AdamW(list(enc.parameters())+list(dec.parameters()),lr=0.0015,weight_decay=1e-5)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=0.00015)
    out=ROOT/'results'/f'seed_{seed}';out.mkdir(parents=True,exist_ok=True)
    best=float('inf');logs=[];start=time.time()
    for step in range(1,steps+1):
        enc.train();dec.train()
        idx=rng.integers(len(tr['y']),size=batch); b={k:v[idx] for k,v in tr.items()}
        pred=dec(encode(enc,b),b['q'],b['force'])
        loss=(pred-b['y']).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters())+list(dec.parameters()),5)
        opt.step();scheduler.step()
        if step==1 or step%200==0 or step==steps:
            enc.eval();dec.eval();mse=factual_validation(enc,dec,val)
            rec={'stage':'factual','seed':seed,'step':step,'train_mse':loss.item(),'val_mse':mse,'seconds':time.time()-start}
            logs.append(rec);print(json.dumps(rec),flush=True)
            if mse<best:
                best=mse;torch.save({'encoder':enc.state_dict(),'decoder':dec.state_dict(),'seed':seed,'step':step,'validation_mse':mse},out/'factual.pt')
            save_json(out/'factual_log.json',logs)
    ck=torch.load(out/'factual.pt',weights_only=True);enc.load_state_dict(ck['encoder']);dec.load_state_dict(ck['decoder']);enc.eval();dec.eval()
    vm=memories(enc,val)
    with torch.no_grad():
        q=val['q'][:,0];f=val['force'][:,0];y=val['y'][:,0]
        actual=dec(vm[:,0],q,f)
        shuffled=dec(vm.roll(1,0)[:,0],q,f)
        avg=dec(vm[:,0].mean(0).expand_as(vm[:,0]),q,f)
        diag={'intact_full_rmse':(actual-y).square().mean().sqrt().item(),'intact_shuffled_rmse':(shuffled-y).square().mean().sqrt().item(),'intact_mean_rmse':(avg-y).square().mean().sqrt().item(),'zero_rmse':y.square().mean().sqrt().item()}
    save_json(out/'factual_validation_diagnostic.json',diag);print(json.dumps({'seed':seed,**diag}),flush=True)


def target_states(edges):
    """Simulator branch labels select paired supervision only, never network inputs."""
    states=np.zeros((len(edges),6),dtype=np.int64)
    for p,pair in enumerate(PAIRS):
        for e in range(2): states[:,p][np.all(np.sort(edges[:,e],axis=-1)==pair,axis=-1)]=e+1
    return torch.from_numpy(states)


def select_balanced(rng,states,worlds):
    result=[]
    for w in worlds:
        active=states[w].numpy()>0
        choices=np.flatnonzero(active if rng.random()<.5 else ~active)
        result.append(rng.choice(choices))
    return np.array(result)


@torch.no_grad()
def editor_validation(editor,dec,m,t,states):
    total=0.;count=0.
    for i in range(0,len(m),64):
        ix=torch.arange(i,min(i+64,len(m))); mem=m[ix,0];q=t['q'][ix,0];f=t['force'][ix,0]
        base=dec(mem,q,f); y0=t['y'][ix,0]
        for p in range(6):
            st=states[ix,p];yp=t['y'][ix,st]
            pred=dec(editor(mem,PAIR_MASKS[p].expand(len(ix),-1)),q,f)
            losses=((pred-yp).square()+(pred-base-(yp-y0)).square()).flatten(1).mean(1)
            weights=torch.where(st>0,0.25,0.125)
            total+=(losses*weights).sum().item(); count+=weights.sum().item()
    return total/count


def edit(seed,steps=2500,batch=64,kind='learned'):
    torch.manual_seed(seed+3000+(kind=='reset'));rng=np.random.default_rng(seed+3000)
    rt=load('train');rv=load('validation');tr=tensors(rt);val=tensors(rv)
    ts=target_states(rt['edges']);vs=target_states(rv['edges'])
    out=ROOT/'results'/f'seed_{seed}'; factual_sha=sha(out/'factual.pt'); ck=torch.load(out/'factual.pt',weights_only=True)
    enc=HistoryEncoder();dec=ResponseDecoder();enc.load_state_dict(ck['encoder']);dec.load_state_dict(ck['decoder']);enc.eval();dec.eval()
    for module in (enc,dec):
        for param in module.parameters(): param.requires_grad_(False)
    tm=memories(enc,tr);vm=memories(enc,val)
    editor=ResidualEditor() if kind=='learned' else MeanMemoryEditor(tm[:,0].mean(0))
    opt=torch.optim.AdamW(editor.parameters(),lr=.001,weight_decay=1e-5)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    best=float('inf');logs=[];start=time.time()
    for step in range(1,steps+1):
        editor.train();ix=rng.integers(len(tm),size=batch);ps=select_balanced(rng,ts,ix);st=ts[ix,ps]
        mem=tm[ix,0];q=tr['q'][ix,0];f=tr['force'][ix,0];yp=tr['y'][ix,st];y0=tr['y'][ix,0]
        with torch.no_grad(): base=dec(mem,q,f)
        pred=dec(editor(mem,PAIR_MASKS[ps]),q,f)
        endpoint=(pred-yp).square().mean(); effect=(pred-base-(yp-y0)).square().mean();loss=endpoint+effect
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(editor.parameters(),5);opt.step();schedule.step()
        if step==1 or step%200==0 or step==steps:
            editor.eval();vl=editor_validation(editor,dec,vm,val,vs)
            rec={'stage':kind,'seed':seed,'step':step,'endpoint_mse':endpoint.item(),'effect_mse':effect.item(),'val_loss':vl,'seconds':time.time()-start};logs.append(rec);print(json.dumps(rec),flush=True)
            if vl<best:
                best=vl;torch.save({'editor':editor.state_dict(),'seed':seed,'kind':kind,'step':step,'validation_loss':vl,'mean_memory':tm[:,0].mean(0),'factual_sha256':factual_sha},out/f'{kind}.pt')
            save_json(out/f'{kind}_log.json',logs)
    assert sha(out/'factual.pt')==factual_sha, 'Factual checkpoint changed during editor training'
    assert all(p.grad is None for p in dec.parameters())
    assert all(torch.equal(dec.state_dict()[k],v) for k,v in ck['decoder'].items())


def prepare():
    from data import make_split
    (ROOT/'data').mkdir(parents=True,exist_ok=True)
    (ROOT/'results').mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ROOT/'protocol.json').read_text())['data']
    for name,n,seed in [('train',cfg['train_worlds'],cfg['train_seed']),('validation',cfg['validation_worlds'],cfg['validation_seed'])]:
        p=ROOT/'data'/f'{name}.npz'
        if p.exists(): print(f'Keeping existing {p}',flush=True);continue
        start=time.time();d=make_split(n,seed,layout='iid');np.savez_compressed(p,**d)
        print(json.dumps({'stage':'prepare','split':name,'seconds':time.time()-start,'keys':list(d)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','factual','learned','reset']);p.add_argument('--seed',type=int,default=0);p.add_argument('--steps',type=int);p.add_argument('--batch',type=int,default=64);a=p.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='factual':factual(a.seed,a.steps or 12000,a.batch)
    else:edit(a.seed,a.steps or 2500,a.batch,a.stage)
