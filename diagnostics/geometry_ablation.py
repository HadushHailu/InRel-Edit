"""Exploratory post-freeze audit: scramble query geometry, retain force recipient.
This diagnostic was added after the prospective final scores were inspected.
It changes no training, checkpoint, or primary outcome.
"""
import sys,json
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from train import load,tensors,memories,save_json
from models import HistoryEncoder,ResponseDecoder,ResidualEditor
from seal import verify
verify()
all_results={}
for split in ['test','test_ood']:
 raw=load(split);t=tensors(raw);scores={k:[] for k in ['correct_endpoint','wrong_geometry_endpoint','correct_effect','wrong_geometry_effect']}
 for seed in [0,1,2]:
  c=torch.load(ROOT/f'results/seed_{seed}/factual.pt',weights_only=True);ec=torch.load(ROOT/f'results/seed_{seed}/learned.pt',weights_only=True)
  enc=HistoryEncoder();dec=ResponseDecoder();edit=ResidualEditor();enc.load_state_dict(c['encoder']);dec.load_state_dict(c['decoder']);edit.load_state_dict(ec['editor']);enc.eval();dec.eval();edit.eval()
  with torch.no_grad():
   mem=memories(enc,t)[:,0];q=t['q'][:,0];f=t['force'][:,0];wrong_q=q.roll(1,1)
   base=dec(mem,q,f);wrong_base=dec(mem,wrong_q,f)
   cond=[]
   for edge in range(2):
    mask=torch.from_numpy(np.eye(4,dtype=np.float32)[raw['edges'][:,edge]].sum(1));em=edit(mem,mask);pred=dec(em,q,f);wrong=dec(em,wrong_q,f);target=torch.from_numpy(raw['y_true'][:,edge+1]);dy=target-torch.from_numpy(raw['y_true'][:,0])
    cond.append([((pred-target)**2).flatten(1).mean(1),((wrong-target)**2).flatten(1).mean(1),((pred-base-dy)**2).flatten(1).mean(1),((wrong-wrong_base-dy)**2).flatten(1).mean(1)])
   for i,key in enumerate(scores): scores[key].append(torch.stack([v[i] for v in cond]).mean(0).numpy())
 arrays={k:np.stack(v) for k,v in scores.items()};np.savez_compressed(ROOT/f'results/exploratory_geometry_{split}.npz',**arrays)
 rng=np.random.default_rng(88711);ix=rng.integers(0,len(q),(2000,len(q)));report={}
 for key,v in arrays.items():
  w=v.mean(0);b=np.sqrt(w[ix].mean(1));report[key]={'rmse_px':float(np.sqrt(w.mean())),'ci95_px':np.quantile(b,[.025,.975]).tolist(),'per_seed_rmse_px':np.sqrt(v.mean(1)).tolist()}
 all_results[split]=report
all_results['scope']='Exploratory after final evaluation. Geometry is permuted among a world\'s query trials; force recipient and vector are retained. No training changes. World-bootstrap CIs conditional on fits.'
save_json(ROOT/'results/exploratory_geometry.json',all_results);verify();print(json.dumps(all_results,indent=2))
