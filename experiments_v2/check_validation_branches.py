"""Pre-test branch checks on the development validation period only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from models import apply_outage
from inference import make_model
from training import tensors
B=Path(__file__).resolve().parent
assert (B/'results/FINAL_TRAINING_COMPLETE.json').exists()
d0=dict(np.load(B/'data/development_paired.npz'))
idx=np.flatnonzero(d0['split']==1)
d={k:v[idx] for k,v in d0.items()}
mask=np.load(B/'data/model_mask.npy')
torch.set_num_threads(4)
rows=[]
for kind in ['regional_tcn','cnn_tcn_concat','proposed','staged_attention']:
 for seed in [42,43,44]:
  ck=torch.load(B/'checkpoints'/f'{kind}_{seed}.pt',map_location='cpu',weights_only=True)
  n=ck['normalization'];m=make_model(kind);m.load_state_dict(ck['state_dict']);m.eval();base={}
  for condition in ['original','zero_rain','reverse_time','spatial_mean']:
   mod=dict(d);raw=d['rain'].copy()
   if condition=='zero_rain':raw[:]=0
   elif condition=='reverse_time':raw=raw[:,::-1].copy()
   elif condition=='spatial_mean':
    mean=(raw*mask[None,None,None]).sum((-1,-2),keepdims=True)/mask.sum()
    raw=np.broadcast_to(mean,raw.shape).copy()
   mod['rain']=raw;g,r,c,_=tensors(mod,n,'cpu')
   with torch.inference_mode():
    for gap in [0,4]:
     gg=apply_outage(g,torch.full((len(g),),gap))
     pred=torch.cat([m(gg[a:a+128],r[a:a+128],c[a:a+128]) for a in range(0,len(g),128)]).numpy()*n['std']+n['mean']
     if condition=='original':base[gap]=pred
     rows.append(dict(model=kind,seed=seed,condition=condition,gap_hours=gap*6,MAE_cm=float(abs(pred-d['target']).mean()*100),prediction_change_cm=float(abs(pred-base[gap]).mean()*100)))
pd.DataFrame(rows).to_csv(B/'results/validation_branch_checks.csv',index=False)
print(pd.DataFrame(rows).groupby(['model','gap_hours','condition'])[['MAE_cm','prediction_change_cm']].mean().round(4).to_string())
