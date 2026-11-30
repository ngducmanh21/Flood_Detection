from pathlib import Path
import json,numpy as np,pandas as pd,torch
from models import apply_outage
from inference import make_model
from training import tensors
B=Path(__file__).resolve().parent;R=B/'results';assert (R/'TEST_EVALUATED.json').exists();d=dict(np.load(B/'data/locked_test_paired.npz'));mask=np.load(B/'data/model_mask.npy');torch.set_num_threads(4);results=[]
for kind in ['regional_tcn','cnn_tcn_concat','proposed','staged_attention']:
 for seed in [42,43,44]:
  ck=torch.load(B/'checkpoints'/f'{kind}_{seed}.pt',map_location='cpu',weights_only=True);n=ck['normalization'];m=make_model(kind);m.load_state_dict(ck['state_dict']);m.eval();baseline={}
  for condition in ['original','zero_rain','reverse_time','spatial_mean']:
   modified=dict(d);raw=d['rain'].copy()
   if condition=='zero_rain':raw[:]=0
   elif condition=='reverse_time':raw=raw[:,::-1].copy()
   elif condition=='spatial_mean':
    mean=(raw*mask[None,None,None]).sum((-1,-2),keepdims=True)/mask.sum();raw=np.broadcast_to(mean,raw.shape).copy()
   modified['rain']=raw;g,r,c,_=tensors(modified,n,'cpu')
   with torch.inference_mode():
    for gap in [0,4]:
     gg=apply_outage(g,torch.full((len(g),),gap));pred=torch.cat([m(gg[a:a+128],r[a:a+128],c[a:a+128]) for a in range(0,len(g),128)]).numpy()*n['std']+n['mean']
     if condition=='original':baseline[gap]=pred
     results.append({'model':kind,'seed':seed,'gap_hours':gap*6,'condition':condition,'MAE_cm':float(abs(pred-d['target']).mean()*100),'mean_prediction_change_cm':float(abs(pred-baseline[gap]).mean()*100),'max_prediction_change_cm':float(abs(pred-baseline[gap]).max()*100)})
pd.DataFrame(results).to_csv(R/'rain_sensitivity.csv',index=False)
# Paired circular moving-block bootstrap, after model selection; no training changes.
p=pd.read_csv(R/'test_predictions.csv');p=p[p.gap_hours==0];p['abs_error_cm']=abs(p.predicted_m-p.observed_m)*100;errors=p.groupby(['model','issue_utc']).abs_error_cm.mean().unstack(0).sort_index();rng=np.random.default_rng(41);N=len(errors);L=28;ids=(rng.integers(0,N,size=(2000,int(np.ceil(N/L)),1))+np.arange(L)[None,None,:])%N;ids=ids.reshape(2000,-1)[:,:N];boot=[]
for model in ['ridge_gauge','train_mean','persistence','gauge_tcn','regional_tcn','cnn_tcn_concat','no_gate','proposed','staged_no_rain']:
 diff=errors.staged_attention.to_numpy()-errors[model].to_numpy();sample=diff[ids].mean(1);lo,hi=np.quantile(sample,[.025,.975]);boot.append({'comparison':'staged_attention minus '+model,'mean_MAE_difference_cm':float(diff.mean()),'lower_95_cm':float(lo),'upper_95_cm':float(hi),'block_origins':L,'resamples':2000,'interpretation':'Exploratory paired temporal-block interval over per-origin seed-averaged errors; not an ensemble or independent-event confidence guarantee.'})
(R/'paired_block_bootstrap.json').write_text(json.dumps(boot,indent=2));print(pd.DataFrame(results).groupby(['model','gap_hours','condition'])[['MAE_cm','mean_prediction_change_cm']].mean().to_string());print(json.dumps(boot,indent=2))
