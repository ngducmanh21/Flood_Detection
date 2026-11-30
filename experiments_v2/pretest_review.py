from pathlib import Path
import json,numpy as np,torch
from inference import make_model
from training import tensors
B=Path(__file__).resolve().parent;R=B/'results';assert not (R/'TEST_EVALUATED.json').exists();assert json.load(open(R/'paired_data_audit.json'))['status']=='pass';assert (R/'STAGED_FALLBACK_COMPLETE.json').exists();d0=dict(np.load(B/'data/development_paired.npz'));idx=np.flatnonzero(d0['split']==1)[:32];d={k:v[idx] for k,v in d0.items()};torch.set_num_threads(4);checks=[]
for kind in ['staged_attention','staged_no_rain']:
 for seed in [42,43,44]:
  ck=torch.load(B/'checkpoints'/f'{kind}_{seed}.pt',map_location='cpu',weights_only=True);base=torch.load(B/'checkpoints'/f'gauge_tcn_{seed}.pt',map_location='cpu',weights_only=True)
  for k,v in base['state_dict'].items():
   dest='fusion.'+k if k.startswith('gauge.') else 'base_head.'+k[len('head.'):];assert torch.equal(v,ck['state_dict'][dest])
  m=make_model(kind);m.load_state_dict(ck['state_dict']);m.eval();bm=make_model('gauge_tcn');bm.load_state_dict(base['state_dict']);bm.eval();g,r,c,_=tensors(d,ck['normalization'],'cpu')
  with torch.inference_mode():
   out=m(g,r,c);diff=float((out-bm(g,r,c)).abs().max())
   if ck.get('correction_disabled'):assert diff<1e-7
   r2=r.clone();r2[:,:,0]=torch.randn_like(r2[:,:,0]);response=float((out-m(g,r2,c)).abs().max())
   if kind=='staged_no_rain' or ck.get('correction_disabled'):assert response<1e-7
  checks.append({'model':kind,'seed':seed,'base_epoch':base['best_epoch'],'correction_epoch':ck['best_epoch'],'correction_disabled':ck.get('correction_disabled',False),'max_normalized_difference_from_base':diff})
report={'status':'pass','test_scores_inspected':False,'checks':checks,'interpretation':'A disabled correction is a gauge-only fallback, not evidence for image or attention value.'};(R/'PRETEST_REVIEW.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
