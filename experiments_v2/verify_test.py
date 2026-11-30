from pathlib import Path
import json,hashlib,sys
import numpy as np,pandas as pd,torch
from models import apply_outage
from inference import make_model
from training import tensors
B=Path(__file__).resolve().parent;R=B/'results';assert (R/'TEST_EVALUATED.json').exists();audit=json.load(open(R/'TEST_EVALUATED.json'));sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();assert sha(B/'data/locked_test_paired.npz')==audit['test_data_sha256']
d=dict(np.load(B/'data/locked_test_paired.npz'));p=pd.read_csv(R/'test_predictions.csv');m=pd.read_csv(R/'test_metrics_by_run.csv');torch.set_num_threads(4)
# Independently map labels back to unfilled manual source observations.
raw={}
for year in [2023,2024,2025]:
 j=json.load(open(B/'raw'/f'manual_{year}.json'));assert j['Parameter']=='Water Level' and j['Label']=='Manual'
 for q in j['Points']:raw[int(pd.Timestamp(q['Timestamp']).timestamp())]=q['Value']['Numeric']
for i,t in enumerate(d['issue_seconds']):
 for k,h in enumerate([6,12,24]):assert np.isclose(d['target'][i,k],raw[int(t+h*3600)],atol=1e-6)
 assert d['rain_end_seconds'][i,-1]+14400==t
for key,q in p.groupby(['model','seed','gap_hours','horizon_hours']):
 assert len(q)==len(d['target']) and not q.issue_utc.duplicated().any();assert np.allclose(q.sort_values('issue_utc').observed_m.values,d['target'][:,[6,12,24].index(key[3])],atol=1e-6);er=q.predicted_m.to_numpy()-q.observed_m.to_numpy();row=m[(m.model==key[0])&(m.seed==key[1])&(m.gap_hours==key[2])&(m.horizon_hours==key[3])].iloc[0]
 assert np.isclose(abs(er).mean()*100,row.MAE_cm,atol=2e-4);assert np.isclose(np.sqrt((er**2).mean())*100,row.RMSE_cm,atol=2e-4);assert np.isclose(1-(er**2).sum()/((q.observed_m-q.observed_m.mean())**2).sum(),row.NSE,atol=2e-4)
maxdiff=0;models=0
for name,hashvalue in audit['checkpoint_hashes'].items():
 cp=B/'checkpoints'/name;assert sha(cp)==hashvalue
 if cp.suffix!='.pt':continue
 ck=torch.load(cp,map_location='cpu',weights_only=True)
 if ck['kind'] in ['staged_attention','staged_no_rain']:
  base=torch.load(B/'checkpoints'/f'gauge_tcn_{ck["seed"]}.pt',map_location='cpu',weights_only=True)
  for key,value in base['state_dict'].items():
   mapped='fusion.'+key if key.startswith('gauge.') else 'base_head.'+key[len('head.'):]
   assert torch.equal(value,ck['state_dict'][mapped]),'Frozen gauge base changed'
 net=make_model(ck['kind']);net.load_state_dict(ck['state_dict']);net.eval();n=ck['normalization'];g,r,c,_=tensors(d,n,'cpu')
 with torch.inference_mode():
  for gap in [0,1,2,4]:
   gg=apply_outage(g,torch.full((len(g),),gap));out=torch.cat([net(gg[i:i+128],r[i:i+128],c[i:i+128]) for i in range(0,len(g),128)]).numpy()*n['std']+n['mean'];saved=p[(p.model==ck['kind'])&(p.seed==ck['seed'])&(p.gap_hours==gap*6)].sort_values(['issue_utc','horizon_hours']).predicted_m.values.reshape(-1,3);diff=float(abs(out-saved).max());assert diff<1e-5;maxdiff=max(maxdiff,diff)
 models+=1
report={'status':'pass','source_label_checks':int(d['target'].size),'recomputed_metric_rows':len(m),'predictions_checked':len(p),'neural_checkpoints_reloaded':models,'maximum_checkpoint_difference_m':maxdiff,'scope':'Internal correctness and traceability; not a guarantee of physical sensor accuracy or operational warning performance.'};(R/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
