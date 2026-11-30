"""One final test evaluation, guarded by validation selection and complete checkpoints."""
from pathlib import Path
import json,hashlib,time
import numpy as np,pandas as pd,torch,joblib
from models import apply_outage
from inference import make_model
from training import tensors,stats,GAPS
from classical import predict_model
B=Path(__file__).resolve().parent;R=B/'results';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert (R/'STAGED_FALLBACK_COMPLETE.json').exists(),'Apply pre-test validation fallback rule.'
assert (R/'NO_RAIN_TRAINING_COMPLETE.json').exists(),'Complete matched no-rain ablation before test.'
assert (R/'STAGED_TRAINING_COMPLETE.json').exists(),'Complete staged validation candidate before test.'
assert (R/'FINAL_TRAINING_COMPLETE.json').exists(),'Wait for final training to finish.'
assert (R/'SELECTION_LOCK.json').exists(),'Select using validation before opening the test.'
assert not (R/'TEST_EVALUATED.json').exists(),'Test already evaluated. Do not adapt models to this test.'
lock=json.load(open(R/'SELECTION_LOCK.json'));plan=json.load(open(B/'model_selection_plan.json'))
for name,value in lock['source_hashes'].items():assert sha(B/name)==value
assert sha(B/'data/model_mask.npy')==lock['mask_sha256']
required=[B/'checkpoints'/f'{kind}_{seed}.pt' for kind in plan['neural_models'] for seed in plan['final_seeds']]+[B/'checkpoints'/f'{kind}.joblib' for kind in ['ridge_gauge','ridge_rain','xgboost']]
assert all(p.exists() for p in required)
finished=json.load(open(R/'FINAL_TRAINING_COMPLETE.json'));assert finished['selection_lock_sha256']==sha(R/'SELECTION_LOCK.json');assert all(finished['checkpoint_hashes'][p.name]==sha(p) for p in required)
assert sha(B/'data/development_paired.npz')==lock['development_data_sha256']
staged_lock=json.load(open(R/'STAGED_SELECTION_LOCK.json'));staged_done=json.load(open(R/'STAGED_TRAINING_COMPLETE.json'));assert staged_done['lock_sha256']==sha(R/'STAGED_SELECTION_LOCK.json')
for name,value in staged_lock['source_hashes'].items():assert sha(B/name)==value
for seed in [42,43,44]:
 p=B/'checkpoints'/f'staged_attention_{seed}.pt';assert sha(p)==staged_done['checkpoint_hashes'][p.name];required.append(p)
nr_lock=json.load(open(R/'NO_RAIN_SELECTION_LOCK.json'));nr_done=json.load(open(R/'NO_RAIN_TRAINING_COMPLETE.json'));assert nr_done['lock_sha256']==sha(R/'NO_RAIN_SELECTION_LOCK.json')
for name,value in nr_lock['source_hashes'].items():assert sha(B/name)==value
for seed in [42,43,44]:
 p=B/'checkpoints'/f'staged_no_rain_{seed}.pt';assert sha(p)==nr_done['checkpoint_hashes'][p.name];required.append(p)
# This is the first routine allowed to score the previously locked test.
d=dict(np.load(B/'data/locked_test_paired.npz'));dev=dict(np.load(B/'data/development_paired.npz'));tr=dev['split']==0;ids=np.arange(len(d['target']));y=d['target'];rows=[];predrows=[];torch.set_num_threads(4)
q95=float(np.quantile(dev['target'][tr],.95));trainmean=dev['target'][tr].mean(0)
def record(model,seed,gap,p,params=None,latency=None):
 s=stats(y,p)
 for j,h in enumerate([6,12,24]):
  high=y[:,j]>=q95;rows.append({'model':model,'seed':seed,'gap_hours':gap*6,'horizon_hours':h,'MAE_cm':s['MAE_cm'][j],'RMSE_cm':s['RMSE_cm'][j],'NSE':s['NSE'][j],'high_water_n':int(high.sum()),'high_water_MAE_cm':float(abs(p[high,j]-y[high,j]).mean()*100) if high.any() else None,'parameters':params,'CPU_latency_ms':latency})
  for i,t in enumerate(d['issue_seconds']):predrows.append({'model':model,'seed':seed,'gap_hours':gap*6,'horizon_hours':h,'issue_utc':str(pd.to_datetime(t,unit='s',utc=True)),'observed_m':float(y[i,j]),'predicted_m':float(p[i,j])})
for gap in GAPS:
 rawg=torch.tensor(d['gauge']);rawg[:,:,2]/=168;gg=apply_outage(rawg,torch.full((len(ids),),gap));last=gg[:,-1,0].numpy()[:,None]
 record('seasonal_persistence_24h',-1,gap,gg[:,[24,25,27],0].numpy());record('train_mean',-1,gap,np.broadcast_to(trainmean,y.shape));record('persistence',-1,gap,np.repeat(last,3,1));window=int(lock['choices']['recent_mean']['setting']);record('recent_mean',-1,gap,np.repeat(gg[:,-window:,0].mean(1).numpy()[:,None],3,1))
for kind in ['ridge_gauge','ridge_rain','xgboost']:
 obj=joblib.load(B/'checkpoints'/f'{kind}.joblib')
 for gap in GAPS:record(kind,-1,gap,predict_model(obj['model'],obj['scaler'],obj['normalization'],d,ids,gap,kind))
for kind in plan['neural_models']+['staged_attention','staged_no_rain']:
 for seed in plan['final_seeds']:
  cp=torch.load(B/'checkpoints'/f'{kind}_{seed}.pt',map_location='cpu',weights_only=True);n=cp['normalization'];g,r,c,_=tensors(d,n,'cpu');m=make_model(kind);m.load_state_dict(cp['state_dict']);m.eval();params=sum(p.numel() for p in m.parameters())
  with torch.inference_mode():
   for _ in range(10):m(g[:1],r[:1],c[:1])
   t=time.perf_counter()
   for _ in range(100):m(g[:1],r[:1],c[:1])
   latency=(time.perf_counter()-t)*10
   for gap in GAPS:
    gg=apply_outage(g,torch.full((len(g),),gap));p=torch.cat([m(gg[a:a+128],r[a:a+128],c[a:a+128]) for a in range(0,len(g),128)]).numpy()*n['std']+n['mean'];record(kind,seed,gap,p,params,latency)
  print('Evaluated',kind,seed,flush=True)
metrics=pd.DataFrame(rows);pred=pd.DataFrame(predrows);metrics.to_csv(R/'test_metrics_by_run.csv',index=False);pred.to_csv(R/'test_predictions.csv',index=False)
summary=metrics.groupby(['model','gap_hours','horizon_hours'],as_index=False).agg(MAE_cm=('MAE_cm','mean'),RMSE_cm=('RMSE_cm','mean'),NSE=('NSE','mean'),MAE_seed_sd_cm=('MAE_cm','std'),high_water_MAE_cm=('high_water_MAE_cm','mean'),high_water_n=('high_water_n','first'),parameters=('parameters','first'),CPU_latency_ms=('CPU_latency_ms','mean'));summary.to_csv(R/'test_summary.csv',index=False)
overall=metrics.groupby(['model','seed','gap_hours'],as_index=False)[['MAE_cm','RMSE_cm','NSE']].mean().groupby(['model','gap_hours'],as_index=False).agg(MAE_cm=('MAE_cm','mean'),RMSE_cm=('RMSE_cm','mean'),NSE=('NSE','mean'),MAE_seed_sd_cm=('MAE_cm','std'))
for baseline in ['persistence','train_mean']:
 scores=overall[overall.model==baseline].set_index('gap_hours').MAE_cm.to_dict();overall['MAE_skill_vs_'+baseline]=[1-r.MAE_cm/scores[r.gap_hours] for r in overall.itertuples()]
overall.to_csv(R/'test_overall.csv',index=False)
record={'evaluated_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'selection_lock_sha256':sha(R/'SELECTION_LOCK.json'),'staged_selection_lock_sha256':sha(R/'STAGED_SELECTION_LOCK.json'),'no_rain_selection_lock_sha256':sha(R/'NO_RAIN_SELECTION_LOCK.json'),'test_data_sha256':sha(B/'data/locked_test_paired.npz'),'checkpoint_hashes':{p.name:sha(p) for p in required},'test_origins':len(ids),'prediction_count':len(pred),'high_water_threshold_from_train_m':q95,'high_water_definition':'training-target 95th percentile; not an official flood alarm','notes':'Neural metrics average separately scored seeds, not ensemble predictions. Test was not used for fitting or selection.'}
(R/'TEST_EVALUATED.json').write_text(json.dumps(record,indent=2));print(overall[overall.gap_hours==0].sort_values('MAE_cm').to_string(index=False))
