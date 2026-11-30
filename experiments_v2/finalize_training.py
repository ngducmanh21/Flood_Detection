from pathlib import Path
import json,hashlib,time,sys,subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np,joblib
from training import run
from classical import fit_model
B=Path(__file__).resolve().parent;plan=json.load(open(B/'model_selection_plan.json'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
required=[B/'results'/f'tune_f{f}_{kind}_{lr}.json' for f in [1,2] for kind in plan['neural_models'] for lr in plan['learning_rates']]+[B/'results'/f'classical_tuning_f{f}.json' for f in [1,2]]
assert all(p.exists() for p in required),'Tuning incomplete; test remains locked.'
choices={}
for kind in plan['neural_models']:
 scores=[]
 for lr in plan['learning_rates']:
  runs=[json.load(open(B/'results'/f'tune_f{f}_{kind}_{lr}.json')) for f in [1,2]]
  assert all(r['plan_sha256']==sha(B/'model_selection_plan.json') and all(r['source_hashes'][n]==sha(B/n) for n in ['models.py','training.py']) for r in runs),'Tuning source mismatch'
  scores.append((float(np.mean([r['validation_selection_MSE_m2'] for r in runs])),lr))
 score,lr=min(scores);choices[kind]={'learning_rate':lr,'mean_fold_validation_MSE_m2':score}
classic=[r for f in [1,2] for r in json.load(open(B/'results'/f'classical_tuning_f{f}.json'))]
assert all(r['plan_sha256']==sha(B/'model_selection_plan.json') and r['source_sha256']==sha(B/'classical.py') for r in classic),'Classical tuning source mismatch'
for kind in ['ridge_gauge','ridge_rain','xgboost','recent_mean']:
 scores=[(float(np.mean([r['score'] for r in classic if r['model']==kind and r['setting']==setting])),setting) for setting in sorted(set(r['setting'] for r in classic if r['model']==kind))];score,setting=min(scores);choices[kind]={'setting':setting,'mean_fold_validation_MSE_m2':score}
selection={'selected_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'selection':'two chronological validation folds only','choices':choices,'plan_sha256':sha(B/'model_selection_plan.json'),'development_data_sha256':sha(B/'data/development_paired.npz'),'mask_sha256':sha(B/'data/model_mask.npy'),'source_hashes':{name:sha(B/name) for name in ['models.py','training.py','classical.py']},'test_evaluated':False}
lock=B/'results/SELECTION_LOCK.json'
if lock.exists():
 prior=json.load(open(lock));assert prior['choices']==choices and prior['development_data_sha256']==selection['development_data_sha256'] and prior['source_hashes']==selection['source_hashes'],'Selection or source changed after lock'
else:lock.write_text(json.dumps(selection,indent=2))
print('SELECTION SEALED before test evaluation',choices,flush=True)
d=dict(np.load(B/'data/development_paired.npz'));tr=np.flatnonzero(d['split']==0);va=np.flatnonzero(d['split']==1)
jobs=[(kind,seed) for kind in plan['neural_models'] for seed in plan['final_seeds']]
def train_one(job):
 kind,seed=job;subprocess.run([sys.executable,str(B/'fit_one_final.py'),'--kind',kind,'--seed',str(seed)],check=True)
with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(train_one,jobs))
for kind in ['ridge_gauge','ridge_rain','xgboost']:
 p=B/'checkpoints'/f'{kind}.joblib'
 if p.exists():
  try:
   old=joblib.load(p);assert old['kind']==kind;continue
  except Exception:pass
 model,scaler,n=fit_model(d,tr,kind,choices[kind]['setting']);joblib.dump({'model':model,'scaler':scaler,'normalization':n,'kind':kind},p)
marker={'completed_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'selection_lock_sha256':sha(lock),'checkpoint_hashes':{p.name:sha(p) for p in (B/'checkpoints').iterdir() if p.suffix in ['.pt','.joblib']}}
(B/'results/FINAL_TRAINING_COMPLETE.json').write_text(json.dumps(marker,indent=2))
print('Final training finished. Locked test has not been scored.',flush=True)
