from pathlib import Path
import argparse,json,hashlib
import numpy as np
from training import run as run_base
from training_no_rain import run
B=Path(__file__).resolve().parent;ap=argparse.ArgumentParser();ap.add_argument('--fold',type=int);ap.add_argument('--lr',type=float,required=True);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--final',action='store_true');a=ap.parse_args();plan=json.load(open(B/'model_selection_plan.json'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
fold=2 if a.final else a.fold;d=dict(np.load(B/'data'/('fold_one_paired.npz' if fold==1 else 'development_paired.npz')));f=plan['folds'][fold-1];ts=lambda s:np.datetime64(s).astype('datetime64[s]').astype(int);tr=np.flatnonzero(d['issue_seconds']+86400<ts(f['train_targets_before']));va=np.flatnonzero((d['issue_seconds']>=ts(f['validation_issues_from']))&(d['issue_seconds']+86400<ts(f['validation_targets_before'])))
base=B/'checkpoints'/(f'gauge_tcn_{a.seed}.pt' if fold==2 else f'staged_base_fold1_{a.seed}.pt')
if not base.exists():
 result=run_base(d,tr,va,'gauge_tcn',.001,seed=a.seed,save=base);(B/'results'/f'staged_base_fold1_{a.seed}.json').write_text(json.dumps(result,indent=2))
p=B/'results'/(f'final_training_staged_no_rain_{a.seed}.json' if a.final else f'no_rain_tune_f{fold}_{a.lr}.json')
if not p.exists():
 cp=B/'checkpoints'/f'staged_no_rain_{a.seed}.pt' if a.final else None
 result=run(d,tr,va,'staged_no_rain',a.lr,seed=a.seed,save=cp,base_checkpoint=base);result['fold']=fold;result['base_sha256']=sha(base);result['source_hashes']={n:sha(B/n) for n in ['models_staged.py','models_no_rain.py','training_no_rain.py','staged_no_rain_plan.json']};tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(p);print('STAGED',fold,a.final,a.lr,a.seed,'base epoch',result['base_best_epoch'],'correction epoch',result['best_epoch'],'MSE',result['validation_selection_MSE_m2'],flush=True)
