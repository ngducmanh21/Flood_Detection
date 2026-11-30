from pathlib import Path
import argparse,json,hashlib,numpy as np
from training import run
B=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--fold',type=int,choices=[1,2],required=True);ap.add_argument('--kind',required=True);ap.add_argument('--lr',type=float,required=True);args=ap.parse_args();plan=json.load(open(B/'model_selection_plan.json'))
d=dict(np.load(B/'data'/('fold_one_paired.npz' if args.fold==1 else 'development_paired.npz')))
f=plan['folds'][args.fold-1];ts=lambda s:np.datetime64(s).astype('datetime64[s]').astype(int)
tr=np.flatnonzero(d['issue_seconds']+86400<ts(f['train_targets_before']));va=np.flatnonzero((d['issue_seconds']>=ts(f['validation_issues_from']))&(d['issue_seconds']+86400<ts(f['validation_targets_before'])))
for kind in [args.kind]:
 for lr in [args.lr]:
  path=B/'results'/f'tune_f{args.fold}_{kind}_{lr}.json'
  if path.exists():continue
  result=run(d,tr,va,kind,lr,seed=42,epochs=plan['epochs_max'],patience=plan['patience']);result['fold']=args.fold;result['plan_sha256']=hashlib.sha256((B/'model_selection_plan.json').read_bytes()).hexdigest();result['source_hashes']={n:hashlib.sha256((B/n).read_bytes()).hexdigest() for n in ['models.py','training.py']}
  tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(path);print('DONE fold',args.fold,kind,lr,'best epoch',result['best_epoch'],'score',result['validation_selection_MSE_m2'],flush=True)
