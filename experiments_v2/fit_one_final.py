from pathlib import Path
import argparse,json,numpy as np
from training import run
B=Path(__file__).resolve().parent;ap=argparse.ArgumentParser();ap.add_argument('--kind',required=True);ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();plan=json.load(open(B/'model_selection_plan.json'));lock=json.load(open(B/'results/SELECTION_LOCK.json'));p=B/'results'/f'final_training_{a.kind}_{a.seed}.json';cp=B/'checkpoints'/f'{a.kind}_{a.seed}.pt'
if not (p.exists() and cp.exists()):
 d=dict(np.load(B/'data/development_paired.npz'));tr=np.flatnonzero(d['split']==0);va=np.flatnonzero(d['split']==1);r=run(d,tr,va,a.kind,lock['choices'][a.kind]['learning_rate'],seed=a.seed,epochs=plan['epochs_max'],patience=plan['patience'],save=cp);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2));tmp.replace(p);print('FINAL TRAINED',a.kind,a.seed,'best',r['best_epoch'],flush=True)
