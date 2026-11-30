from pathlib import Path
import json,time,subprocess,sys,hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
B=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert not (B/'results/TEST_EVALUATED.json').exists()
while not (B/'results/STAGED_TRAINING_COMPLETE.json').exists():time.sleep(20)
# Produce the fold-one base once, before parallel residual fits.
subprocess.run([sys.executable,str(B/'fit_no_rain.py'),'--fold','1','--lr','0.001'],check=True)
jobs=[['--fold',str(f),'--lr',str(lr)] for f in [1,2] for lr in [.001,.0003,.0001]]
def fit(args):subprocess.run([sys.executable,str(B/'fit_no_rain.py')]+args,check=True)
with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(fit,jobs))
scores=[]
for lr in [.001,.0003,.0001]:
 runs=[json.load(open(B/'results'/f'no_rain_tune_f{f}_{lr}.json')) for f in [1,2]]
 assert all(all(r['source_hashes'][n]==sha(B/n) for n in ['models_staged.py','models_no_rain.py','training_no_rain.py','staged_no_rain_plan.json']) for r in runs)
 scores.append((float(np.mean([r['validation_selection_MSE_m2'] for r in runs])),lr))
score,lr=min(scores);lock={'selected_before_test':True,'learning_rate':lr,'mean_fold_validation_MSE_m2':score,'source_hashes':{n:sha(B/n) for n in ['models_staged.py','models_no_rain.py','training_no_rain.py','staged_no_rain_plan.json']},'original_selection_sha256':sha(B/'results/SELECTION_LOCK.json'),'note':'Additional validation-driven candidate; original joint-attention results retained.'};(B/'results/NO_RAIN_SELECTION_LOCK.json').write_text(json.dumps(lock,indent=2));print('NO-RAIN SELECTION',lock,flush=True)
with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(fit,[['--final','--lr',str(lr),'--seed',str(seed)] for seed in [42,43,44]]))
marker={'lock_sha256':sha(B/'results/NO_RAIN_SELECTION_LOCK.json'),'checkpoint_hashes':{f'staged_no_rain_{seed}.pt':sha(B/'checkpoints'/f'staged_no_rain_{seed}.pt') for seed in [42,43,44]}};(B/'results/NO_RAIN_TRAINING_COMPLETE.json').write_text(json.dumps(marker,indent=2));print('Staged candidate complete; test remains unopened.',flush=True)
