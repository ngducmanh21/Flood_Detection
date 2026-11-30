from pathlib import Path
import argparse,json,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
B=Path(__file__).resolve().parent;ap=argparse.ArgumentParser();ap.add_argument('--fold',type=int,required=True);args=ap.parse_args();plan=json.load(open(B/'model_selection_plan.json'))
jobs=[(k,lr) for k in plan['neural_models'] for lr in plan['learning_rates'] if not (B/'results'/f'tune_f{args.fold}_{k}_{lr}.json').exists()]
def one(job):
 k,lr=job;subprocess.run([sys.executable,str(B/'fit_one_tuning.py'),'--fold',str(args.fold),'--kind',k,'--lr',str(lr)],check=True)
with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(one,jobs))
