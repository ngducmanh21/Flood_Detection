from pathlib import Path
import json,time,subprocess,sys
B=Path(__file__).resolve().parent;plan=json.load(open(B/'model_selection_plan.json'));paths=[B/'results'/f'tune_f{f}_{k}_{lr}.json' for f in [1,2] for k in plan['neural_models'] for lr in plan['learning_rates']]+[B/'results'/f'classical_tuning_f{f}.json' for f in [1,2]]
while True:
 try:
  if all(p.exists() for p in paths):
   for p in paths:json.loads(p.read_text())
   break
 except json.JSONDecodeError:pass
 time.sleep(30)
subprocess.run([sys.executable,str(B/'finalize_training.py')],check=True)
print('Ready for independent pre-test review. Test remains locked.',flush=True)
