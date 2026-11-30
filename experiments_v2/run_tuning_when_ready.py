from pathlib import Path
import subprocess,time,sys
B=Path(__file__).resolve().parent;py=sys.executable
for fold in [1,2]:
 while True:
  args=[py,str(B/'join_rain.py')]+(['--fold-one'] if fold==1 else ['--development-only'])
  result=subprocess.run(args)
  if result.returncode==0:break
  if result.returncode!=2:raise RuntimeError('Pairing failed')
  time.sleep(30)
 subprocess.run([py,str(B/'tune_neural.py'),'--fold',str(fold)],check=True)
 if not (B/'results'/f'classical_tuning_f{fold}.json').exists():subprocess.run([py,str(B/'classical.py'),'--fold',str(fold)],check=True)
print('Both tuning folds complete; locked test remains unevaluated.',flush=True)
