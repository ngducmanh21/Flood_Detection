from pathlib import Path
import argparse,numpy as np,json
B=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--fold-one',action='store_true');ap.add_argument('--development-only',action='store_true');args=ap.parse_args()
for part in (['development'] if (args.fold_one or args.development_only) else ['development','locked_test']):
 d=dict(np.load(B/'data'/f'{part}_gauge.npz'))
 if args.fold_one:
  keep=d['issue_seconds']+86400<int(np.datetime64('2024-01-01T00:00:00').astype('datetime64[s]').astype(int));d={k:v[keep] for k,v in d.items()}
 times=np.unique(d['rain_end_seconds']);cache={};missing=[]
 for t in times:
  from datetime import datetime,timezone
  name=datetime.fromtimestamp(int(t),timezone.utc).strftime('%Y%m%dT%H%MZ');p=B/'raw/rain_6h'/f'{name}.npy'
  if not p.exists():missing.append(name);continue
  a=np.load(p)
  if not a.any() and not p.with_suffix('.qc.json').exists():missing.append(name+' QC');continue
  assert a.shape==(20,15) and np.isfinite(a).all() and (a>=0).all();cache[int(t)]=a[5:17,4:9]
 if missing:print(part,'waiting for',len(missing),'rain frames;',missing[:2],flush=True);raise SystemExit(2)
 d['rain']=np.stack([np.stack([cache[int(t)] for t in times]) for times in d['rain_end_seconds']])[:,:,None].astype(np.float32)
 assert (d['rain_end_seconds'][:,-1]+14400==d['issue_seconds']).all()
 name='fold_one' if args.fold_one else part
 np.savez_compressed(B/'data'/f'{name}_paired.npz',**d);print('Built',name,len(d['target']),d['rain'].shape,flush=True)
