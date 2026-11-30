from pathlib import Path
import json,numpy as np
from training import run,stats
B=Path(__file__).resolve().parent;d=dict(np.load(B/'data/development_gauge.npz'));tr=np.flatnonzero(d['split']==0);va=np.flatnonzero(d['split']==1)
res={'baselines':{},'runs':[]}
res['baselines']['train_mean']=stats(d['target'][va],np.broadcast_to(d['target'][tr].mean(0),d['target'][va].shape))
res['baselines']['persistence']=stats(d['target'][va],np.repeat(d['gauge'][va,-1,0,None],3,1))
for lr in [.001,.0003,.0001]:
 r=run(d,tr,va,'gauge_tcn',lr,epochs=120,patience=20);res['runs'].append(r);(B/'results/gauge_development.json').write_text(json.dumps(res,indent=2));print('Completed',lr,r['best_epoch'],r['validation_clean'],flush=True)
