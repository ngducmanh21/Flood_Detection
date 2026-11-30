from pathlib import Path
import sys,json
import numpy as np,torch
from torch.nn import functional as F
B=Path(__file__).resolve().parent;E=B.parent/'experiments';sys.path.insert(0,str(E))
from models import ForecastNet
D=dict(np.load(E/'data/monthly_samples.npz'));ids=np.flatnonzero(D['split']==0)[::22][:16];cfg=json.load(open(E/'results/config.json'))['normalization']
g=D['gauge'][ids].copy();g[:,:,0]=(g[:,:,0]-cfg['gauge_mean_train'])/cfg['gauge_std_train'];g[:,:,2]/=48;r=(np.log1p(D['rain'][ids])-cfg['log1p_rain_mean_train'])/cfg['log1p_rain_std_train'];y=(D['target'][ids]-cfg['gauge_mean_train'])/cfg['gauge_std_train'];g,r,y=map(torch.tensor,[g,r,y])
torch.set_num_threads(4);results=[]
for kind in ['gauge_tcn','proposed']:
 torch.manual_seed(42);m=ForecastNet(kind);opt=torch.optim.Adam(m.parameters(),lr=.001)
 with torch.no_grad():initial=float(F.mse_loss(m(g,r),y))
 for step in range(300):
  m.train();opt.zero_grad();p=m(g,r);loss=F.mse_loss(p,y);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  if step in [0,9,99,299]:
   m.eval()
   with torch.no_grad():print(kind,step+1,float(F.mse_loss(m(g,r),y)),flush=True)
 m.eval()
 with torch.no_grad():final=float(F.mse_loss(m(g,r),y))
 results.append({'model':kind,'samples':16,'initial_mse_normalized':initial,'final_mse_normalized':final,'ratio':final/initial,'diagnostic_only':True})
(B/'results/sanity_fit.json').write_text(json.dumps(results,indent=2))
