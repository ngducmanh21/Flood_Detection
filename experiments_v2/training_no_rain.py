from pathlib import Path
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json,copy,random,time
import numpy as np,torch
from torch.nn import functional as F
from models import apply_outage
from models_no_rain import StagedNoRain as StagedForecast
B=Path(__file__).resolve().parent;GAPS=[0,1,2,4]
def norm_fit(d,idx):
 # Unique observed history timestamps, rather than weighting overlaps repeatedly.
 times=(d['issue_seconds'][idx,None]-np.arange(27,-1,-1)[None,:]*21600).ravel();values=d['gauge'][idx,:,0].ravel();mask=d['gauge'][idx,:,1].ravel()>0
 _,first=np.unique(times[mask],return_index=True);v=values[mask][first];n={'mean':float(v.mean()),'std':max(float(v.std()),1e-5)}
 if 'rain' in d:
  ts=d['rain_end_seconds'][idx].ravel();r=d['rain'][idx].reshape(-1,1,*d['rain'].shape[-2:]);_,first=np.unique(ts,return_index=True);log=np.log1p(r[first]);w=np.load(B/'data/model_mask.npy')[None,None];mu=float((log*w).sum()/(len(log)*w.sum()));sd=float(np.sqrt(((log-mu)**2*w).sum()/(len(log)*w.sum())));n.update(rain_mean=mu,rain_std=max(sd,1e-5))
 return n
def tensors(d,n,device):
 g=d['gauge'].copy();g[:,:,0]=(g[:,:,0]-n['mean'])/n['std'];g[:,:,2]/=168
 if 'rain' in d:
  mask=np.load(B/'data/model_mask.npy')[None,None,None];rr=(np.log1p(d['rain'])-n['rain_mean'])/n['rain_std'];rr=np.where(mask>0,rr,0);r=np.concatenate([rr,np.broadcast_to(mask,rr.shape)],axis=2).astype(np.float32)
 else:r=np.zeros((len(g),28,2,12,5),np.float32)
 return [torch.tensor(a,dtype=torch.float32,device=device) for a in [g,r,d['calendar'],(d['target']-n['mean'])/n['std']]]
def stats(true,pred):
 e=pred-true;return {'MAE_cm':(abs(e).mean(0)*100).tolist(),'RMSE_cm':(np.sqrt((e**2).mean(0))*100).tolist(),'NSE':(1-(e**2).sum(0)/((true-true.mean(0))**2).sum(0)).tolist()}
def predict(m,g,r,c,idx,batch=128):
 m.eval()
 with torch.inference_mode():return torch.cat([m(g[b],r[b],c[b]) for b in torch.as_tensor(idx,device=g.device).split(batch)]).cpu().numpy()
def run(d,tr,va,kind,lr,seed=42,epochs=120,patience=20,weight_decay=.001,save=None,base_checkpoint=None):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 device='cpu';n=norm_fit(d,tr);g,r,c,y=tensors(d,n,device);base=torch.load(base_checkpoint,map_location='cpu',weights_only=True);assert base['normalization']==n; m=StagedForecast(base['state_dict']).to(device);opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=weight_decay);scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=5,min_lr=1e-6);rng=np.random.default_rng(seed)
 vi=torch.as_tensor(va,device=device);vg,vr,vc,vy=g[vi],r[vi],c[vi],y[vi]
 val_inputs={gap:apply_outage(vg,torch.full((len(va),),gap,device=device)) for gap in GAPS};train_eval=np.asarray(tr)[::max(1,len(tr)//512)];history=[];start=time.time();ti=torch.as_tensor(train_eval,device=device);tg,trr,tc,ty=g[ti],r[ti],c[ti],y[ti]
 def evaluate():
  m.eval();out=[]
  with torch.inference_mode():
   for gap in GAPS:
    p=torch.cat([m(val_inputs[gap][a:a+128],vr[a:a+128],vc[a:a+128]) for a in range(0,len(va),128)])
    err=(p-vy)*n['std'];out.append({'gap_hours':gap*6,'MAE_cm':float(err.abs().mean()*100),'MSE_m2':float((err**2).mean())})
  return out
 v=evaluate();best=float(np.mean([x['MSE_m2'] for x in v]));best_epoch=0;best_state=copy.deepcopy(m.state_dict());bad=0;history.append({'epoch':0,'val_MSE_m2':best,'val_MAE_cm':float(np.mean([x['MAE_cm'] for x in v]))})
 for epoch in range(1,epochs+1):
  m.train();order=torch.as_tensor(rng.permutation(tr),device=device)
  for off in range(0,len(order),64):
   b=order[off:off+64];gaps=torch.as_tensor(rng.choice(GAPS,len(b)),device=device);gg=apply_outage(g[b],gaps);opt.zero_grad(set_to_none=True);p=m(gg,r[b],c[b]);loss=F.mse_loss(p,y[b]);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  v=evaluate();score=float(np.mean([x['MSE_m2'] for x in v]));m.eval()
  with torch.inference_mode():
   trm=[]
   for gap in GAPS:
    gg=apply_outage(tg,torch.full((len(train_eval),),gap,device=device));pp=torch.cat([m(gg[a:a+128],trr[a:a+128],tc[a:a+128]) for a in range(0,len(train_eval),128)]);er=(pp-ty)*n['std'];trm.append((float((er**2).mean()),float(er.abs().mean()*100)))
  scheduler.step(score)
  history.append({'epoch':epoch,'next_learning_rate':float(opt.param_groups[0]['lr']),'train_MSE_m2':float(np.mean([x[0] for x in trm])),'train_MAE_cm':float(np.mean([x[1] for x in trm])),'val_MSE_m2':score,'val_MAE_cm':float(np.mean([x['MAE_cm'] for x in v]))})
  if score<best-1e-7:best=score;best_epoch=epoch;best_state=copy.deepcopy(m.state_dict());bad=0
  else:bad+=1
  if epoch%20==0:print(kind,seed,lr,'epoch',epoch,'best',best_epoch,'val RMSE',round(best**.5*100,3),'cm',flush=True)
  if bad>=patience:break
 m.load_state_dict(best_state);p=predict(m,g,r,c,va)*n['std']+n['mean'];result={'kind':kind,'seed':seed,'device':device,'lr':lr,'best_epoch':best_epoch,'epochs_ran':epoch,'validation_selection_MSE_m2':best,'validation_clean':stats(d['target'][va],p),'history':history,'normalization':n,'train_seconds':time.time()-start,'parameters':sum(x.numel() for x in m.parameters()),'trainable_parameters':sum(x.numel() for x in m.parameters() if x.requires_grad),'base_best_epoch':base['best_epoch'],'training_eval_note':'fixed evenly spaced subset, same four outage settings as validation'}
 if save:torch.save({'kind':kind,'state_dict':{k:v.cpu() for k,v in best_state.items()},'normalization':n,'seed':seed,'best_epoch':best_epoch,'lr':lr,'base_best_epoch':base['best_epoch']},save)
 del g,r,c,y,m;torch.cuda.empty_cache();return result
