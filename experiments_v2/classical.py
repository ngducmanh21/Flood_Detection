from pathlib import Path
import argparse,json,hashlib
import numpy as np,torch
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from training import norm_fit,tensors,GAPS
from models import apply_outage,regional_features
B=Path(__file__).resolve().parent

def feats(g,r,c,with_rain):
 out=[g.flatten(1).numpy(),c.numpy()]
 if with_rain:out.append(regional_features(r).reshape(len(r),-1).numpy())
 return np.concatenate(out,axis=1)
def fit_model(d,tr,kind,setting):
 n=norm_fit(d,tr);g,r,c,y=tensors(d,n,'cpu');gg=torch.cat([apply_outage(g[tr],torch.full((len(tr),),gap)) for gap in GAPS]);rr=r[tr].repeat(4,1,1,1,1);cc=c[tr].repeat(4,1);yy=y[tr].repeat(4,1).numpy()
 x=feats(gg,rr,cc,kind!='ridge_gauge');scaler=None
 if kind.startswith('ridge'):scaler=StandardScaler().fit(x);m=Ridge(alpha=setting).fit(scaler.transform(x),yy)
 else:m=XGBRegressor(n_estimators=300,max_depth=int(setting),learning_rate=.03,min_child_weight=10,subsample=.8,colsample_bytree=.8,reg_lambda=10,objective='reg:squarederror',n_jobs=4,random_state=42).fit(x,yy)
 return m,scaler,n

def predict_model(model,scaler,n,d,ids,gap,kind):
 g,r,c,_=tensors(d,n,'cpu');gg=apply_outage(g[ids],torch.full((len(ids),),gap));x=feats(gg,r[ids],c[ids],kind!='ridge_gauge')
 return model.predict(scaler.transform(x) if scaler else x)*n['std']+n['mean']

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fold',type=int,choices=[1,2],required=True);args=ap.parse_args();torch.set_num_threads(4);plan=json.load(open(B/'model_selection_plan.json'));d=dict(np.load(B/'data'/('fold_one_paired.npz' if args.fold==1 else 'development_paired.npz')))
 f=plan['folds'][args.fold-1];ts=lambda s:np.datetime64(s).astype('datetime64[s]').astype(int);tr=np.flatnonzero(d['issue_seconds']+86400<ts(f['train_targets_before']));va=np.flatnonzero((d['issue_seconds']>=ts(f['validation_issues_from']))&(d['issue_seconds']+86400<ts(f['validation_targets_before'])));rows=[]
 for kind,settings in [('ridge_gauge',[.1,1,10,100]),('ridge_rain',[.1,1,10,100]),('xgboost',[2,3,4])]:
  for setting in settings:
   model,scaler,n=fit_model(d,tr,kind,setting);scores=[]
   for gap in GAPS:
    p=predict_model(model,scaler,n,d,va,gap,kind);scores.append(float(((p-d['target'][va])**2).mean()))
   rows.append({'model':kind,'setting':setting,'score':float(np.mean(scores)),'fold':args.fold});print(args.fold,kind,setting,rows[-1]['score'],flush=True)
 for window in [4,8,28]:
  scores=[]
  for gap in GAPS:
   graw=torch.tensor(d['gauge'][va]);graw[:,:,2]/=168;gg=apply_outage(graw,torch.full((len(va),),gap));p=gg[:,-window:,0].mean(1).numpy()[:,None];scores.append(float(((p-d['target'][va])**2).mean()))
  rows.append({'model':'recent_mean','setting':window,'score':float(np.mean(scores)),'fold':args.fold})
 for row in rows:row['plan_sha256']=hashlib.sha256((B/'model_selection_plan.json').read_bytes()).hexdigest();row['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 (B/'results'/f'classical_tuning_f{args.fold}.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
