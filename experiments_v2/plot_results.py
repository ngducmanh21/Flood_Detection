"""Reproducible figures from sealed, independently verified predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=Path(__file__).resolve().parent;R=B/'results';F=B/'figures';F.mkdir(exist_ok=True)
assert (R/'verification.json').exists()
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
labels={'staged_no_rain':'Staged without rainfall','seasonal_persistence_24h':'Previous-day persistence','train_mean':'Training mean','persistence':'Persistence','recent_mean':'Recent mean','ridge_gauge':'Gauge ridge','ridge_rain':'Gauge + rain ridge','xgboost':'XGBoost','gauge_tcn':'Gauge TCN','regional_tcn':'Regional-rain TCN','cnn_tcn_concat':'CNN–TCN concatenation','plain_attention':'Cross-attention','horizon_attention':'Horizon attention','no_gate':'Availability attention','proposed':'Joint attention + gate','staged_attention':'Staged attention + gate'}
colors={'ridge_gauge':'#a63738','proposed':'#8d647e','staged_attention':'#6d3aad','cnn_tcn_concat':'#007c91','gauge_tcn':'#c57613','persistence':'#666666','train_mean':'#999999','regional_tcn':'#356b3d'}
def save(name):
 plt.savefig(F/(name+'.pdf'));plt.savefig(F/(name+'.png'),dpi=180);plt.close()
s=pd.read_csv(R/'test_summary.csv');o=pd.read_csv(R/'test_overall.csv');p=pd.read_csv(R/'test_predictions.csv');p['issue_utc']=pd.to_datetime(p.issue_utc,utc=True)
# Fixed full-period plot: no favorable event selection.
fig,axs=plt.subplots(3,1,figsize=(10,8),sharex=True)
for ax,h in zip(axs,[6,12,24]):
 q=p[(p.gap_hours==0)&(p.horizon_hours==h)]
 actual=q[q.model=='persistence'].sort_values('issue_utc');ax.plot(actual.issue_utc,actual.observed_m,color='black',lw=1.3,label='Observed')
 for model in ['ridge_gauge','persistence','cnn_tcn_concat','staged_attention']:
  z=q[q.model==model].groupby('issue_utc').predicted_m.mean();ax.plot(z.index,z.values,lw=.9,color=colors[model],alpha=.85,label=labels[model])
 ax.set_ylabel(f'+{h} h level (m)');ax.grid(alpha=.15)
axs[0].legend(ncol=4,fontsize=8);axs[-1].set_xlabel('Forecast issue time (UTC), July–September 2025');fig.suptitle('Entire held-out period; neural lines average three seeds')
save('test_hydrographs')
fig,axs=plt.subplots(1,2,figsize=(10,4))
for model in ['ridge_gauge','train_mean','persistence','gauge_tcn','regional_tcn','cnn_tcn_concat','staged_attention']:
 z=s[(s.model==model)&(s.gap_hours==0)].sort_values('horizon_hours')
 axs[0].plot(z.horizon_hours,z.MAE_cm,'o-',label=labels[model],color=colors[model]);axs[1].plot(z.horizon_hours,z.NSE,'o-',color=colors[model])
axs[0].set_ylabel('MAE (cm), lower is better');axs[1].set_ylabel('NSE, higher is better');axs[1].axhline(0,color='black',lw=.7,ls='--')
for ax in axs:ax.set_xticks([6,12,24]);ax.set_xlabel('Forecast horizon (h)');ax.grid(alpha=.15)
axs[0].legend(fontsize=8);save('horizon_metrics')
fig,ax=plt.subplots(figsize=(9,4))
for model in ['ridge_gauge','persistence','gauge_tcn','regional_tcn','cnn_tcn_concat','staged_attention']:
 z=o[o.model==model].sort_values('gap_hours');ax.plot(z.gap_hours,z.MAE_cm,'o-',color=colors[model],label=labels[model])
ax.set_xticks([0,6,12,24]);ax.set_xlabel('Artificial terminal gauge outage (h)');ax.set_ylabel('MAE averaged over horizons (cm)');ax.legend(fontsize=8);ax.grid(alpha=.15);save('outage_robustness')
fig,axs=plt.subplots(2,2,figsize=(10,7))
for ax,kind in zip(axs.flat,['gauge_tcn','regional_tcn','cnn_tcn_concat','staged_attention']):
 for seed in [42,43,44]:
  j=json.load(open(R/f'final_training_{kind}_{seed}.json'));hist=pd.DataFrame(j['history']);line=ax.plot(hist.epoch,hist.val_MSE_m2,label=f'Val seed {seed}')[0];ax.plot(hist.epoch,hist.train_MSE_m2,ls=':',color=line.get_color(),alpha=.6);ax.scatter([j['best_epoch']],[j['validation_selection_MSE_m2']],color=line.get_color(),s=25)
 ax.set_title(labels[kind]+(' (stage 2)' if kind=='staged_attention' else ''));ax.set_xlabel('Epoch');ax.set_ylabel('MSE (m²)');ax.grid(alpha=.15)
axs.flat[0].legend(fontsize=8);fig.suptitle('Solid: validation; dotted: training monitor; dots: selected checkpoints');fig.tight_layout();save('training_curves')
q=o[o.gap_hours==0].sort_values('MAE_cm',ascending=False);fig,ax=plt.subplots(figsize=(9,6));ax.barh([labels[x] for x in q.model],q.MAE_cm,color=['#6d3aad' if x=='staged_attention' else '#89959e' for x in q.model]);ax.set_xlabel('MAE (cm), averaged across horizons and separately scored seeds');ax.grid(axis='x',alpha=.15);save('all_baselines')
print('Saved five result figures as PDF and PNG.')
