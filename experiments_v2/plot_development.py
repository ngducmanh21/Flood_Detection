from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=Path(__file__).resolve().parent;d=dict(np.load(B/'data/development_paired.npz'));mask=np.load(B/'data/model_mask.npy');t=pd.to_datetime(d['issue_seconds'],unit='s',utc=True);rain=(d['rain'][:,-1,0]*mask).sum((1,2))/mask.sum()
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,1,figsize=(11,5),sharex=True)
series=pd.Series(d['gauge'][:,-1,0],index=t).reindex(pd.date_range(t.min(),t.max(),freq='6h'))
axs[0].plot(series.index,series.values,color='#193f58',lw=.7);axs[0].set_ylabel('Gauge level (m)')
axs[1].bar(t,rain,width=.25,color='#298d8b');axs[1].set_ylabel('Previous available\n6-hour rain (mm)');axs[1].set_xlabel('Issue time (UTC)')
for ax in axs:ax.axvspan(pd.Timestamp('2024-10-01',tz='UTC'),pd.Timestamp('2025-01-01',tz='UTC'),color='#e9dfba',alpha=.5);ax.grid(alpha=.15)
axs[0].set_title('Development data; shaded period is the second validation fold');fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(B/'figures'/('development_data.'+ext),dpi=180,bbox_inches='tight')
