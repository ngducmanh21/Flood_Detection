from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=Path(__file__).resolve().parent;d=dict(np.load(B/'data/development_paired.npz'));mask=np.load(B/'data/model_mask.npy');score=(d['rain'][:,-1,0]*mask).sum((1,2))/mask.sum();score[d['split']!=0]=-1;i=int(score.argmax());issue=pd.to_datetime(d['issue_seconds'][i],unit='s',utc=True)
fig=plt.figure(figsize=(11,5));gs=fig.add_gridspec(2,5,width_ratios=[1,1,1,.15,2.2],height_ratios=[1,.15]);vmax=float(d['rain'][i,-3:,0].max());last=None
for col,j in enumerate([25,26,27]):
 ax=fig.add_subplot(gs[0,col]);grid=np.ma.masked_where(mask<=0,d['rain'][i,j,0]);cmap=plt.get_cmap('YlGnBu').copy();cmap.set_bad('#dddddd');last=ax.imshow(grid,cmap=cmap,vmin=0,vmax=vmax);ax.set_xticks([]);ax.set_yticks([]);ax.set_title('Ends '+pd.to_datetime(d['rain_end_seconds'][i,j],unit='s',utc=True).strftime('%d %b %H:%M'),fontsize=10)
cax=fig.add_subplot(gs[1,0:3]);cb=fig.colorbar(last,cax=cax,orientation='horizontal');cb.set_label('Six-hour rainfall accumulation (mm); gray cells outside catchment')
ax=fig.add_subplot(gs[0,4]);ax.axis('off');g=d['gauge'][i];rows=[]
for k in range(24,28):rows.append([(issue-pd.Timedelta(hours=(27-k)*6)).strftime('%d %b %H:%M'),f'{g[k,0]:.2f}',str(int(g[k,1])),f'{g[k,2]:.0f}'])
t=ax.table(cellText=rows,colLabels=['UTC','m','Mask','Age (h)'],loc='center',cellLoc='center',colWidths=[.48,.18,.18,.22]);t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,1.8)
for cell in t.get_celld().values():cell.set_facecolor('white');cell.set_edgecolor('#cccccc')
ax.set_title('Last four gauge rows',fontsize=11);ax.text(.5,.15,'Targets: '+', '.join(f'{x:.2f} m' for x in d['target'][i])+'\n(+6 h, +12 h, +24 h)',ha='center',fontsize=10,transform=ax.transAxes)
fig.suptitle('Actual training example · issue '+issue.strftime('%d %b %Y %H:%M UTC'),fontsize=12);fig.subplots_adjust(top=.84,bottom=.2,hspace=.2,wspace=.3)
for ext in ['pdf','png']:fig.savefig(B/'figures'/('sample.'+ext),dpi=180,bbox_inches='tight')
