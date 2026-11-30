from pathlib import Path
import json,numpy as np,geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
B=Path(__file__).resolve().parent;g=gpd.read_file(B/'data/catchment.geojson');mask=np.load(B/'data/model_mask.npy');a=json.load(open(B/'data/catchment_audit.json'))
fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
g.plot(ax=axes[0],facecolor='#d3e9e3',edgecolor='#18776d',linewidth=1)
axes[0].add_patch(Rectangle((107.5,13.5),1.5,2,fill=False,edgecolor='#8b8f94',linestyle='--',label='Original rectangular crop'))
axes[0].add_patch(Rectangle((107.9,13.8),.5,1.2,fill=False,edgecolor='#343269',linewidth=1.4,label='Native-grid model crop'))
axes[0].scatter([108.0342331],[14.34708023],c='#bd4b32',s=70,marker='*',label='MRC station coordinate',zorder=5)
axes[0].set(xlim=(107.45,109.05),ylim=(13.45,15.55),xlabel='Longitude (degrees east)',ylabel='Latitude (degrees north)',title='Upstream subbasin union')
axes[0].legend(loc='upper left',fontsize=8)
im=axes[1].imshow(mask,extent=[107.9,108.4,13.8,15],origin='upper',cmap='Greens',vmin=0,vmax=1,interpolation='nearest');g.boundary.plot(ax=axes[1],color='#243b4e',linewidth=.8)
axes[1].scatter([108.0342331],[14.34708023],c='#bd4b32',s=70,marker='*',zorder=5);axes[1].set(xlim=(107.9,108.4),ylim=(13.8,15),xlabel='Longitude (degrees east)',ylabel='Latitude (degrees north)',title='12 x 5 rainfall grid and area fractions');fig.colorbar(im,ax=axes[1],label='Fraction of each cell inside upstream union',shrink=.75)
fig.savefig(B/'figures/study_area.png',dpi=220);fig.savefig(B/'figures/study_area.svg');fig.savefig(B/'figures/study_area.pdf')
print('Saved study-area figure; 43 intersecting cells; approximate subbasin outlet catchment.')
