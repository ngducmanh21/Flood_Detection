from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
B=Path(__file__).resolve().parent
fig,ax=plt.subplots(figsize=(12,5.5));ax.set_xlim(0,12);ax.set_ylim(0,5.5);ax.axis('off')
def box(x,y,w,h,title,body,color='#edf4f7'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.06,rounding_size=.10',facecolor=color,edgecolor='#617583',lw=1))
 ax.text(x+w/2,y+h-.22,title,ha='center',va='top',fontweight='bold',fontsize=10)
 ax.text(x+w/2,y+.20,body,ha='center',va='bottom',fontsize=9,linespacing=1.4)
def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,color='#526b79',lw=1.2))
box(.1,3.6,2.3,1.35,'Satellite rainfall','28 × 12 × 5 values\n6-hour totals (mm)\nLast block ends at t − 4 h')
box(2.9,3.6,2.15,1.35,'Shared small CNN','Rain + catchment mask\nWeighted 3 × 2 pooling\n168 tokens × 32 features')
box(.1,1.3,2.3,1.35,'Gauge history','28 × 3 values\nLevel, mask, age\n6-hour steps through t')
box(2.9,1.3,2.15,1.35,'Causal TCN','Dilations 1, 2, 4\nReceptive field: 29 steps\n32-dimensional state')
box(5.6,1.3,2.25,1.35,'Three forecast queries','Gauge state + calendar\nHorizon embedding\nObservation availability')
box(5.6,3.6,2.25,1.35,'Cross-attention','3 queries × 168 tokens\nOne rainfall context\nper forecast horizon','#eee8f7')
box(8.4,2.4,1.45,1.65,'Fusion gate','Scale rainfall\ncontext using\navailability','#eee8f7')
box(10.35,2.4,1.5,1.65,'Output head','Gauge forecast\n+ rain correction\n+6 / +12 / +24 h','#e7f1e9')
arrow((2.4,4.25),(2.9,4.25));arrow((5.05,4.25),(5.6,4.25));arrow((2.4,1.95),(2.9,1.95));arrow((5.05,1.95),(5.6,1.95));arrow((6.72,2.65),(6.72,3.6));arrow((7.85,4.25),(8.4,3.65));arrow((7.85,1.95),(8.4,2.8));arrow((9.85,3.2),(10.35,3.2))
arrow((5.05,1.4),(5.3,.95));arrow((5.3,.95),(11.1,.95));arrow((11.1,.95),(11.1,2.4));ax.text(9.3,1.12,'Frozen gauge head → base forecast',ha='center',fontsize=9)
ax.text(.1,.65,'Known calendar features enter the gauge-conditioned query and output head. The gate also receives gauge state and horizon.',fontsize=9)
ax.text(.1,.30,'Stage 1: train gauge forecast. Stage 2: freeze gauge branch and learn image correction. 19,180 total / 12,585 stage-2 trainable parameters.',fontsize=9)
fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(B/'figures'/('pipeline.'+ext),dpi=180,bbox_inches='tight')
