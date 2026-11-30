from pathlib import Path
import sys,json,numpy as np,torch
from models import CausalConv,apply_outage,ForecastNet
from training import norm_fit
B=Path(__file__).resolve().parent;torch.set_num_threads(2)
# Causal convolution cannot use values to the right of its output timestamp.
conv=CausalConv(3,8,4);x=torch.randn(2,3,28);alter=x.clone();alter[:,:,15:]+=100
assert torch.allclose(conv(x)[:,:,:15],conv(alter)[:,:,:15])
# All terminal-outage conditions preserve prior data and propagate pre-existing age.
g=torch.zeros(4,28,3);g[:,:,0]=torch.arange(28)[None,:];g[:,:,1]=1;g[3,23,2]=12/168
out=apply_outage(g,torch.tensor([0,1,2,4]));assert torch.equal(out[0],g[0]);assert out[1,-1,0]==26;assert torch.equal(out[2,-2:,0],torch.tensor([25.,25.]));assert torch.allclose(out[3,-4:,2],torch.tensor([18.,24.,30.,36.])/168)
# Shapes, finite gradients, and a non-dead image branch at initialization.
net=ForecastNet('proposed');r=torch.rand(4,28,2,12,5);cal=torch.rand(4,4);p=net(g,r,cal);assert p.shape==(4,3);p.square().mean().backward();assert all(torch.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None);assert net.image.cnn[0].weight.grad.abs().sum()>0
# Validation values never fit the input normalizer.
d=dict(np.load(B/'data/development_gauge.npz'));assert (d['rain_end_seconds'][:,-1]+14400==d['issue_seconds']).all();assert (np.diff(d['rain_end_seconds'],axis=1)==21600).all();tr=np.flatnonzero(d['split']==0);a=norm_fit(d,tr);d['gauge'][d['split']==1,:,0]+=1000;assert norm_fit(d,tr)==a
print('PASS: causality, gap values/masks/ages, finite gradients, image gradient, train-only normalization.')
