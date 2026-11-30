"""Compact direct-level forecasters. No fixed persistence skip connection."""
import torch
from torch import nn
from torch.nn import functional as F
class CausalConv(nn.Module):
 def __init__(self,inc,out,d):super().__init__();self.pad=2*d;self.conv=nn.Conv1d(inc,out,3,dilation=d)
 def forward(self,x):return self.conv(F.pad(x,(self.pad,0)))
class TCN(nn.Module):
 def __init__(self,inc,width=16):
  super().__init__();self.input=nn.Conv1d(inc,width,1);self.blocks=nn.ModuleList([nn.Sequential(CausalConv(width,width,d),nn.GELU(),nn.Dropout(.1),CausalConv(width,width,d),nn.GELU()) for d in [1,2,4]]);self.out=nn.Linear(width,32)
 def forward(self,x):
  x=self.input(x.transpose(1,2))
  for b in self.blocks:x=x+b(x)
  return self.out(x[:,:,-1])
class RainEncoder(nn.Module):
 def __init__(self):
  super().__init__();self.cnn=nn.Sequential(nn.Conv2d(2,8,3,padding=1),nn.GELU(),nn.Conv2d(8,8,3,padding=1,groups=8),nn.Conv2d(8,16,1),nn.GELU());self.proj=nn.Linear(16,32)
 def forward(self,r):
  b,t=r.shape[:2];flat=r.flatten(0,1);mask=flat[:,1:2];den=F.adaptive_avg_pool2d(mask,(3,2));f=F.adaptive_avg_pool2d(self.cnn(flat)*mask,(3,2))/den.clamp_min(1e-8);f=f.flatten(2).transpose(1,2);return self.proj(f).reshape(b,t,6,32)
def regional_features(r):
 flat=r.flatten(0,1);values=flat[:,0:1];mask=flat[:,1:2]
 den=F.adaptive_avg_pool2d(mask,(3,2));num=F.adaptive_avg_pool2d(values*mask,(3,2))
 return (num/den.clamp_min(1e-8)).reshape(len(r),r.shape[1],6)
class ForecastNet(nn.Module):
 def __init__(self,kind,steps=28):
  super().__init__();self.kind=kind;self.gauge=TCN(3)
  if kind=='gauge_tcn':self.head=nn.Sequential(nn.Linear(36,32),nn.GELU(),nn.Linear(32,3))
  elif kind=='regional_tcn':self.rain_tcn=TCN(6);self.head=nn.Sequential(nn.Linear(68,32),nn.GELU(),nn.Linear(32,3))
  else:
   self.image=RainEncoder()
   if kind=='cnn_tcn_concat':self.rain_tcn=TCN(32);self.head=nn.Sequential(nn.Linear(68,32),nn.GELU(),nn.Linear(32,3))
   else:
    self.time=nn.Parameter(torch.randn(1,steps,1,32)*.02);self.region=nn.Parameter(torch.randn(1,1,6,32)*.02);self.horizon=nn.Embedding(3,16)
    dim=36 if kind=='plain_attention' else 52
    if kind in ['proposed','no_gate']:dim+=3
    self.query=nn.Sequential(nn.Linear(dim,32),nn.GELU(),nn.Linear(32,32));self.key=nn.Linear(32,32);self.value=nn.Linear(32,32)
    if kind=='proposed':self.gate=nn.Sequential(nn.Linear(87,32),nn.Sigmoid())
    self.head=nn.Sequential(nn.Linear(84,32),nn.GELU(),nn.Linear(32,1))
  nn.init.normal_(self.head[-1].weight,std=.01);nn.init.zeros_(self.head[-1].bias)
 def forward(self,g,r,calendar):
  z=self.gauge(g)
  if self.kind=='gauge_tcn':return self.head(torch.cat([z,calendar],-1))
  if self.kind=='regional_tcn':
   reg=regional_features(r);return self.head(torch.cat([z,self.rain_tcn(reg),calendar],-1))
  tokens=self.image(r)
  if self.kind=='cnn_tcn_concat':return self.head(torch.cat([z,self.rain_tcn(tokens.mean(2)),calendar],-1))
  tokens=(tokens+self.time+self.region).flatten(1,2);z=z[:,None].expand(-1,3,-1);h=self.horizon.weight[None].expand(len(g),-1,-1);cal=calendar[:,None].expand(-1,3,-1)
  meta=torch.stack([g[:,-1,1],g[:,-1,2],g[:,:,1].mean(1)],-1)[:,None].expand(-1,3,-1)
  qin=torch.cat([z,cal],-1) if self.kind=='plain_attention' else torch.cat([z,h,cal],-1)
  if self.kind in ['proposed','no_gate']:qin=torch.cat([qin,meta],-1)
  q=self.query(qin);att=torch.softmax(q@self.key(tokens).transpose(1,2)/(32**.5),-1);ctx=att@self.value(tokens)
  if self.kind=='proposed':ctx=ctx*self.gate(torch.cat([z,ctx,h,meta,cal],-1))
  return self.head(torch.cat([z,ctx,h,cal],-1)).squeeze(-1)
def apply_outage(g,steps):
 # Vectorized causal fill; avoids host/GPU synchronizations for each missingness group.
 t=g.shape[1];cut=t-steps[:,None];pos=torch.arange(t,device=g.device)[None,:];missing=pos>=cut
 source=(t-steps-1).clamp(0,t-1)[:,None]
 base=g[:,:,0].gather(1,source);base_age=g[:,:,2].gather(1,source)
 level=torch.where(missing,base,g[:,:,0]);mask=torch.where(missing,torch.zeros_like(g[:,:,1]),g[:,:,1])
 age=torch.where(missing,base_age+(pos-cut+1).clamp_min(0)*6/168,g[:,:,2])
 return torch.stack([level,mask,age],-1)
