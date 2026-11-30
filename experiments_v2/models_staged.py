"""Validation-motivated staged candidate, registered before any test scoring."""
import torch
from torch import nn
from models import ForecastNet
class StagedForecast(nn.Module):
 def __init__(self,base_state=None):
  super().__init__();base=ForecastNet('gauge_tcn')
  if base_state is not None:base.load_state_dict(base_state)
  self.base_head=base.head
  self.fusion=ForecastNet('proposed');self.fusion.gauge=base.gauge
  for p in self.fusion.gauge.parameters():p.requires_grad_(False)
  for p in self.base_head.parameters():p.requires_grad_(False)
  nn.init.normal_(self.fusion.head[-1].weight,std=.001)
  nn.init.zeros_(self.fusion.head[-1].bias)
 def train(self,mode=True):
  super().train(mode);self.fusion.gauge.eval();self.base_head.eval();return self
 def forward(self,g,r,calendar):
  z=self.fusion.gauge(g)
  base=self.base_head(torch.cat([z,calendar],-1))
  return base+self.fusion(g,r,calendar)
