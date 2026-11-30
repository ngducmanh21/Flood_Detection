"""Matched staged ablation: remove dynamic rainfall information."""
from models_staged import StagedForecast
class StagedNoRain(StagedForecast):
 def forward(self,g,r,calendar):
  constant=r.clone();constant[:,:,0]=0
  return super().forward(g,constant,calendar)
