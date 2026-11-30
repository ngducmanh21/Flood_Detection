from models import ForecastNet
from models_staged import StagedForecast
from models_no_rain import StagedNoRain
def make_model(kind):
 if kind=='staged_attention':return StagedForecast()
 if kind=='staged_no_rain':return StagedNoRain()
 return ForecastNet(kind)
