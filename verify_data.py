from pathlib import Path
import json,math
p=Path(__file__).resolve().parent/'dist/assets/data.js';s=p.read_text();d=json.loads(s[len('window.FLOOD_DATA='):-1]);n=len(d['issues']);assert n==360 and len(d['predictions'])==16;count=0
for model,seeds in d['predictions'].items():
 for gap in [0,6,12,24]:
  per_h=[]
  for j,h in enumerate([6,12,24]):
   scores=[]
   for seed,pred in seeds.items():
    values=pred[str(gap)][str(h)];assert len(values)==n and all(math.isfinite(v) for v in values);scores.append(sum(abs(v-d['targets'][i][j]) for i,v in enumerate(values))/n);count+=n
   avg=sum(scores)/len(scores);saved=next(x['mae_m'] for x in d['metrics'] if x['model']==model and x['gap_hours']==gap and x['horizon_hours']==h);assert abs(avg-saved)<1e-6;per_h.append(avg)
  overall=next(x['mae_m'] for x in d['overall'] if x['model']==model and x['gap_hours']==gap);assert abs(sum(per_h)/3-overall)<1e-6
print(f'PASS: {count:,} prediction values, all horizons/outages, per-horizon and overall MAE.')
