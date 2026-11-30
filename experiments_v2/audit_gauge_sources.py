"""Development-only source agreement audit; no held-out values inspected."""
from pathlib import Path
import json
import numpy as np,pandas as pd
B=Path(__file__).resolve().parent;ss={};metadata={}
for source in ['manual','telemetry']:
 rows=[]
 for yr in [2023,2024]:
  j=json.load(open(B/'raw'/f'{source}_{yr}.json'));metadata[f'{source}_{yr}']={k:j[k] for k in ['LocationIdentifier','Parameter','Label']};rows.extend((pd.Timestamp(p['Timestamp']),p['Value']['Numeric']) for p in j['Points'])
 s=pd.DataFrame(rows,columns=['time',source]);s.time=pd.to_datetime(s.time,utc=True);ss[source]=s.drop_duplicates('time').set_index('time')[source]
x=pd.concat(ss,axis=1,sort=True).dropna();x=x[(x.index<'2025-01-01')&(x.manual>0)&(x.telemetry>0)];diff=x.manual-x.telemetry
result={'period':'2023–2024 development only','source_metadata':metadata,'matched_positive_observations':len(x),'correlation':float(x.corr().iloc[0,1]),'mean_manual_minus_telemetry_m':float(diff.mean()),'median_absolute_difference_m':float(abs(diff).median()),'p95_absolute_difference_m':float(abs(diff).quantile(.95)),'interpretation':'Same station and parameter labels; sources have nonzero offsets and are not interchangeable. The revised experiment uses manual observations consistently across all partitions. Source agreement does not establish absolute datum accuracy.'}
(B/'results/gauge_source_agreement.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
