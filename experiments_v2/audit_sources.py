from pathlib import Path
import json,pandas as pd,numpy as np
B=Path(__file__).resolve().parent;report={}
def series(kind,year):
 j=json.load(open(B/'raw'/f'{kind}_{year}.json'));a=pd.DataFrame([{'t':p['Timestamp'],'v':p['Value']['Numeric']} for p in j['Points']]);a['t']=pd.to_datetime(a.t,utc=True);return a.set_index('t').v.sort_index(),j
for year in [2023,2024,2025]:
 t,j=series('telemetry',year);m,_=series('manual',year)
 entry={'monthly_telemetry_timestamps':t.resample('MS').count().to_dict(),'duplicates':int(t.index.duplicated().sum()),'approvals':j.get('Approvals'),'notes':j.get('Notes')}
 entry['monthly_telemetry_timestamps']={str(k):int(v) for k,v in entry['monthly_telemetry_timestamps'].items()}
 if year<2025:
  aligned=pd.concat([t[~t.index.duplicated()].rename('telemetry'),m[~m.index.duplicated()].rename('manual')],axis=1).dropna()
  entry.update({'range_m':[float(t.min()),float(t.max())],'manual_range_m':[float(m.min()),float(m.max())],'manual_matched_n':len(aligned),'telemetry_minus_manual_median_m':float((aligned.telemetry-aligned.manual).median()),'manual_difference_mae_m':float(abs(aligned.telemetry-aligned.manual).mean()),'correlation':float(aligned.telemetry.corr(aligned.manual))})
 report[str(year)]=entry
(B/'data/source_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
