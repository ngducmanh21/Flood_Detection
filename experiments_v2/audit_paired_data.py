from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
B=Path(__file__).resolve().parent
manifest=json.load(open(B/'rain_manifest.json'));assert not manifest['errors'];records={x['end_seconds']:x for x in manifest['records']};raw={}
for yr in [2023,2024,2025]:
 j=json.load(open(B/'raw'/f'manual_{yr}.json'));assert j['LocationIdentifier']=='VN_440201_[Kontum]'
 for x in j['Points']:raw[int(pd.Timestamp(x['Timestamp']).timestamp())]=x['Value']['Numeric']
checked=0;report={}
for part in ['development','locked_test']:
 d=dict(np.load(B/'data'/f'{part}_paired.npz'));assert d['rain'].shape==(len(d['target']),28,1,12,5)
 assert np.isfinite(d['gauge']).all() and np.isfinite(d['rain']).all() and (d['rain']>=0).all()
 assert (d['rain_end_seconds'][:,-1]+14400==d['issue_seconds']).all()
 assert (np.diff(d['rain_end_seconds'],axis=1)==21600).all()
 for i,t in enumerate(d['issue_seconds']):
  for j,rt in enumerate(d['rain_end_seconds'][i]):
   record=records[int(rt)];p=B/record['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==record['sha256'];a=np.load(p)[5:17,4:9];assert np.array_equal(a,d['rain'][i,j,0]);checked+=1
  for k,h in enumerate([6,12,24]):assert np.isclose(d['target'][i,k],raw[int(t+h*3600)],atol=1e-6)
 report[part]={'origins':len(d['target']),'source_image_matches':int(len(d['target'])*28),'observed_targets_checked':int(d['target'].size)}
report['status']='pass';report['scope']='Structural source alignment only; no test value distribution or forecast score inspected.'
(B/'results/paired_data_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
