from pathlib import Path
from urllib.request import urlopen,Request
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor,as_completed
import json,hashlib,time
B=Path(__file__).resolve().parent;R=B/'raw';R.mkdir(exist_ok=True)
BASE='https://timeseries.api.mrcmekong.org/api/v1/ts/data/timeSeriesCorrectedData/'
series={'telemetry':'789c98d7d59448138e1768a2b8ff7775','manual':'0b08d3d945e74aadae5a21c9b91ba4f9','rain':'eae2e591277f415cbd5cb336cc351543'}
jobs=[(kind,year) for kind in ['telemetry','manual','rain'] for year in [2023,2024,2025]]
def one(kind,year):
 p=R/f'{kind}_{year}.json';url=BASE+series[kind]+'?'+urlencode({'sd':f'{year}-01-01T00:00:00Z','ed':f'{year+1}-01-01T00:00:00Z'})
 if not p.exists():
  for attempt in range(3):
   try:
    with urlopen(Request(url,headers={'User-Agent':'FloodResearchAudit/2.0'}),timeout=90) as resp:raw=resp.read()
    j=json.loads(raw);assert 'Points' in j,j.keys();p.write_bytes(raw);break
   except Exception:
    if attempt==2:raise
    time.sleep(2)
 j=json.loads(p.read_bytes());return {'kind':kind,'year':year,'path':str(p.relative_to(B)),'count':len(j['Points']),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'url':url}
results=[]
with ThreadPoolExecutor(max_workers=3) as ex:
 for f in as_completed([ex.submit(one,*x) for x in jobs]):
  r=f.result();results.append(r);print(r['kind'],r['year'],r['count'],flush=True)
(B/'gauge_manifest.json').write_text(json.dumps(results,indent=2))
