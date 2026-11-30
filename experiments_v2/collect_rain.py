from pathlib import Path
from urllib.request import urlopen,Request
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor,as_completed
import json,time,hashlib,sys,io
import pandas as pd,numpy as np
from PIL import Image
B=Path(__file__).resolve().parent;C=B/'raw/rain_catalog';C.mkdir(exist_ok=True);R=B/'raw/rain_6h';R.mkdir(exist_ok=True)
BASE='https://gis.earthdata.nasa.gov/portal/rest/services/GESDISC/GPM_3IMERGHHE/ImageServer'
def fetch(url):
 for n in range(4):
  try:
   with urlopen(Request(url,headers={'User-Agent':'FloodResearchAudit/2.0'}),timeout=90) as r:raw=r.read()
   if raw[:1]==b'{':
    j=json.loads(raw)
    if 'error' in j:raise RuntimeError(j['error'])
   return raw
  except Exception:
   if n==3:raise
   time.sleep(2**n)
months=list(pd.date_range('2023-01-01','2024-12-01',freq='MS'))+list(pd.date_range('2025-06-01','2025-09-01',freq='MS'))
def catalog(start):
 key=start.strftime('%Y%m');path=C/(key+'.json');end=start+pd.offsets.MonthBegin(1)
 if path.exists():return json.loads(path.read_text())
 records=[]
 for offset in [0,1000]:
  q={'f':'json','where':f"stdtime >= timestamp '{start:%Y-%m-%d} 00:00:00' AND stdtime < timestamp '{end:%Y-%m-%d} 00:00:00'",'outFields':'objectid,stdtime,name','orderByFields':'stdtime ASC','returnGeometry':'false','resultOffset':offset,'resultRecordCount':1000}
  j=json.loads(fetch(BASE+'/query?'+urlencode(q)));records.extend(x['attributes'] for x in j.get('features',[]))
 records.sort(key=lambda x:x['stdtime']);assert len(records)==int((end-start).total_seconds()/1800),(key,len(records));path.write_text(json.dumps(records));return records
records=[]
with ThreadPoolExecutor(max_workers=3) as ex:
 for f in as_completed([ex.submit(catalog,s) for s in months]):records.extend(f.result())
lookup={x['stdtime']//1000:x for x in records};print('Catalog verified:',len(records),'half-hour records',flush=True)
ends=list(pd.date_range('2023-01-01T08:00:00Z','2024-12-31T20:00:00Z',freq='6h'))+list(pd.date_range('2025-06-23T20:00:00Z','2025-09-29T20:00:00Z',freq='6h'))
old=json.load(open(B.parent/'experiments/data/manifest.json')) if (B.parent/'experiments/data/manifest.json').exists() else {'records':[]};oldlookup={x['stdtime']//1000:B.parent/x['path'] for x in old['records']};sys.path.insert(0,str(B.parent/'experiments'));
if oldlookup:
 from prepare_month import read_raster

def one(end):
 stamp=int(end.timestamp());times=list(range(stamp-21600,stamp,1800));rec=[lookup[t] for t in times];name=end.strftime('%Y%m%dT%H%MZ');path=R/(name+'.npy')
 checkfile=path.with_suffix('.qc.json')
 # Previously cached all-zero arrays are rechecked against the GeoTIFF NoData metadata.
 needs_check=path.exists() and not checkfile.exists() and not np.any(np.load(path))
 if not path.exists() or needs_check:
  provenance={'decoder_version':2}
  if all(t in oldlookup for t in times):
   a=np.stack([read_raster(oldlookup[t]) for t in times]).sum(0)*.5;provenance['source']='validated_individual_halfhours'
  else:
   q={'f':'image','bbox':'107.5,13.5,109,15.5','bboxSR':4326,'imageSR':4326,'size':'15,20','format':'tiff','pixelType':'F32','interpolation':'RSP_NearestNeighbor','mosaicRule':json.dumps({'mosaicMethod':'esriMosaicLockRaster','lockRasterIds':[x['objectid'] for x in rec],'mosaicOperation':'MT_MEAN'}),'renderingRule':json.dumps({'rasterFunction':'None'})}
   raw=fetch(BASE+'/exportImage?'+urlencode(q))
   with Image.open(io.BytesIO(raw)) as im:
    assert im.size==(15,20);assert np.allclose(im.tag_v2[33550][:2],[.1,.1]);assert np.allclose(im.tag_v2[33922][3:5],[107.5,15.5])
    provenance['nodata']=str(im.tag_v2.get(42113))
    provenance['sparse']=im.tag_v2.get(324)==(0,) and im.tag_v2.get(325)==(0,)
    if provenance['sparse']:a=np.full((20,15),float(str(im.tag_v2.get(42113,'0')).strip('\x00')),np.float32)
    else:a=np.asarray(im,dtype=np.float32).copy()
    nodata=im.tag_v2.get(42113)
    if nodata is not None:a[a==float(str(nodata).strip('\x00'))]=np.nan
    a*=6
  assert np.isfinite(a).all() and (a>=0).all() and (a<1e5).all(),name
  tmp=path.with_suffix('.tmp');tmp.write_bytes(b'')
  with tmp.open('wb') as f:np.save(f,a.astype(np.float32))
  tmp.replace(path);checkfile.write_text(json.dumps(provenance))
 return {'end_utc':str(end),'end_seconds':stamp,'path':str(path.relative_to(B)),'raster_ids':[x['objectid'] for x in rec],'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
results=[];errors=[];start=time.time()
with ThreadPoolExecutor(max_workers=12) as ex:
 for i,f in enumerate(as_completed([ex.submit(one,t) for t in ends]),1):
  try:results.append(f.result())
  except Exception as e:errors.append(str(e))
  if i%100==0:print(i,'/',len(ends),'errors',len(errors),'elapsed',round(time.time()-start),flush=True)
manifest={'source':BASE,'aggregation':'mean rates of twelve half-hour rasters x 6 hours','bbox':[107.5,13.5,109,15.5],'is_delineated_catchment':False,'records':sorted(results,key=lambda x:x['end_seconds']),'errors':errors}
(B/'rain_manifest.json').write_text(json.dumps(manifest,indent=2));print('Finished',len(results),'errors',errors[:10],flush=True)
assert not errors
