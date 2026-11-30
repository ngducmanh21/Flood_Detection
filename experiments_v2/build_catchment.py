from pathlib import Path
import json,hashlib,zipfile
import geopandas as gpd,numpy as np
from shapely.geometry import Point,box,mapping
from shapely.ops import unary_union
from pyproj import Geod
B=Path(__file__).resolve().parent;z=B/'raw/hydrobasins/asia_level12.zip';folder=z.parent/'level12'
if not z.exists():
 from urllib.request import urlretrieve
 z.parent.mkdir(parents=True,exist_ok=True)
 urlretrieve('https://data.hydrosheds.org/file/hydrobasins/standard/hybas_as_lev12_v1c.zip',z)
if not folder.exists():
 folder.mkdir()
 with zipfile.ZipFile(z) as a:a.extractall(folder)
shp=next(folder.glob('*.shp'));g=gpd.read_file(shp,bbox=(106,12,110,17));p=Point(108.0342331,14.34708023);inside=g[g.geometry.covers(p)]
print('Station polygon',inside.drop(columns='geometry').to_dict('records'),flush=True)
assert len(inside)==1
key=int(inside.iloc[0].HYBAS_ID);children={}
for _,row in g.iterrows():children.setdefault(int(row.NEXT_DOWN),[]).append(int(row.HYBAS_ID))
seen={key};todo=[key]
while todo:
 n=todo.pop()
 for c in children.get(n,[]):
  if c not in seen:seen.add(c);todo.append(c)
up=g[g.HYBAS_ID.isin(seen)];poly=unary_union(up.geometry);crop=box(107.5,13.5,109,15.5);geod=Geod(ellps='WGS84');area=lambda geom:abs(geod.geometry_area_perimeter(geom)[0])/1e6
weights=np.zeros((20,15),np.float32)
for row in range(20):
 for col in range(15):
  cell=box(107.5+col*.1,15.5-(row+1)*.1,107.5+(col+1)*.1,15.5-row*.1);inter=poly.intersection(cell)
  if not inter.is_empty:weights[row,col]=area(inter)/area(cell)
report={'source':'HydroBASINS Asia level12 v1c','url':'https://data.hydrosheds.org/file/hydrobasins/standard/hybas_as_lev12_v1c.zip','sha256':hashlib.sha256(z.read_bytes()).hexdigest(),'station_lon_lat':[p.x,p.y],'station_basin_id':key,'upstream_subbasins':len(up),'sum_SUB_AREA_km2':float(up.SUB_AREA.sum()),'station_UP_AREA_km2':float(inside.iloc[0].UP_AREA),'geodesic_area_km2':area(poly),'crop_coverage_fraction':area(poly.intersection(crop))/area(poly),'bounds':list(poly.bounds),'nonzero_grid_cells':int((weights>0).sum()),'limitation':'Upstream union to the outlet of the subbasin containing the inventory station point; not DEM delineation snapped to the exact gauge outlet.'}
(B/'data/catchment_audit.json').write_text(json.dumps(report,indent=2));np.save(B/'data/catchment_fraction.npy',weights);(B/'data/catchment.geojson').write_text(json.dumps({'type':'FeatureCollection','features':[{'type':'Feature','properties':{'HYBAS_ID':key},'geometry':mapping(poly)}]}));print(json.dumps(report,indent=2))
