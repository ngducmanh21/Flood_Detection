from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
import json,sys,numpy as np
B=Path(__file__).resolve().parent
from raster_io import read_raster
m=json.load(open(B/'raw/aggregation_validation/manifest.json'));recs=m['records'];a=np.stack([read_raster(B/r['path']) for r in recs]);expected=a.mean(0)*6
params={'f':'image','bbox':'107.5,13.5,109,15.5','bboxSR':4326,'imageSR':4326,'size':'15,20','format':'tiff','pixelType':'F32','interpolation':'RSP_NearestNeighbor','mosaicRule':json.dumps({'mosaicMethod':'esriMosaicLockRaster','lockRasterIds':[r['objectid'] for r in recs],'mosaicOperation':'MT_MEAN'}),'renderingRule':json.dumps({'rasterFunction':'None'})}
u=m['service']+'/exportImage?'+urlencode(params)
p=B/'data/aggregation_test.tif'
if not p.exists() or '--refresh' in sys.argv:
 with urlopen(u,timeout=60) as r:p.write_bytes(r.read())
actual=read_raster(p)*6
out={'n_halfhour_images':12,'max_abs_difference_mm':float(abs(actual-expected).max()),'expected_max_mm':float(expected.max()),'method':'Mosaic mean of 12 half-hour precipitation rates, multiplied by 6 hours'}
assert np.allclose(actual,expected,atol=.0001),out
(B/'data/aggregation_check.json').write_text(json.dumps(out,indent=2));print(out)
