import numpy as np
from PIL import Image
def read_raster(path):
    with Image.open(path) as im:
        assert im.size==(15,20)
        assert np.allclose(im.tag_v2[33550][:2],[.1,.1])
        assert np.allclose(im.tag_v2[33922][3:5],[107.5,15.5])
        if im.tag_v2.get(324)==(0,) and im.tag_v2.get(325)==(0,):
            a=np.full((20,15),float(str(im.tag_v2.get(42113,'0')).strip('\x00')),np.float32)
        else:a=np.asarray(im,dtype=np.float32)
        valid=np.isfinite(a)&(a>=0)&(a<1e20)
        if 42113 in im.tag_v2:valid&=a!=float(str(im.tag_v2[42113]).strip('\x00'))
        return np.where(valid,a,np.nan)
