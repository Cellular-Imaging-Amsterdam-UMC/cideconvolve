import numpy as np
import tifffile
from pathlib import Path
import pytest
from cideconvolve_io.streaming import (BioImageRegionSource, InMemoryRegionSource,
    InMemoryPyramidSink, deconvolve_streaming, suggest_streaming_tile_size)

def test_bounded_tiled_tiff(tmp_path):
    a=np.arange(2*3*257*2161,dtype=np.uint16).reshape(2,3,257,2161)
    f=tmp_path/"test.ome.tif"
    tifffile.imwrite(f,a,metadata={"axes":"CZYX"},tile=(128,128),compression="zstd",photometric="minisblack")
    src=BioImageRegionSource(f)
    assert src._native_axes=="CZYX"
    src._img=None
    sample=src.read_region(t=0,c=1,z=slice(1,3),y=slice(90,194),x=slice(149,2117))
    np.testing.assert_array_equal(sample,a[1,1:3,90:194,149:2117])

def test_fallback_keeps_halo_and_all_pixels():
    a=np.arange(601*2351,dtype=np.float32).reshape(1,1,1,601,2351)
    src=InMemoryRegionSource([a[0,0]])
    out=InMemoryPyramidSink(a.shape)
    sizes=[]
    def solver(tile,psf,c):
        sizes.append(tile.shape)
        if max(tile.shape)>790: raise RuntimeError("CUDA out of memory")
        return tile+3
    summary=deconvolve_streaming(src,out,psf_for_channel=lambda c:np.ones((65,65)),deconvolve_tile=solver,
         tile_yx=(2048,2048),max_input_xy=2048,build_pyramids=False)
    assert summary["memory_retries"]>0
    assert max(map(max,sizes))<=2048
    np.testing.assert_array_equal(out.data,a+3)
    assert suggest_streaming_tile_size(a.shape,memory_budget_bytes=32*1024**2)<1024

def test_other_errors_fail_immediately():
    a=np.zeros((1,1,1,600,700),np.float32)
    def fail(*args):raise RuntimeError("invalid calibration")
    with pytest.raises(RuntimeError,match="invalid calibration"):
        deconvolve_streaming(InMemoryRegionSource([a[0,0]]),InMemoryPyramidSink(a.shape),
            psf_for_channel=lambda c:np.ones((1,1)),deconvolve_tile=fail,max_input_xy=2048)
