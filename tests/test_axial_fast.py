"""The Numba axial-source compiler against its numpy reference AxialSource.of."""
import numpy as np
import pytest
pytest.importorskip('numba')
import lighthit as lh
from lighthit.g4_source import LightElements,SourceContract
from lighthit.axial_source import AxialSource,AxisFrame
from lighthit.axial_fast import compile_axial_source_fast


def event():
    rng=np.random.default_rng(883);n=35
    x=rng.normal(size=(n,3))*[.1,.1,.8]
    u=rng.normal(size=(n,3));u[:,2]+=2;u/=np.linalg.norm(u,axis=1)[:,None]
    h=rng.uniform(.001,.03,n);t=rng.uniform(0,3,n)
    return LightElements(x,u,h,rng.uniform(.1,3,n),rng.uniform(.75,.8,n),t,t+h/.27,
        np.arange(n),np.arange(n),SourceContract(),{'synthetic':True})

@pytest.mark.parametrize('deposit',['linear','nearest'])
@pytest.mark.parametrize('order',[1,2,4])
def test_compiler_matches_original(deposit,order):
    e=event();w=np.array([0,.12,.45]);f=AxisFrame.of(e)
    kw=dict(azimuthal_degree=3,cell_m=.3,frame=f,deposit=deposit,element_order=order)
    old=AxialSource.of(e,8,w,**kw)
    fast=compile_axial_source_fast(e,8,w,chunk=13,**kw)
    assert np.array_equal(old.points_m(),fast.points_m())
    np.testing.assert_allclose(old.channels,fast.channels,rtol=1e-10,atol=1e-11*np.max(np.abs(old.channels)))

def test_axial_only_drops_transverse_zero_cells_without_changing_the_source():
    track=lh.CherenkovTrack([0,0,-2],[0,0,1],4.,beta=.99)
    elements=track.to_elements(step_m=.25).field(0)
    w=np.array([0.,.12,.45]);frame=AxisFrame.of(elements)
    kwargs=dict(azimuthal_degree=0,cell_m=.25,frame=frame,element_order=2)
    full=compile_axial_source_fast(elements,8,w,**kwargs)
    axial=compile_axial_source_fast(elements,8,w,axial_only=True,**kwargs)
    full_scale=np.max(np.abs(full.channels))
    axial_scale=np.max(np.abs(axial.channels))
    full_live=np.max(np.abs(full.channels),axis=(1,2))>1e-13*full_scale
    axial_live=np.max(np.abs(axial.channels),axis=(1,2))>1e-13*axial_scale
    assert len(axial.channels)<len(full.channels)
    np.testing.assert_allclose(full.points_m()[full_live],axial.points_m()[axial_live],
                               rtol=0,atol=1e-12)
    np.testing.assert_allclose(full.channels[full_live],axial.channels[axial_live],
                               rtol=1e-11,atol=1e-12*full_scale)
    assert axial.summary["axial_only"] is True
