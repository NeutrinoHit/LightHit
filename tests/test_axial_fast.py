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


def test_the_recurrence_gives_the_harmonics_and_cones_of_the_numpy_reference():
    """real_harmonics_kept_into and cone_harmonics_fast against scipy (rule: Numba against numpy);
    the kept layout is that of harmonic_layout, and M = L is the full layout."""
    from lighthit._directional_numba import real_harmonics_full_into, real_harmonics_kept_into
    from lighthit.axial_fast import cone_harmonics_fast, harmonic_layout
    from lighthit.axial_source import channel_index, cone_harmonics, real_spherical_harmonics
    rng = np.random.default_rng(4)
    vectors = rng.normal(size=(40, 3))
    vectors[0] = [0.0, 0.0, 2.0]                     # on the pole
    vectors[1] = [0.0, 0.0, -1.0]
    cones = rng.uniform(-1, 1, 40)
    for degree, azimuthal in ((0, 0), (6, 0), (12, 3), (9, 9), (32, 4)):
        layout = harmonic_layout(degree, azimuthal)
        channels = channel_index(degree, azimuthal)
        assert np.array_equal(layout.kept, channels.flat_index)
        assert np.array_equal(np.diff(layout.degree_start), np.bincount(channels.degree))
        out = np.empty((len(vectors), len(layout.kept)))
        for i, (x, y, z) in enumerate(vectors):
            real_harmonics_kept_into(x=x, y=y, z=z, degree=degree,
                                     max_m=min(degree, azimuthal), out=out[i],
                                     recurrence_a=layout.recurrence_a,
                                     recurrence_b=layout.recurrence_b)
        np.testing.assert_allclose(out, real_spherical_harmonics(degree, vectors, azimuthal),
                                   rtol=1e-12, atol=1e-13)
        common = dict(local_directions=vectors, cone_cosine=cones, azimuthal_degree=azimuthal)
        np.testing.assert_allclose(cone_harmonics_fast(degree, **common),
                                   cone_harmonics(degree, **common), rtol=1e-12, atol=1e-13)
        full = np.empty((len(vectors), (degree + 1) ** 2))
        for i, (x, y, z) in enumerate(vectors):
            real_harmonics_full_into(x=x, y=y, z=z, degree=degree, out=full[i])
        assert np.array_equal(full[:, layout.kept], out)       # tables and on the way: same bits
