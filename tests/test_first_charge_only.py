"""Stationary q1 at the first glass entry preserves directional physics and ignores source clocks."""
from dataclasses import replace
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from lighthit.model import SpectralMedium,DetectorArray
from lighthit.receiver import SphereSurface
from lighthit.receiver_geometry import ReceiverGeometry,ReceiverGeometryConfig
from lighthit import SpectralLightElements,KernelConfig
from lighthit.transport import TransportKernel
from lighthit.prompt import PromptConfig
from lighthit.muon.first_charge_only import first_scattering_charge_only
from lighthit.muon.muon_integral import order1_integrals


RADIUS=.216


@pytest.fixture(scope='module')
def tables(tmp_path_factory):
    """First-entry geometry of the glass sphere for OMs 5 to 120 m from the source."""
    root=tmp_path_factory.mktemp('first-charge-only')
    ReceiverGeometry.build(radii_unit=np.geomspace(5.,120.,48)/RADIUS,g=.9,max_excess_unit=4000.,
        config=ReceiverGeometryConfig(hit_nodes=17,miss_nodes=65,path_grid_nodes=257,path_nodes=128)
        ).save(root/'geometry')
    return root


@pytest.fixture
def case(tables):
    def make():
        return _case(tables)
    return make


def _case(tables):
    medium=SpectralMedium(np.array([350.,610.]),np.array([.05,.05]),np.array([.015,.015]),np.array([1.34,1.34]),np.array([1.37,1.37]),g=.9)
    detector=DetectorArray(np.array([[30.,0.,0.],[10.,0.,25.],[50.,0.,-20.]]),
        np.tile([0.,0.,-1.],(3,1)),np.pi*RADIUS**2,lambda x:1.+.2*x,lambda w:np.ones_like(w),
        receiver_surface=SphereSurface(RADIUS))
    kernel=TransportKernel(medium,detector,KernelConfig(omega_per_ns=np.array([0.]),wavelength_nodes=1,
        relative_time_edges_ns=np.arange(-60.,745.,5.),cache_policy='require',first_entry_tables=tables))
    source=SpectralLightElements(np.array([[0.,0.,-40.]]),np.array([[0.,0.,1.]]),np.array([20.]),
        np.array([20.]),np.array([-20./.95**2]),np.array([.95]),np.array([0.]),np.array([20/.28]),
        np.array([0]),np.array([0]),cone_model='spectral')
    return kernel,source


def test_stationary_directional_charge_matches_time_transport(case):
    kernel,source=case();config=PromptConfig(element_method='segment',screen=False)
    q,meta=first_scattering_charge_only(kernel,source,config=config)
    expected,bins,_=order1_integrals(kernel,source,time_origin_ns=np.zeros(3),config=config)
    np.testing.assert_allclose(q,expected,rtol=3e-3,atol=1e-16)
    assert meta['computed_bins'] is False
    assert np.all(q>0)


def test_charge_independent_of_emission_clock_and_time_window(case):
    kernel,source=case();q,_=first_scattering_charge_only(kernel,source)
    changed=replace(source,start_ns=source.start_ns+4321.,end_ns=source.end_ns+5555.)
    kernel.config=replace(kernel.config,relative_time_edges_ns=np.array([-1.,0.,1.]))
    other,_=first_scattering_charge_only(kernel,changed)
    np.testing.assert_array_equal(q,other)


def test_true_beta_threshold_no_artificial_light(case):
    kernel,source=case();dark=replace(source,beta=np.array([.7]),coefficient2=-source.coefficient0/.7**2)
    q,meta=first_scattering_charge_only(kernel,dark)
    np.testing.assert_array_equal(q,np.zeros(3));assert not meta['wavelengths']


def test_zero_scattering_has_exactly_zero_first_order(case):
    kernel,source=case()
    kernel.medium=replace(kernel.medium,scattering_per_m=np.zeros(2))
    q,meta=first_scattering_charge_only(kernel,source)
    np.testing.assert_array_equal(q,np.zeros(3));assert not meta['wavelengths']
    q,b,_=order1_integrals(kernel,source,time_origin_ns=np.zeros(3))
    np.testing.assert_array_equal(q,np.zeros(3));np.testing.assert_array_equal(b,0.)


def test_uniform_segmentation_preserves_stationary_response(case):
    kernel,source=case();q,_=first_scattering_charge_only(kernel,source)
    parts=SpectralLightElements(np.array([[0.,0.,-40.],[0.,0.,-30.]]),np.tile([0.,0.,1.],(2,1)),np.array([10.,10.]),
        np.array([10.,10.]),np.array([-10./.95**2,-10./.95**2]),np.array([.95,.95]),np.array([0.,10/.28]),
        np.array([10/.28,20/.28]),np.array([0,1]),np.array([0,0]),cone_model='spectral')
    qp,_=first_scattering_charge_only(kernel,parts)
    np.testing.assert_allclose(q,qp,rtol=3e-3,atol=1e-16)


def test_charge_is_the_sum_over_wavelength_nodes_of_the_node_charges(case):
    kernel,source=case()
    q,meta=first_scattering_charge_only(kernel,source)
    assert len(meta['wavelengths'])==meta['wavelength_nodes']==1 and meta['receivers']==3
    assert meta['computed_order']==1 and meta['source_grouping'] is False


def test_dark_node_and_closed_cone_helpers():
    from lighthit.muon.muon_integral import elements_with_open_cone as _elements_with_open_cone,node_is_dark as _node_is_dark
    tables=dict(mus=np.array([.02,0.,.02,.02]),s0w=np.array([1.,1.,0.,0.]),s2w=np.array([1.,1.,0.,1.]))
    assert [_node_is_dark(tables,b) for b in range(4)]==[False,True,True,False]
    source=SpectralLightElements(np.zeros((2,3)),np.tile([0.,0.,1.],(2,1)),np.ones(2),np.ones(2),
        -np.ones(2),np.array([.7,.95]),np.zeros(2),np.ones(2),np.arange(2),np.arange(2),cone_model='spectral')
    assert _elements_with_open_cone(source,1.34).beta.tolist()==[.95]
    assert _elements_with_open_cone(source,1.34).cone_model=='frozen'
    assert _elements_with_open_cone(source,1.0) is None


def test_wrong_input_is_refused_with_the_received_values(case):
    kernel,source=case()
    with pytest.raises(ValueError,match='spectral cones'):
        first_scattering_charge_only(kernel,replace(source,cone_model='frozen'))
    with pytest.raises(ValueError,match="screen=True"):
        first_scattering_charge_only(kernel,source,config=PromptConfig(element_method='segment',screen=True))


def test_the_charge_is_computed_from_several_python_threads(tables):
    """The table builders do this with one Numba thread; the answers are those of one call after another."""
    code = """
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from lighthit.muon.first_charge_only import first_scattering_charge_only
from test_first_charge_only import _case

kernel, source = _case(sys.argv[1])
alone = first_scattering_charge_only(kernel, source).charge_pe
with ThreadPoolExecutor(4) as pool:
    together = list(pool.map(lambda _: first_scattering_charge_only(kernel, source).charge_pe, range(64)))
assert alone.sum() > 0
for charge_pe in together:
    np.testing.assert_array_equal(charge_pe, alone)
"""
    subprocess.run([sys.executable, "-c", code, str(tables)], check=True, cwd=Path(__file__).parent,
                   env=dict(os.environ, NUMBA_NUM_THREADS="1"))
