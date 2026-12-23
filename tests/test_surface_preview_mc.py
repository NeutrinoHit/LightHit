"""Positive collision-prefix identities, including first-entry killing."""
import numpy as np
import pytest
from numba import njit
from lighthit.muon._surface_preview_mc import first_tail,positive_multiple_cell


@njit
def isotropic_tail(dx,dy,dz,sx,sy,sz,band,arguments,out):
    out[:]=0.;out[0]=1.;out[3]=1/3;out[5]=1/3


def test_unbounded_neumann_sum_of_constant_isotropic_field():
    mean,se=positive_multiple_cell(50000,14,(0.,0.),(3.2,3.2),0.,.9,
        np.array([1.,1.]),np.array([.2,.1]),np.array([1.,.3]),np.array([1.,.8]),isotropic_tail,())
    expected=.2/(1-.2)+.3*.1/(1-.1)
    assert abs(mean[0]-expected)<5*se[0]
    np.testing.assert_allclose(mean[[3,5]],mean[0]/3,rtol=2*50000*np.finfo(float).eps)


def test_first_entry_kills_prefix_before_second_collision():
    R=.216;distance=3.2;mu=1.;albedo=.2
    mean,se=positive_multiple_cell(50000,37,(0.,0.),(distance,distance),R,.9,
        np.array([mu]),np.array([mu*albedo]),np.ones(1),np.ones(1),isotropic_tail,(),fixed_prefix=1)
    expected=albedo*(-np.expm1(-mu*(distance-R)))
    assert abs(mean[0]-expected)<5*se[0]


def test_preview_cell_crossing_glass_counts_interior_samples_as_zero():
    """Only the outer half of this axial cell can emit into water."""
    # The centre is behind the emitter. A forward flight cannot cross
    # the sphere. Unit extinction and half scattering give albedo 0.5.
    radius = 0.2  # Use the synthetic glass radius in metres.
    mean, error = positive_multiple_cell(
        10000, 37, (0., 0.), (-2 * radius, 0.), radius, 0.,
        np.ones(1), np.array([0.5]), np.ones(1), np.ones(1), isotropic_tail, (), fixed_prefix=1)
    # A fixed seed makes the sample reproducible. Ten thousand draws give
    # about one percent relative precision. Allow five standard errors.
    assert abs(mean[0] - 0.5 * 0.5) < 5 * error[0]


def test_collision_between_the_glass_and_the_first_row_reads_the_first_row():
    # q_0 = 1 + ln(r/r_0)/ln(r_1/r_0) in the tables: 1 at the first row r_0 = 1.001 R
    # and in the layer below it, so T_0 is the scale mu_s exp(-mu_t (r - R))/r there
    R,mu,ms=0.2,0.05,0.03
    rows=np.array([1.001*R,10.])
    tables=np.zeros((1,2,2,10)); tables[:,0,:,0]=1.; tables[:,1,:,0]=2.
    arguments=(R,0.9,np.log(rows),tables,tables,np.array([mu]),np.array([ms]),np.array([0.22]))
    out=np.empty(10)
    for r in (R,1.0005*R,rows[0]):
        first_tail(r,0.,0.,0.,0.,1.,0,arguments,out)
        assert out[0]==pytest.approx(ms*np.exp(-mu*(r-R))/r,rel=1e-12)
    for r in (0.999*R,10.1):
        with pytest.raises(ValueError,match='wider Q1 charge table'):
            first_tail(r,0.,0.,0.,0.,1.,0,arguments,out)
