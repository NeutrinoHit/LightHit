"""Finite radial importance quadrature preserves photons and old moments."""
import numpy as np
import pytest
from scipy.special import erfcx
from lighthit._receiver_screening import GAUSS_ETA,GAUSS_WEIGHTS,inverse_angle_rule,radial_rule


def test_finite_radial_rule_preserves_mass_and_second_moment():
    rule=inverse_angle_rule(eta=GAUSS_ETA,weight=GAUSS_WEIGHTS)
    for u,v,a,b,cap in [(0.,0.,.03**2,.03**2,.008),(.02,.01,.03**2,.01**2,.008),
                        (0.,0.,.03**2,0.,.008),(.4,.2,.03**2,.02**2,.008),(0.,0.,0.,0.,.01)]:
        nodes=radial_rule(u=u,v=v,var_u=a,var_v=b,cap=cap,tangent=rule.tangent,weighted_sec2=rule.weighted_sec2)
        p0,t0,p1,t1=nodes.p0,nodes.theta0,nodes.p1,nodes.theta1
        assert p0>=0 and p1>=0 and 0<=t0<=np.pi and 0<=t1<=np.pi
        np.testing.assert_allclose(p0+p1,1.,rtol=2e-12,atol=1e-14)
        np.testing.assert_allclose(p0*t0*t0+p1*t1*t1,u*u+v*v+a+b,rtol=2e-10,atol=1e-14)


def test_isotropic_importance_moment_matches_analytic_rayleigh_mean():
    rule=inverse_angle_rule(eta=GAUSS_ETA,weight=GAUSS_WEIGHTS);sigma=.03;cap=.008
    nodes=radial_rule(u=0.,v=0.,var_u=sigma*sigma,var_v=sigma*sigma,cap=cap,tangent=rule.tangent,weighted_sec2=rule.weighted_sec2)
    p0,t0,p1,t1=nodes.p0,nodes.theta0,nodes.p1,nodes.theta1
    actual=p0/np.hypot(t0,cap)+p1/np.hypot(t1,cap)
    expected=np.sqrt(np.pi/2)/sigma*erfcx(cap/(np.sqrt(2)*sigma))
    np.testing.assert_allclose(actual,expected,rtol=2e-8)


@pytest.mark.xfail(strict=True, reason="A nonpositive scale silently substitutes an axis node")
def test_radial_rule_rejects_a_negative_variance():
    rule = inverse_angle_rule(eta=GAUSS_ETA, weight=GAUSS_WEIGHTS)
    with pytest.raises(ValueError):
        radial_rule(
            u=0.0, v=0.0, var_u=-1.0, var_v=0.0, cap=0.1,
            tangent=rule.tangent, weighted_sec2=rule.weighted_sec2,
        )
