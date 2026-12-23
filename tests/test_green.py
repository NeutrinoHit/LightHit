from dataclasses import replace
import numpy as np
import lighthit as lh
import pytest
from scipy.integrate import quad
from lighthit import Medium, synthetic_medium, SolverSettings, PointGreenSolver


FAST = SolverSettings(scattering_degree=16, spatial_degree=72, k_max_per_m=3.0,
                      k_panel_per_m=0.05, k_order=8)


def test_rotation_and_source_linearity_and_time_shift():
    m=synthetic_medium(); solver=PointGreenSolver(m, FAST)
    omega=np.array([0,.03,.1]); r=np.array([8.,3.,6.]); s=np.array([0.,0.,1.])
    Q=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
    a=solver.solve(omega,r,direction=s)
    b=solver.solve(omega,Q@r,direction=Q@s,photons=7,emission_time_ns=9)
    np.testing.assert_allclose(b.components,7*a.components*np.exp(1j*omega*9)[:,None,None],rtol=1e-12,atol=1e-14)
    assert np.all(a.components[:,:,0]==0)


def test_batch_observations_match_separate_calls():
    solver=PointGreenSolver(synthetic_medium(),FAST)
    r=np.array([[8,0,6],[10,0,0.]])
    batch=solver.solve([0,.06],r)
    for d in range(2):
        single=solver.solve([0,.06],r[d])
        np.testing.assert_allclose(batch.components[:,d],single.components[:,0],rtol=1e-12,atol=1e-14)


def test_ballistic_isotropic_charge_and_time_bins():
    m=replace(synthetic_medium(),scattering_per_m=0)
    solver=PointGreenSolver(m,FAST)
    r=10.; front=r/m.speed_m_per_ns
    result=solver.solve([0,.1],[r,0,0],direction=None)
    expected=np.exp(-m.absorption_per_m*r)/(4*np.pi*r*r)
    np.testing.assert_allclose(result.charge_per_m2,[expected],rtol=1e-14)
    profile=result.readout([0,front-.1,front+.1,front+5],0)
    np.testing.assert_allclose(profile.values_per_m2,[[0,expected,0]],rtol=1e-14)


def test_isotropic_real_space_against_infinite_sine_integral():
    # Analytic isotropic spectral resolvent, inverted independently with QUADPACK.
    m=replace(synthetic_medium(),g=0.0); r=20.
    solver=PointGreenSolver(m, SolverSettings(scattering_degree=0, spatial_degree=0, k_max_per_m=8,
                                               k_panel_per_m=0.04, k_order=10))
    for omega in [0.0,.05]:
        d0=m.extinction_per_m-1j*omega/m.speed_m_per_ns
        def kernel(k):
            A=(np.arctan(k/d0)/k) if k else 1/d0
            return k*m.scattering_per_m**2*A**3/(1-m.scattering_per_m*A)/(2*np.pi**2*r)
        expected=quad(lambda k:kernel(k).real,0,np.inf,weight='sin',wvar=r,epsabs=1e-12,limlst=100)[0]
        expected+=1j*quad(lambda k:kernel(k).imag,0,np.inf,weight='sin',wvar=r,epsabs=1e-12,limlst=100)[0]
        got=solver.solve([omega],[r,0,0],direction=None).components[0,0,2]
        np.testing.assert_allclose(got,expected,rtol=2e-5,atol=1e-12)


@pytest.mark.parametrize("displacement,direction", [([0,0,0],[0,0,1]),([0,0,10],[0,0,1]),([1,0,0],[0,0,2])])
def test_singular_or_invalid_geometry(displacement,direction):
    with pytest.raises(ValueError):
        PointGreenSolver(synthetic_medium(),FAST).solve([0.0],displacement,direction=direction)


def test_zero_photon_result():
    result=PointGreenSolver(synthetic_medium(),FAST).solve([0,.1],[10,0,0],photons=0)
    np.testing.assert_array_equal(result.components,0)
    np.testing.assert_array_equal(result.readout([0,50,100]).components,0)


@pytest.mark.parametrize("kwargs", [dict(absorption_per_m=0),dict(scattering_per_m=-1),dict(g=1),dict(group_index=0)])
def test_invalid_medium(kwargs):
    with pytest.raises(ValueError):replace(synthetic_medium(),**kwargs)


@pytest.mark.parametrize("omega", [[],[.1,0],[0,0],[-.1,0],[0,np.nan]])
def test_invalid_frequencies(omega):
    with pytest.raises(ValueError):PointGreenSolver(synthetic_medium(),FAST).solve(omega,[10,0,0])


def test_taper_is_the_complement_of_the_incomplete_beta_function():
    from scipy.special import betainc
    from lighthit.green import taper
    k = np.linspace(0.0, 6.0, 601)
    a = np.clip(2 * k / 6.0 - 1, 0, 1)
    np.testing.assert_allclose(taper(k, 6.0), 1 - betainc(5, 5, a), atol=1e-15)


def test_no_scattering_limit_is_the_ballistic_green_function():
    """mu_s = 0: isotropic G_0 = exp(-mu_a r) exp(i omega r/v)/(4 pi r^2), nothing else;
    a directed photon gives zero off its ray."""
    m = replace(synthetic_medium(), scattering_per_m=0.0)
    omega = np.array([0.0, 0.05, 0.3])
    r = np.array([[7.0, 0, 0], [0, 12.0, 5.0]])
    radius = np.linalg.norm(r, axis=1)
    isotropic = PointGreenSolver(m, FAST).solve(omega, r, direction=None)
    expected = (np.exp(-m.absorption_per_m * radius) / (4 * np.pi * radius**2)
                * np.exp(1j * omega[:, None] * radius / m.speed_m_per_ns))
    np.testing.assert_allclose(isotropic.components[:, :, 0], expected, rtol=1e-14)
    np.testing.assert_array_equal(isotropic.components[:, :, 1:], 0)
    directed = PointGreenSolver(m, FAST).solve(omega, r, direction=(0.0, 0.0, 1.0))
    np.testing.assert_array_equal(directed.components, 0)
    # the readout puts the delta into the normal distribution of the bins
    from scipy.special import ndtr
    front = radius[0] / m.speed_m_per_ns
    edges = np.array([0.0, front - 1.0, front, front + 2.0])
    bins = isotropic.readout(edges, 1.5).components[0, :, 0]
    np.testing.assert_allclose(bins, expected[0, 0].real * np.diff(ndtr((edges - front) / 1.5)),
                               rtol=1e-14)


def test_weak_scattering_limit_scales_the_orders_as_powers_of_mu_s():
    """At fixed extinction, G_1 is proportional to mu_s and G_>=2 tends to mu_s^2."""
    settings = SolverSettings(scattering_degree=0, spatial_degree=0, k_max_per_m=4.0,
                              k_panel_per_m=0.04, k_order=8)
    r = [10.0, 0.0, 0.0]

    def orders(mu_s):
        m = Medium(absorption_per_m=0.1 - mu_s, scattering_per_m=mu_s, g=0.0, group_index=1.36)
        return PointGreenSolver(m, settings).solve([0.0], r, direction=None).components[0, 0]
    weak, weaker = orders(1e-3), orders(5e-4)
    np.testing.assert_allclose(weak[0], weaker[0], rtol=1e-15)
    np.testing.assert_allclose(weak[1] / weaker[1], 2.0, rtol=1e-9)
    np.testing.assert_allclose(weak[2] / weaker[2], 4.0, rtol=2e-2)


def test_far_field_is_the_diffusion_mode():
    """Isotropic scattering far from the flash: the pole k = i kappa of the k-space
    resolvent, 1 = (mu_s/kappa) artanh(kappa/mu_t), gives

        G(r) -> kappa^2 exp(-kappa r) / (2 pi r mu_s^2 [mu_t/(mu_t^2 - kappa^2) - 1/mu_s]),

    and kappa approaches the diffusion value sqrt(3 mu_a mu_t) for mu_a << mu_s."""
    from scipy.optimize import brentq
    m = Medium(absorption_per_m=0.05, scattering_per_m=1.0, g=0.0, group_index=1.36)
    mu_t, mu_s = m.extinction_per_m, m.scattering_per_m
    kappa = brentq(lambda x: mu_s * np.arctanh(x / mu_t) / x - 1, 1e-6, mu_t * (1 - 1e-12))
    assert abs(kappa / np.sqrt(3 * m.absorption_per_m * mu_t) - 1) < 0.02
    radius = np.array([12.0, 15.0])
    asymptotic = (kappa**2 * np.exp(-kappa * radius)
                  / (2 * np.pi * radius * mu_s**2 * (mu_t / (mu_t**2 - kappa**2) - 1 / mu_s)))
    settings = SolverSettings(scattering_degree=0, spatial_degree=0, k_max_per_m=8.0,
                              k_panel_per_m=0.04, k_order=8)
    displacement = np.stack([radius, np.zeros(2), np.zeros(2)], axis=1)
    total = PointGreenSolver(m, settings).solve([0.0], displacement, direction=None).charge_per_m2
    np.testing.assert_allclose(total, asymptotic, rtol=5e-5)


def test_presets_and_quadrature():
    quadrature = SolverSettings(k_max_per_m=2.0, k_panel_per_m=0.5, k_order=3,
                                taper=False).quadrature()
    np.testing.assert_allclose(quadrature.weight_per_m.sum(), 2.0, rtol=1e-15)
    assert len(quadrature.k_per_m) == 12
    assert SolverSettings.quick().scattering_degree == 24
    assert SolverSettings.refined().spatial_degree == 208


def test_directed_order_one_through_the_k_transform():
    """Order 1 of a directed photon two ways, both with l > 0 everywhere.

    h^(1)_l(k) of the angular system, taken through the spatial weights
    j_l(kr) P_l(c) of a directed photon, against the coordinate-space integral
    of lighthit.single.single_spectrum, at r = 5 m from 30 to 180 degrees.
    g = 0.5 makes the truncation at L = 48 negligible (g^48 = 4e-15), and
    J = 160 exceeds k_max r = 100. What is left is the cut of the k integral,
    largest near the forward ray. Measured with these inputs at omega = 0,
    0.1, 0.3 rad/ns: at 30 degrees |G/G_ref - 1| is 6.5e-3 to 1.1e-2 with
    k_max = 12 /m and 6.8e-4 to 1.3e-3 with 20 /m; from 60 degrees on it is
    below 1.4e-4 with 20 /m. Tolerances: 2e-3 at 30 degrees and 3e-4 elsewhere
    (about twice the measured), and the error at 30 degrees falls at least
    fivefold from 12 to 20 /m (measured 8.8 to 9.6).
    """
    from lighthit.angular import angular_components
    from lighthit.green import spatial_weights
    from lighthit.single import single_spectrum

    medium = replace(synthetic_medium(), g=0.5)
    radius_m = 5.0
    cosine = np.cos(np.radians([30.0, 60.0, 90.0, 120.0, 150.0, 180.0]))
    omega_per_ns = (0.0, 0.1, 0.3)
    reference = np.array([[single_spectrum([omega], radius_m=radius_m, cosine=c,
                                           medium=medium).spectrum[0] for c in cosine]
                          for omega in omega_per_ns])

    def transformed(k_max_per_m):
        settings = SolverSettings(scattering_degree=48, spatial_degree=160,
                                  k_max_per_m=k_max_per_m, k_panel_per_m=0.04, k_order=8)
        nodes = settings.quadrature()
        weights = spatial_weights(nodes, radius_m=np.full(len(cosine), radius_m), cosine=cosine,
                                  output_degree=settings.spatial_degree)
        values = []
        for omega in omega_per_ns:
            first = angular_components(nodes.k_per_m, omega, medium, scattering_degree=48,
                                       output_degree=160).first
            values.append(np.einsum("dkj,kj->d", weights, first[:, :161]))
        return np.array(values)

    error = np.abs(transformed(20.0) / reference - 1)
    coarse = np.abs(transformed(12.0) / reference - 1)
    assert np.all(error[:, 0] < 2e-3)
    assert np.all(error[:, 1:] < 3e-4)
    assert np.all(error[:, 0] < coarse[:, 0] / 5)
    # forward to backward: the reference falls with the angle, and so does the transform
    assert np.all(np.diff(np.abs(reference[0])) < 0)


def test_the_default_panel_of_a_kernel_follows_its_largest_radius():
    from lighthit.direct_ring import example_kernel
    from dataclasses import replace
    kernel = example_kernel([[3., 0., 0.]])
    for r_max_m, panel in ((100., .04), (300., 2. * np.pi / 300.)):
        config = replace(kernel.config, radial_range_m=(3., r_max_m), k_panel_per_m=None)
        far = lh.TransportKernel(kernel.medium, kernel.detector, config)
        assert far.solver_settings().k_panel_per_m == pytest.approx(panel, rel=1e-12)
