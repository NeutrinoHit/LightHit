"""Directed point flash: limits of every step, plain numpy references, the isotropic flash."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import nquad

import lighthit as lh
from lighthit._directed_flash_numba import FlashReceivers, accepted_ring, azimuth_moments, emission_panels
from lighthit.directed_flash import (direct_light, flash_nodes, flash_receivers, one_cell_source, order1_light,
                                     series_filter, transport_directed_flash)
from lighthit.direct_ring import example_kernel
from lighthit.emission import EmissionTable, GaussianEmission, LambertianEmission, emission_nodes
from lighthit.event import EventTransport, laser_config
from lighthit.medium import Medium
from lighthit.phase_functions import FournierForand, HenyeyGreenstein

ACCEPTANCE = np.array([0.35, 0.4, 0.2, 0.05])
WATER = Medium(0.02, 0.05, 0.9, 1.35, 450.0, "test medium")
EDGES_NS = np.arange(-5.0, 1000.0, 5.0)


def one_om(distance_m=10.0, axis_angle_rad=0.6, look_along=0.3, look_azimuth_rad=0.7, radius_m=0.2):
    """One OM as the source sees it."""
    return FlashReceivers(distance_m=np.array([distance_m]), axis_angle_rad=np.array([axis_angle_rad]),
                          look_along=np.array([look_along]), look_across=np.array([np.sqrt(1 - look_along**2)]),
                          look_azimuth_rad=np.array([look_azimuth_rad]), acceptance=ACCEPTANCE, radius_m=radius_m)


def order1(receivers, law, medium=WATER, edges_ns=EDGES_NS, refine=1):
    return order1_light(receivers, law, medium, edges_ns=edges_ns,
                        origins_ns=receivers.distance_m / medium.speed_m_per_ns, nodes=flash_nodes(refine))


# --- order 1 ---------------------------------------------------------------

def integrand_in_space(s, cosine, azimuth, om, law, medium):
    """f p a e^(-mu_t L) kappa / rho^2 at a point of the ray, from vectors: no triangle, no moments."""
    sine = np.sqrt(1 - cosine**2)
    ray = np.array([sine * np.cos(azimuth), sine * np.sin(azimuth), cosine])
    centre = np.array([0.0, 0.0, om.distance_m[0]])
    after = centre - s * ray
    rho = np.linalg.norm(after)
    if rho <= om.radius_m:
        return 0.0
    axis = np.array([np.sin(om.axis_angle_rad[0]), 0.0, np.cos(om.axis_angle_rad[0])])
    look = np.array([om.look_across[0] * np.cos(om.look_azimuth_rad[0]),
                     om.look_across[0] * np.sin(om.look_azimuth_rad[0]), om.look_along[0]])
    glass = 2 / (1 + np.sqrt(1 - (om.radius_m / rho)**2))
    path = s + rho - 2 * om.radius_m / 3
    return (float(law(ray @ axis)) * float(medium.phase_function(ray @ after / rho)) * glass / rho**2
            * np.polynomial.polynomial.polyval(after @ look / rho, om.acceptance)
            * np.exp(-medium.extinction_per_m * path))


def test_order_1_is_the_integral_over_space():
    """The angles of the triangle against the plain integral over the ray and its direction."""
    medium = Medium(0.05, 0.05, 0.3, 1.35, 450.0, "smooth scattering")
    om = one_om(distance_m=4.0, radius_m=0.05)
    law = GaussianEmission(40.0)
    # the midpoint rule in x, s = r x/(1 - x)
    x = (np.arange(120) + 0.5) / 120
    path_m = 4.0 * x / (1 - x)
    step_m = 4.0 / (1 - x)**2 / 120
    u, u_weight = np.polynomial.legendre.leggauss(80)
    # nodes crowd at the direction of the OM: 1 - cos = 2 t^2
    t = 0.5 * (u + 1)
    cosine = 1 - 2 * t**2
    cosine_weight = 0.5 * u_weight * 4 * t
    azimuth = 2 * np.pi * (np.arange(12) + 0.5) / 12
    total = 0.0
    for c, w in zip(cosine, cosine_weight):
        for phi in azimuth:
            values = [integrand_in_space(s, c, phi, om, law, medium) for s in path_m]
            total += w * 2 * np.pi / 12 * np.dot(values, step_m)
    got = order1(om, law, medium).charge_per_m2[0]
    assert got == pytest.approx(medium.scattering_per_m * total, rel=0.01)


def test_order_1_in_clear_water_has_a_closed_form():
    """Isotropic light and scattering, a = 1, no attenuation: Q_1 = pi mu_s / (16 r)."""
    clear = Medium(1e-9, 1e-6, 0.0, 1.35, 450.0, "clear water")
    om = one_om(radius_m=1e-4)._replace(acceptance=np.ones(1))
    got = order1(om, HenyeyGreenstein(0.0), clear, refine=2).charge_per_m2[0]
    assert got == pytest.approx(np.pi * 1e-6 / (16 * 10.0), rel=1e-3)


def test_order_1_of_a_sum_of_laws_is_the_sum():
    """The response is linear in the law: 1 + cos^2 is made of 1 and cos^2."""
    om = one_om()
    whole = lh.EmissionFunction(lambda angle: 1 + np.cos(angle)**2)
    square = lh.EmissionFunction(lambda angle: np.cos(angle)**2)
    # the integrals over the sphere are 16 pi/3 = 4 pi + 4 pi/3
    parts = 0.75 * order1(om, HenyeyGreenstein(0.0)).bins_per_m2 + 0.25 * order1(om, square).bins_per_m2
    np.testing.assert_allclose(order1(om, whole).bins_per_m2, parts, rtol=1e-4)


@pytest.mark.parametrize("law", [LambertianEmission(), GaussianEmission(5.0),
                                 EmissionTable((0.0, 60.0, 60.1, 180.0), (1.0, 1.0, 0.0, 0.0))])
@pytest.mark.parametrize("phase", [HenyeyGreenstein(0.9), FournierForand(1.10, 3.5835)])
def test_default_nodes_are_enough(law, phase):
    """Three times more nodes in every angle: charge within 1e-4, 5 ns bins within 1 % (L1)."""
    medium = Medium(0.02, 0.05, wavelength_nm=450.0, group_index=1.35, phase_function=phase)
    for angle in (0.0, 0.6, 1.6, 3.0):
        om = one_om(distance_m=20.0, axis_angle_rad=angle)
        got = order1(om, law, medium)
        want = order1(om, law, medium, refine=3)
        assert got.charge_per_m2[0] == pytest.approx(want.charge_per_m2[0], rel=1e-4)
        assert np.abs(got.bins_per_m2 - want.bins_per_m2).sum() < 0.01 * want.charge_per_m2[0]


def test_bins_hold_the_charge_and_start_at_the_glass():
    """All light is in the bins of a long window; the first photon has the path r - 2R/3."""
    om = one_om()
    edges_ns = np.arange(-2.0, 3000.0, 0.01)
    light = order1(om, LambertianEmission(), edges_ns=edges_ns)
    assert light.bins_per_m2.sum() == pytest.approx(light.charge_per_m2[0], rel=1e-9)
    first = edges_ns[np.nonzero(light.bins_per_m2[0])[0][0]]
    assert first == pytest.approx(-2 * 0.2 / 3 / WATER.speed_m_per_ns, abs=0.011)


def test_azimuth_moments_and_ring_against_quadrature():
    om = one_om()
    law = GaussianEmission(20.0)
    gamma, alpha = 0.5, 0.4
    moments = azimuth_moments(gamma, om, j=0, law=emission_nodes(law), nodes=flash_nodes(4))
    along, across = np.cos(alpha) * om.look_along[0], np.sin(alpha) * om.look_across[0]

    def integrand(phi, power):
        to_axis = (np.cos(gamma) * np.cos(om.axis_angle_rad[0])
                   + np.sin(gamma) * np.sin(om.axis_angle_rad[0]) * np.cos(phi))
        to_look = np.cos(phi - om.look_azimuth_rad[0])
        weight = to_look**power if power < 4 else np.polynomial.polynomial.polyval(along - across * to_look, ACCEPTANCE)
        return float(law(to_axis)) * weight

    want = [nquad(integrand, [[0, 2 * np.pi]], args=(power,))[0] for power in range(5)]
    np.testing.assert_allclose(moments, want[:4], atol=1e-6)
    assert accepted_ring(moments, ACCEPTANCE, along=along, across=across) == pytest.approx(want[4], rel=1e-5)


def test_panels_end_at_the_glass_and_at_the_edges_of_the_law():
    edges = emission_panels(distance_m=2.0, axis_angle_rad=2.0, law=emission_nodes(LambertianEmission()), radius_m=0.2)
    assert edges[0] == 0 and edges[-1] == np.pi and np.all(np.diff(edges) > 0)
    for angle in (np.arcsin(0.1), 2.0, 2.0 - np.pi / 2, 2 * np.pi - 2.0 - np.pi / 2):
        assert np.min(np.abs(edges - angle)) < 1e-12


# --- order 0 ---------------------------------------------------------------

def test_direct_light_follows_the_law():
    """Far from the source order 0 is 4 pi f(theta_0) times that of the isotropic flash."""
    angles = np.radians([0.0, 30.0, 70.0, 120.0])
    kernel = example_kernel(80.0 * np.stack([np.sin(angles), 0 * angles, np.cos(angles)], axis=1))
    charges = []
    for law in (LambertianEmission(), HenyeyGreenstein(0.0)):
        laser = lh.DirectedFlash([0.0, 0.0, 0.0], 1.0, 450.0, axis=[0.0, 0.0, 1.0], emission=law)
        charges.append(direct_light(kernel, laser, flash_receivers(kernel, laser)).charge_pe.sum(axis=1))
    np.testing.assert_allclose(charges[0] / charges[1], 4 * np.maximum(np.cos(angles), 0), atol=1e-4)


# --- orders >= 2 and the whole response -------------------------------------

@pytest.fixture(scope="module")
def laser_kernel():
    """A small table with source harmonics in memory, OMs at 5 to 12 m."""
    example = example_kernel([[5.0, 0.0, 1.0], [0.0, 8.0, -3.0], [-6.0, 4.0, 9.0], [0.0, 0.0, -10.0]])
    settings = dict(scattering_degree=12, source_degree=12, k_max_per_m=2.0,
                    receiver_vertex=dict(angular_pairs=8, radial_nodes=32, return_angle_nodes=8, return_path_nodes=16))
    config = laser_config(example.detector, cache_directory=None, cache_policy="build",
                          omega_per_ns=np.linspace(0.0, 0.3, 4), radial_range_m=(4.0, 14.0), kernel_settings=settings)
    return lh.TransportKernel(example.medium, example.detector, config=config)


def laser(law, axis=(0.3, 0.1, 1.0), **changes):
    options = dict(position_m=[0.0, 0.0, 0.0], photons=1e6, wavelength_nm=450.0, axis=axis, emission=law)
    return lh.DirectedFlash(**{**options, **changes})


def test_isotropic_law_gives_the_isotropic_flash(laser_kernel):
    """Order 0 and orders >= 2 to rounding; order 1 of the coarse table is no reference here."""
    ball = lh.IsotropicFlash.monochromatic([0.0, 0.0, 0.0], 1e6, 450.0)
    want = laser_kernel.transport(ball)
    got = laser_kernel.transport(laser(HenyeyGreenstein(0.0)))
    np.testing.assert_allclose(got.charge_components_pe[:, [0, 2]], want.charge_components_pe[:, [0, 2]], rtol=1e-10)
    np.testing.assert_allclose(got.time_origin_ns, want.time_origin_ns, rtol=1e-12)
    scale = want.charge_components_pe[:, 2].max()
    np.testing.assert_allclose(got.components_pe[:, :, [0, 2]], want.components_pe[:, :, [0, 2]], atol=1e-9 * scale)


def test_two_opposite_lasers_add_to_an_even_law(laser_kernel):
    """A law and its mirror image: the sum depends on the even harmonics only, as one source does."""
    forward = lh.EmissionFunction(lambda angle: (1 + np.cos(angle))**2)
    even = lh.EmissionFunction(lambda angle: 1 + np.cos(angle)**2)
    pair = [laser_kernel.transport(laser(forward, axis=axis)).charge_components_pe
            for axis in ([0.3, 0.1, 1.0], [-0.3, -0.1, -1.0])]
    want = laser_kernel.transport(laser(even)).charge_components_pe
    np.testing.assert_allclose(0.5 * (pair[0] + pair[1]), want, rtol=1e-4)


def test_photons_and_time_scale_the_response(laser_kernel):
    one = laser_kernel.transport(laser(LambertianEmission()))
    late = laser_kernel.transport(laser(LambertianEmission(), photons=3e6, time_ns=100.0))
    np.testing.assert_allclose(late.components_pe, 3 * one.components_pe, rtol=1e-12)
    np.testing.assert_allclose(late.time_origin_ns, one.time_origin_ns + 100.0)
    assert late.computed_orders == (0, 1, 2)


def test_event_transport_takes_the_flash(laser_kernel):
    response = EventTransport(None, laser_kernel=laser_kernel)(laser(LambertianEmission()))
    assert "directed" in response.metadata["route"]


def test_channels_of_the_source_are_the_filtered_harmonics():
    source = one_cell_source(laser(LambertianEmission()), degree=8, frequencies=2)
    want = np.sqrt((2 * np.arange(9) + 1) / (4 * np.pi)) * LambertianEmission().legendre_coefficients(8) * series_filter(8)
    np.testing.assert_allclose(source.channels[0, :, 1], want, rtol=1e-14)
    axes = np.stack([source.frame.first, source.frame.second, source.frame.axis])
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-14)
    assert np.linalg.det(axes) == pytest.approx(1.0)


# --- refusals ----------------------------------------------------------------

def test_an_isotropic_table_is_refused():
    kernel = example_kernel([[5.0, 0.0, 0.0]])
    isotropic = lh.TransportKernel(kernel.medium, kernel.detector,
                                   laser_config(kernel.detector, cache_directory=None, cache_policy="build",
                                                radial_range_m=(4.0, 14.0), kernel_settings=dict(source_degree=0)))
    with pytest.raises(ValueError, match="source-degree"):
        transport_directed_flash(isotropic, laser(LambertianEmission()))


def test_unequal_time_bins_are_refused(laser_kernel):
    """Order 1 is binned with one width: on wider late bins it landed in the wrong ones."""
    edges_ns = laser_kernel.config.relative_time_edges_ns
    uneven = lh.TransportKernel(laser_kernel.medium, laser_kernel.detector, config=replace(
        laser_kernel.config, relative_time_edges_ns=np.r_[edges_ns[:14], edges_ns[14::4]]))
    with pytest.raises(ValueError, match="equal width"):
        transport_directed_flash(uneven, laser(LambertianEmission()))


def test_light_beyond_the_table_is_refused(laser_kernel):
    far = laser(LambertianEmission(), position_m=[0.0, 0.0, 20.0], photons=1e12)
    with pytest.raises(ValueError, match="outside radial_range_m"):
        laser_kernel.transport(far)


@pytest.mark.parametrize("changes", [dict(axis=[0.0, 0.0, 0.0]), dict(photons=-1.0), dict(wavelength_nm=0.0),
                                     dict(position_m=[0.0, 0.0])])
def test_wrong_sources_are_refused(changes):
    with pytest.raises(ValueError):
        laser(LambertianEmission(), **changes)


def test_emission_must_be_a_law():
    with pytest.raises(TypeError):
        laser(lambda angle: 1.0)
