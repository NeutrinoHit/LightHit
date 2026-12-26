"""Direct light of a step close to an OM (lighthit._near_ring_numba)."""
import dataclasses

import numpy as np
import pytest

pytest.importorskip("numba")
from lighthit import vmf  # noqa: E402
from lighthit.direct_ring import (EXAMPLE_OM, EXAMPLE_WATER, RingConfig, direct_ring, entry_factor,  # noqa: E402
                                  example_step, ring_tables)

RADIUS_M = EXAMPLE_OM["radius_m"]
#: every pair ray by ray, none skipped
NEAR = RingConfig(near_radii=np.inf, pair_tolerance_pe=0.0, cells=None)


def curved_acceptance(cosine):
    return 0.25 * (1.0 + np.asarray(cosine, float)) ** 2


def kernel_of(positions_m, orientations):
    import lighthit as lh
    oms = lh.DetectorArray(positions_m=positions_m, orientations=orientations,
                           effective_area_m2=EXAMPLE_OM["area_m2"], angular_acceptance=curved_acceptance,
                           spectral_efficiency=lambda w: np.full(len(w), EXAMPLE_OM["efficiency"]),
                           receiver_surface=lh.SphereSurface(RADIUS_M))
    config = lh.KernelConfig(omega_per_ns=np.array([0.0]), acceptance_degree=6,
                             relative_time_edges_ns=np.arange(0.0, 301.0, 2.0))
    return lh.TransportKernel(lh.SpectralMedium(**EXAMPLE_WATER), oms, config)


def ring(kernel, step, config=NEAR):
    return direct_ring(kernel=kernel, source=step, time_origin_ns=0.0,
                       relative_edges_ns=kernel.config.relative_time_edges_ns, config=config)


def around(r_m, *, angles_rad):
    """OMs at the distance r_m from the origin, at these angles from +z, all looking along +y."""
    positions = r_m * np.stack([np.sin(angles_rad), np.zeros_like(angles_rad), np.cos(angles_rad)], axis=1)
    return positions, np.tile([0.0, 1.0, 0.0], (len(angles_rad), 1))


def end_nodes(count):
    s, w = np.polynomial.legendre.leggauss(count)
    return np.sin(0.5 * np.pi * s), 0.5 * np.pi * np.cos(0.5 * np.pi * s) * w


def exact_charge(tables, alpha_rad, r_m, orientation, *, c0=1e4, beta=1.0, wavelengths=400, azimuths=64):
    """First-entry charge of a sharp point step at the origin along +z, in numpy, pe.

    Every ray of the cone of every wavelength is followed to the sphere:
    its path, its angle to the OM and its attenuation.
    """
    R, rho = tables.radius_m, np.arcsin(tables.radius_m / r_m)
    grid = tables.lambda0_nm + tables.step_nm * np.arange(len(tables.n_phase))
    index = [np.clip(1.0 / (beta * np.cos(angle)), tables.n_phase_min, tables.n_phase_max)
             for angle in (max(alpha_rad - rho, 0.0), min(alpha_rad + rho, 0.5 * np.pi - 1e-9))]
    low, high = (np.interp(n, tables.n_phase[::-1], grid[::-1]) for n in index[::-1])
    if high <= low:
        return 0.0
    x, w = end_nodes(wavelengths)
    lam, dlam = 0.5 * (low + high) + 0.5 * (high - low) * x, 0.5 * (high - low) * w
    n, mu = np.interp(lam, grid, tables.n_phase), np.interp(lam, grid, tables.mu_per_m)
    theta = np.arccos(1.0 / (beta * n))
    efficiency = np.interp(lam, grid, tables.efficiency_g) / entry_factor(mu * R)
    light = c0 * (1.0 - 1.0 / (beta * n) ** 2) / lam ** 2 * efficiency * dlam
    with np.errstate(divide="ignore"):
        q = (np.cos(rho) - np.cos(theta) * np.cos(alpha_rad)) / (np.sin(theta) * np.sin(alpha_rad))
    x, w = end_nodes(azimuths)
    half = np.arccos(np.clip(q, -1.0, 1.0))[:, None]
    phi, dphi = half * x, half * w
    u = np.stack([np.sin(theta)[:, None] * np.cos(phi), np.sin(theta)[:, None] * np.sin(phi),
                  np.broadcast_to(np.cos(theta)[:, None], phi.shape)], axis=-1)
    along = r_m * (u @ np.array([np.sin(alpha_rad), 0.0, np.cos(alpha_rad)]))
    path = along - np.sqrt(np.maximum(R * R - (r_m * r_m - along ** 2), 0.0))
    seen = curved_acceptance(-(u @ orientation)) * np.exp(-mu[:, None] * path)
    return float(EXAMPLE_OM["area_m2"] / (np.pi * R * R) * np.sum(light * np.sum(seen * dphi, axis=1)) / (2 * np.pi))


@pytest.mark.parametrize("radii", (1.0001, 1.05, 1.5, 5.0, 20.0))
def test_a_sharp_cone_beside_an_om_against_numpy(radii):
    """Over the cone the sum agrees within 5e-4 and every OM within 1 % of the brightest.

    The largest differences, at 1.5 radii, are OMs whose sphere the cone of some
    wavelength touches from inside: the arc jumps there from part of the cone to all of it.
    """
    r_m = radii * RADIUS_M
    rho = np.arcsin(1 / radii)
    angles = np.linspace(max(0.72 - rho, 1e-3), 0.74 + rho, 41)
    positions, orientations = around(r_m, angles_rad=angles)
    kernel = kernel_of(positions, orientations)
    tables = ring_tables(kernel, NEAR)
    got = ring(kernel, example_step(length_m=1e-9))
    exact = np.array([exact_charge(tables, a, r_m, o) for a, o in zip(angles, orientations)])
    assert got.charge_pe.sum() == pytest.approx(exact.sum(), rel=5e-4)
    assert np.max(np.abs(got.charge_pe - exact)) < 0.01 * exact.max()
    np.testing.assert_allclose(got.bins_pe.sum(axis=1), got.charge_pe, rtol=1e-12, atol=1e-16)


@pytest.mark.parametrize("beta", (1.0, 0.745))
@pytest.mark.parametrize("kappa", (1e5, 1e3, 5.0))
def test_a_spread_step_is_the_mean_of_sharp_steps(beta, kappa):
    """The light of a spread step against 4096 sharp steps with directions of the same vMF.

    The directions are a grid of equal weights in the vMF: quantiles of the
    polar angle times a golden-angle azimuth. The sum over 24 OMs agrees
    within 1 %, the brightest within 2 %.
    """
    count = 4096
    quantile = (np.arange(count) + 0.5) / count
    cosine = 1.0 + np.log(quantile + (1.0 - quantile) * np.exp(-2.0 * kappa)) / kappa
    sine = np.sqrt(np.maximum(1.0 - cosine ** 2, 0.0))
    azimuth = np.pi * (3.0 - np.sqrt(5.0)) * np.arange(count)
    directions = np.stack([sine * np.cos(azimuth), sine * np.sin(azimuth), cosine], axis=1)
    spread = example_step(beta=beta, kappa=kappa, length_m=1e-9)
    repeat = {f.name: np.repeat(np.asarray(getattr(spread, f.name)), count, axis=0) for f in dataclasses.fields(spread)
              if isinstance(getattr(spread, f.name), np.ndarray) and len(getattr(spread, f.name)) == 1}
    repeat.update(direction=directions, direction_kappa=None, coefficient0=repeat["coefficient0"] / count,
                  coefficient2=repeat["coefficient2"] / count)
    sharp = dataclasses.replace(spread, **repeat)
    for radii in (1.05, 3.0):
        positions, orientations = around(radii * RADIUS_M, angles_rad=np.linspace(0.02, 2.2, 24))
        kernel = kernel_of(positions, orientations)
        got, mean = ring(kernel, spread).charge_pe, ring(kernel, sharp).charge_pe
        assert got.sum() == pytest.approx(mean.sum(), rel=0.01)
        assert got.max() == pytest.approx(mean.max(), rel=0.02)


def test_the_ring_takes_over_at_near_radii():
    """Beyond ``near_radii`` sphere radii the charge is that of the ring, within it that of the rays."""
    positions, orientations = around(5.0 * RADIUS_M, angles_rad=np.array([0.70, 0.73, 0.76]))
    kernel, step = kernel_of(positions, orientations), example_step(length_m=1e-9)
    flat = ring(kernel, step, dataclasses.replace(NEAR, near_radii=0.0)).charge_pe
    rays = ring(kernel, step, NEAR).charge_pe
    assert np.array_equal(ring(kernel, step, dataclasses.replace(NEAR, near_radii=4.99)).charge_pe, flat)
    assert np.array_equal(ring(kernel, step, dataclasses.replace(NEAR, near_radii=5.01)).charge_pe, rays)
    assert not np.array_equal(flat, rays)


def test_an_emitter_inside_the_sphere_gives_no_direct_light():
    positions, orientations = around(0.999 * RADIUS_M, angles_rad=np.array([0.73]))
    assert ring(kernel_of(positions, orientations), example_step(length_m=1e-9)).charge_pe[0] == 0.0


def test_an_om_on_the_line_of_the_step():
    """The cone about the line to the centre misses the sphere from afar and enters it whole beside the glass."""
    for radii, enters in ((1.05, True), (3.0, False)):
        positions, orientations = around(radii * RADIUS_M, angles_rad=np.array([0.0]))
        charge = ring(kernel_of(positions, orientations), example_step(length_m=1e-9)).charge_pe[0]
        assert (charge > 0) == enters


def test_the_spread_formula_uses_the_vmf_of_the_steps():
    """sigma of a step is the transverse angle of its vMF: sqrt(r'/kappa)."""
    from lighthit.direct_ring import step_spread_angles
    resultant = vmf.moments(np.array([300.0]))[0]
    sigma = step_spread_angles(example_step(kappa=300.0)).sigma_rad
    np.testing.assert_allclose(sigma, np.sqrt(resultant / 300.0), rtol=1e-12)
