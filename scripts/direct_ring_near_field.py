r"""Near-field accuracy of the direct ring: the ring against the exact first entry.

The direct ring (:mod:`lighthit.direct_ring`) takes the cap of an OM flat,
the acceptance at the central ray and the attenuation as
:math:`e^{-\mu_t r} g(\mu_t R)`. The exact first entry follows every ray of
the cone: a ray of azimuth :math:`\phi` around the step,

.. math::
    \hat u(\phi) = (\sin\theta\cos\phi,\ \sin\theta\sin\phi,\ \cos\theta),

enters the sphere of centre :math:`\mathbf{y}` (distance :math:`r`, angle
:math:`\alpha` from the step) when the angle :math:`\gamma` between
:math:`\hat u` and :math:`\hat y` is below :math:`\rho = \arcsin(R/r)`, at the
distance :math:`d = r\cos\gamma - \sqrt{R^2 - r^2\sin^2\gamma}`. The cone
carries :math:`S\, d\phi/(2\pi)` photons per nm in :math:`d\phi`; each is
detected with :math:`A\, a(\hat u\cdot(-\hat o))\, \varepsilon/(\pi R^2)`
after :math:`e^{-\mu_t d}`:

.. math::
    Q = \int d\lambda \int_{-\phi_0}^{\phi_0} \frac{d\phi}{2\pi}\,
        S\, \frac{A\, a\, \varepsilon}{\pi R^2}\, e^{-\mu_t d},
    \qquad \cos\phi_0 = \frac{\cos\rho - \cos\theta\cos\alpha}{\sin\theta\sin\alpha} .

Both use the medium of the same tables. One sharp step at the origin points
up; OMs at distance r are placed at angles alpha across the band of its cone
in 0.05 degree steps. The OM either faces the step (its axis points at the
step) or is turned sideways (its axis is horizontal, across the plane of the
step and the OM). The acceptance is synthetic, :math:`a(c) = (1 + c)^2/4`,
curved so that its mean over the cap differs from its value at the centre.
The medium is ``lighthit.direct_ring.EXAMPLE_WATER``.

Printed: for every r and orientation, the summed charge of the scan, ring
over exact minus 1, and the charge-weighted L1 of the scan.

    python scripts/direct_ring_near_field.py
"""
from __future__ import annotations

import numpy as np

from lighthit.direct_ring import (EXAMPLE_OM, EXAMPLE_WATER, RingConfig, direct_ring, entry_factor, example_step,
                                  ring_tables)

DISTANCES_M = (2.0, 5.0, 10.0, 20.0, 50.0)
SCAN_STEP_DEG = 0.05
PHI_NODES = 64
LAMBDA_NODES = 400


def acceptance(cosine):
    """Synthetic acceptance :math:`(1 + c)^2/4`: 1 head-on, 0 from behind."""
    return 0.25 * (1.0 + np.asarray(cosine, float)) ** 2


def kernel_of(positions_m, orientations, water=None, efficiency=None):
    """OMs of ``EXAMPLE_OM`` with the synthetic acceptance, 300 ns of 2 ns bins; the
    water ``EXAMPLE_WATER`` and the efficiency of ``EXAMPLE_OM`` unless given."""
    from lighthit.model import DetectorArray, SpectralMedium
    from lighthit.receiver import SphereSurface
    from lighthit.transport import KernelConfig, TransportKernel
    water = water or SpectralMedium(**EXAMPLE_WATER)
    efficiency = efficiency or (lambda wavelength: np.full(len(wavelength), EXAMPLE_OM["efficiency"]))
    oms = DetectorArray(positions_m=positions_m, orientations=orientations, effective_area_m2=EXAMPLE_OM["area_m2"],
                        angular_acceptance=acceptance, spectral_efficiency=efficiency,
                        receiver_surface=SphereSurface(EXAMPLE_OM["radius_m"]))
    config = KernelConfig(omega_per_ns=np.array([0.0]), acceptance_degree=6,
                          relative_time_edges_ns=np.arange(0.0, 301.0, 2.0))
    return TransportKernel(medium=water, detector=oms, config=config)


def end_nodes(count):
    """Gauss-Legendre in :math:`s` on [-1, 1] with :math:`x = \\sin(\\pi s/2)`:
    a square-root end in :math:`x` becomes linear in :math:`s`."""
    s, w = np.polynomial.legendre.leggauss(count)
    return np.sin(0.5 * np.pi * s), 0.5 * np.pi * np.cos(0.5 * np.pi * s) * w


def exact_charge(tables, alpha_rad, r_m, orientation, c0, beta):
    """Exact first-entry charge of one sharp point step at the origin (direction +z), pe."""
    R = tables.radius_m
    rho = np.arcsin(R / r_m)
    grid_nm = tables.lambda0_nm + tables.step_nm * np.arange(len(tables.n_phase))
    n_of_lambda = lambda lam: np.interp(lam, grid_nm, tables.n_phase)
    lambda_of_n = lambda n: np.interp(n, tables.n_phase[::-1], grid_nm[::-1])
    theta_low, theta_high = max(alpha_rad - rho, 1e-9), alpha_rad + rho
    n_low = np.clip(1.0 / (beta * np.cos(theta_low)), tables.n_phase_min, tables.n_phase_max)
    n_high = np.clip(1.0 / (beta * np.cos(min(theta_high, 0.5 * np.pi - 1e-9))), tables.n_phase_min,
                     tables.n_phase_max)
    lambda_a, lambda_b = lambda_of_n(n_high), lambda_of_n(n_low)
    if lambda_b <= lambda_a:
        return 0.0
    x, w = end_nodes(LAMBDA_NODES)
    lam = 0.5 * (lambda_a + lambda_b) + 0.5 * (lambda_b - lambda_a) * x
    dlam = 0.5 * (lambda_b - lambda_a) * w
    n = n_of_lambda(lam)
    theta = np.arccos(np.clip(1.0 / (beta * n), -1.0, 1.0))
    mu = np.interp(lam, grid_nm, tables.mu_per_m)
    efficiency = np.interp(lam, grid_nm, tables.efficiency_g) / entry_factor(mu * R)
    light = c0 * (1.0 - 1.0 / (beta * beta * n * n)) / lam ** 2
    q = (np.cos(rho) - np.cos(theta) * np.cos(alpha_rad)) / (np.sin(theta) * np.sin(alpha_rad))
    phi0 = np.arccos(np.clip(q, -1.0, 1.0))
    xs, ws = end_nodes(PHI_NODES)
    phi = phi0[:, None] * xs[None, :]
    dphi = phi0[:, None] * ws[None, :]
    u = np.stack([np.sin(theta)[:, None] * np.cos(phi), np.sin(theta)[:, None] * np.sin(phi),
                  np.broadcast_to(np.cos(theta)[:, None], phi.shape)], axis=-1)
    centre = np.array([np.sin(alpha_rad), 0.0, np.cos(alpha_rad)])
    cos_gamma = np.clip(u @ centre, -1.0, 1.0)
    depth = r_m * cos_gamma - np.sqrt(np.maximum(R * R - r_m * r_m * (1.0 - cos_gamma ** 2), 0.0))
    detected = (EXAMPLE_OM["area_m2"] * acceptance(-(u @ orientation)) / (np.pi * R * R)
                * efficiency[:, None] * np.exp(-mu[:, None] * depth))
    per_lambda = np.sum(dphi / (2.0 * np.pi) * detected, axis=1) * light
    return float(np.sum(per_lambda * dlam))


def scan(r_m, facing, beta=1.0, c0=1e4):
    """Ring and exact charges of the OMs of one scan, pe."""
    n_max, n_min = max(EXAMPLE_WATER["phase_index"]), min(EXAMPLE_WATER["phase_index"])
    rho = np.arcsin(EXAMPLE_OM["radius_m"] / r_m)
    low = np.arccos(1.0 / (beta * n_min)) - rho - np.radians(0.5)
    high = np.arccos(1.0 / (beta * n_max)) + rho + np.radians(0.5)
    alpha = np.arange(low, high, np.radians(SCAN_STEP_DEG))
    positions = r_m * np.stack([np.sin(alpha), np.zeros_like(alpha), np.cos(alpha)], axis=1)
    if facing:
        orientations = -positions / r_m
    else:
        orientations = np.tile([0.0, 1.0, 0.0], (len(alpha), 1))
    kernel = kernel_of(positions, orientations)
    config = RingConfig(pair_tolerance_pe=0.0)
    step = example_step(beta=beta, light_coefficient=c0)
    ring = direct_ring(kernel=kernel, source=step, time_origin_ns=0.0,
                       relative_edges_ns=kernel.config.relative_time_edges_ns, config=config).charge_pe
    tables = ring_tables(kernel, config)
    exact = np.array([exact_charge(tables=tables, alpha_rad=a, r_m=r_m, orientation=o, c0=c0, beta=beta)
                      for a, o in zip(alpha, orientations)])
    return ring, exact


def main():
    print(f"{'r, m':>6} {'OM':>9} {'sum ring/exact - 1':>19} {'weighted L1':>12}")
    for r_m in DISTANCES_M:
        for facing in (True, False):
            ring, exact = scan(r_m, facing)
            total = ring.sum() / exact.sum() - 1.0
            l1 = np.abs(ring - exact).sum() / exact.sum()
            print(f"{r_m:6.0f} {'facing' if facing else 'sideways':>9} {100 * total:18.4f}% {100 * l1:11.4f}%")


if __name__ == "__main__":
    main()
