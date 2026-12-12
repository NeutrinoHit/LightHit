r"""What each numerical setting of the direct ring is worth.

Every setting of :class:`lighthit.direct_ring.RingConfig` and
:class:`lighthit.direct_ring.CapBand` is refined in turn (more nodes, a finer
grid, a later switch, a wider margin) and the OM charges are compared with
those of the defaults.

The test set is synthetic: 400 steps of 1 cm to 50 cm within 10 m of the
origin, in random directions, with beta 1, 0.9, 0.8 and 0.745 (the last
below the threshold of the shortest wavelengths, the slow-step branch of
step 7); a third of them sharp, the rest with a vMF spread of
:math:`\kappa` log-uniform in 0.5-1e5. 75 OMs on five strings 3-80 m from
the axis, every 10 m in height from -70 to 70 m, looking down, with the
synthetic acceptance of ``scripts/direct_ring_near_field.py``. The water is
synthetic with structure in wavelength, so that the knots, the table grid
and the sub-bands matter: nine knots from 300 to 620 nm, a Cauchy index
:math:`n = 1.3249 + 3000\,\text{nm}^2/\lambda^2` (group index
:math:`n + 6000\,\text{nm}^2/\lambda^2`), absorption falling from 0.25 to
0.025 1/m and rising again to 0.4 1/m, scattering :math:`0.03 (400/\lambda)`
1/m; the OM efficiency is :math:`0.2 + 0.1\sin(\lambda/40\,\text{nm})`.

Printed for each setting: the refined value, the change of the summed
charge, and the largest change of an OM charge over the OMs that hold at
least 1e-3 of the largest OM charge.

    python scripts/direct_ring_settings.py
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from direct_ring_near_field import kernel_of
from lighthit.constants import C_VACUUM_M_PER_NS
from lighthit.direct_ring import CapBand, RingConfig, direct_ring
from lighthit.sources import SpectralLightElements

STEPS = 400
SEED = 11

#: (name, refined value) of RingConfig, then of CapBand (``band.`` prefix).
REFINED = (
    ("piece_m", 0.005),
    ("end_nodes", 24),
    ("inner_nodes", 8),
    ("pair_tolerance_pe", 0.0),
    ("table_step_nm", 0.0625),
    ("acceptance_nodes", 16001),
    ("chunks", 1),
    ("spread_switch", 10.0),
    ("spread_sigmas", 8.0),
    ("spread_nodes", 16),
    ("band_sigma_deg", 0.25),
    ("band_sigma_deg", 1.0),
    ("spread_subbands", 48),
    ("spread_dr_m", 0.0625),
    ("spread_r_max_m", 6000.0),
    ("spread_subband_nodes", 64),
    ("spread_peak_margin", 2.0),
    ("spread_shared_ratio", 1000.0),
    ("cap_nodes", (24, 8, 0)),
    ("cap_nodes", (6, 2, 8)),
    ("cap_mid_y", 4.0),
    ("band.rows", 481),
    ("band.cols", 4801),
    ("band.sigma_min", 0.0025),
    ("band.sigma_max", 8.0),
    ("band.x_over_sigmas", 8.0),
    ("band.cells_per_sigma", 32.0),
    ("band.cell_max", 0.0005),
)


def test_steps():
    """The synthetic steps of the docstring."""
    rng = np.random.default_rng(SEED)
    direction = rng.normal(size=(STEPS, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    length = rng.uniform(0.01, 0.5, STEPS)
    beta = rng.choice([1.0, 0.9, 0.8, 0.745], STEPS)
    start = rng.uniform(-10.0, 10.0, size=(STEPS, 3))
    start_ns = rng.uniform(0.0, 5.0, STEPS)
    kappa = np.where(rng.uniform(size=STEPS) < 1 / 3, np.inf, 10 ** rng.uniform(np.log10(0.5), 5.0, STEPS))
    c0 = np.full(STEPS, 1e4) * length / 0.5
    return SpectralLightElements(
        start_m=start, direction=direction, length_m=length, coefficient0=c0, coefficient2=-c0 / beta ** 2,
        beta=beta, start_ns=start_ns, end_ns=start_ns + length / (beta * C_VACUUM_M_PER_NS),
        row_index=np.arange(STEPS), uid=np.arange(STEPS), cone_model="spectral", direction_kappa=kappa)


def test_water():
    """The synthetic water of the docstring."""
    from lighthit.model import SpectralMedium
    wavelength = np.arange(300.0, 621.0, 40.0)
    n = 1.3249 + 3000.0 / wavelength ** 2
    absorption = np.array([0.25, 0.08, 0.035, 0.025, 0.03, 0.05, 0.12, 0.25, 0.4])
    return SpectralMedium(wavelength_nm=wavelength, absorption_per_m=absorption,
                          scattering_per_m=0.03 * 400.0 / wavelength, phase_index=n,
                          group_index=n + 6000.0 / wavelength ** 2, g=0.9)


def test_kernel():
    """The OMs and the water of the docstring."""
    strings_m = (3.0, 10.0, 25.0, 50.0, 80.0)
    heights_m = np.arange(-70.0, 71.0, 10.0)
    positions = np.array([[x * np.cos(k), x * np.sin(k), z]
                          for k, x in enumerate(strings_m) for z in heights_m])
    orientations = np.tile([0.0, 0.0, -1.0], (len(positions), 1))
    efficiency = lambda wavelength: 0.2 + 0.1 * np.sin(np.asarray(wavelength, float) / 40.0)
    kernel = kernel_of(positions_m=positions, orientations=orientations, water=test_water(), efficiency=efficiency)
    return kernel, np.repeat(np.arange(len(strings_m)), len(heights_m))


def config_with(name, value):
    """RingConfig() with one setting changed."""
    if name.startswith("band."):
        return RingConfig(band=replace(CapBand(), **{name[5:]: value}))
    return replace(RingConfig(), **{name: value})


def main():
    kernel, _ = test_kernel()
    steps = test_steps()
    edges = kernel.config.relative_time_edges_ns
    origins = np.zeros(len(kernel.detector.positions_m))
    reference = direct_ring(kernel=kernel, source=steps, time_origin_ns=origins, relative_edges_ns=edges,
                            config=RingConfig()).charge_pe
    held = reference >= 1e-3 * reference.max()
    print(f"defaults: summed charge {reference.sum():.6g} pe, {held.sum()} of {len(reference)} OMs held")
    print(f"{'setting':>22} {'refined':>12} {'summed':>11} {'largest OM':>11}")
    for name, value in REFINED:
        charge = direct_ring(kernel=kernel, source=steps, time_origin_ns=origins, relative_edges_ns=edges,
                             config=config_with(name, value)).charge_pe
        total = charge.sum() / reference.sum() - 1.0
        largest = np.max(np.abs(charge[held] / reference[held] - 1.0))
        print(f"{name:>22} {str(value):>12} {100 * total:10.5f}% {100 * largest:10.5f}%")


if __name__ == "__main__":
    main()
