"""Experimental modules without a script of their own, on small synthetic setups."""
from __future__ import annotations

import time

import numpy as np

from .cases import case
from .record import RESULTS


def _timed(function, repeat=3):
    best, value = np.inf, None
    for _ in range(repeat):
        began = time.perf_counter()
        value = function()
        best = min(best, time.perf_counter() - began)
    return value, best


@case("flash-references", "synthetic-flash", kind="metrics",
      notes="isotropic flash in lighthit.synthetic_medium(): TransportKernel flash path (charge per order, "
            "isotropic OMs, unit acceptance and efficiency) vs stationary P_N modes and the crossing MC; "
            "phase index set to the group index (Medium carries only the group index; a flash has no Cherenkov angle)")
def _(ctx):
    import lighthit as lh
    from lighthit.experimental.crossing_mc import crossing_estimate
    from lighthit.experimental.stationary_modes import StationaryModes, collision_components
    medium = lh.synthetic_medium()
    wl = np.array([400.0, 450.0, 500.0])
    spectral = lh.SpectralMedium(wl, np.full(3, medium.absorption_per_m), np.full(3, medium.scattering_per_m),
                                 np.full(3, medium.group_index), np.full(3, medium.group_index), g=medium.g)
    radii = np.array([20.0, 40.0, 80.0, 128.0])
    axes = np.eye(3)[[0, 1, 2, 0]] * np.array([1, 1, 1, -1])[:, None]
    detector = lh.DetectorArray(axes * radii[:, None], np.tile([0.0, 0.0, -1.0], (4, 1)), 0.05,
                                lambda c: np.ones_like(np.asarray(c, float)),
                                lambda w: np.ones_like(np.asarray(w, float)))
    cache_dir = RESULTS / "work" / "flash-references" / "cache"
    config = lh.KernelConfig(omega_per_ns=np.linspace(0.0, 0.3, 33), radial_range_m=(3.0, 150.0),
                             radial_nodes=120, cache_directory=str(cache_dir), cache_policy="build")
    kernel = ctx.cached("kernel", lambda: lh.TransportKernel(spectral, detector, config))
    photons = 1e10
    flash = lh.IsotropicFlash.monochromatic([0.0, 0.0, 0.0], photons, 450.0)
    ctx.cached("built", lambda: kernel.build(source=flash))
    response = kernel.transport(flash)
    charge = np.asarray(response.charge_components_pe) / (photons * 0.05)
    modes, _ = collision_components(radii, StationaryModes.build(medium, 256))
    sample = crossing_estimate(scattering_per_m=medium.scattering_per_m, g=medium.g,
                               absorptions=[medium.absorption_per_m], radii_m=radii,
                               photons_per_batch=20000, batches=8, max_path_m=2000.0, seed=20261015)
    mc = sample[:, 0, :, :, 0]
    mc_mean, mc_se = mc.mean(axis=0), mc.std(axis=0, ddof=1) / np.sqrt(mc.shape[0])
    mc3 = np.column_stack((mc_mean[:, 0], mc_mean[:, 1], mc_mean[:, 2:].sum(1)))
    se3 = np.column_stack((mc_se[:, 0], mc_se[:, 1], np.sqrt((mc_se[:, 2:] ** 2).sum(1))))
    rel_modes = (charge - modes) / modes
    return dict(headline=dict(max_rel_vs_modes_order0=float(np.abs(rel_modes[:, 0]).max()),
                              max_rel_vs_modes_order1=float(np.abs(rel_modes[:, 1]).max()),
                              max_rel_vs_modes_ge2=float(np.abs(rel_modes[:, 2]).max()),
                              max_pull_vs_mc=float(np.abs((charge - mc3) / np.where(se3 > 0, se3, np.inf)).max())),
                radii_m=radii.tolist(), kernel_fluence=charge.tolist(), modes_fluence=modes.tolist(),
                mc_fluence=mc3.tolist(), mc_standard_error=se3.tolist(),
                note="fluence per photon = charge / (photons x area); isotropic OM, acceptance 1, efficiency 1")
