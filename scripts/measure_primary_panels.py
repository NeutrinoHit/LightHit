"""Numerical limits of primary transport in synthetic water.

    NUMBA_NUM_THREADS=4 PYTHONPATH=src python scripts/measure_primary_panels.py

The test medium, receiver and frequency grid are those of example_ge2_kernel.
Short spans are the upper ends of the spatial rule, and the longest backward
span is twice the minimum Filon span. For the near part the reference halves
the panel width and doubles the order. All errors are relative complex L1.
"""
from dataclasses import replace
import logging
from time import perf_counter

import numpy as np

from lighthit.constants import C_VACUUM_M_PER_NS
from lighthit.direct_ring import example_step
from lighthit.ge2_kernel_store import Ge2KernelStore, example_ge2_kernel
from lighthit.muon.filon_ge2 import RULE, backward_ge2_filon_many, backward_panels, gauss_points
from lighthit.muon.track_ge2_primitive import cone_point_evaluator
from lighthit.muon.universal_primary import LIMITS
from lighthit.near_field import RULE as NEAR, near_field_ge2

log = logging.getLogger(__name__)


def panel_scan(kernel, bundle):
    """Compare the spatial and retarded rules for a receding source at twice the radial minimum."""
    impact = 2 * np.exp(bundle["log_r"][0])
    look = np.array([0., 0., 1.])
    wave = kernel.wavelength
    omega = bundle["omega"]
    clock = 1 / C_VACUUM_M_PER_NS
    evaluate = cone_point_evaluator(
        bundle, impact_m=impact, look=look, alpha=kernel.acceptance()["alpha"], backend="fused-looks",
        wavelength_nm=wave.wavelength_nm, wavelength_weight_nm=wave.weight_nm,
        phase_index=kernel.medium.sample(wave.wavelength_nm)["phase_index"],
        efficiency=kernel.detector.spectral_weight(wave.wavelength_nm),
        effective_area_m2=float(kernel.detector.effective_area_m2[0]))

    def spatial(width, order):
        points = gauss_points(-width, 0., order)
        values = evaluate(points.u_m)
        return (points.weights_m[:, None] * values * np.exp(-1j * points.u_m[:, None] * clock * omega)).sum(0)

    spans = [width for width, _ in RULE.short_rules] + [RULE.panel_m, RULE.minimum_span_m, 2 * RULE.minimum_span_m]
    for span in spans:
        reference = spatial(span, 2 * RULE.fixed_order)
        result = spatial(span, None)
        nodes = len(gauss_points(-span, 0.).u_m)
        query = (impact, look, 1., clock, -span, 0., 1., 0.)
        filon = backward_ge2_filon_many(kernel, bundle, [query]).spectrum_pe[0]
        panels = len(backward_panels(bundle, rho=impact, lo=-span, hi=0.)) - 1
        log.info("%g m, Gauss %d %.3g, Filon %d %.3g", span, nodes,
                 abs(result - reference).sum() / abs(reference).sum(), RULE.order * panels,
                 abs(filon - reference).sum() / abs(reference).sum())


def near_scan(kernel, bundle):
    """An axial track, an offset track and a grazing track, on the same clock."""
    radius_m = np.exp(bundle["log_r"][0])
    source = example_step(point_m=(0., 0., -radius_m), length_m=2 * radius_m)
    for impact in (0., NEAR.axial_m, radius_m / 2, radius_m * (1 - np.sqrt(np.finfo(float).eps))):
        kernel.detector = replace(kernel.detector, positions_m=np.array([[impact, 0., 0.]]))
        reference = near_field_ge2(kernel, source, bundle, time_origin_ns=np.zeros(1),
                                   panel_m=NEAR.panel_m / 2, gauss_order=2 * NEAR.order)
        start = perf_counter()
        result = near_field_ge2(kernel, source, bundle, time_origin_ns=np.zeros(1))
        elapsed = perf_counter() - start
        error = abs(result.spectrum_pe - reference.spectrum_pe).sum() / abs(reference.spectrum_pe).sum()
        log.info("Near %.9g m, %.3g, %.4g s", impact, error, elapsed)


def selection_scan():
    """Fractional score loss still covered by the selection margin."""
    loss = 1 - 1 / LIMITS.margin
    log.info("Time margin %g covers %.6g fractional loss", LIMITS.margin, loss)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    example = example_ge2_kernel()
    pack = Ge2KernelStore().bundle(example, np.arange(len(example.config.omega_per_ns)))
    panel_scan(example, pack)
    near_scan(example, pack)
    selection_scan()
