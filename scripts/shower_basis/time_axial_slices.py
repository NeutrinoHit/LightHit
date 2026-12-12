"""Times of the axial-slice basis: compilation by group size, and the response, quoted in their comments.

A synthetic Gaussian shower of ``ELEMENTS`` elements along 10 m at the source
degree L = 32 with |m| <= 4 (277 channels) and 65 frequencies up to
1.2 rad/ns, the setting of the shower route (``KernelConfig``), with the
defaults of ``ShowerBasis`` (0.25 m slices, cubic axial weights, the stencil
with 0.2 m arms and 0.03 m threshold, 0.02 ns ticks, linear time weights).
Best of ``REPEATS`` after one call that compiles the Numba kernels, on the
default number of Numba threads:

1. "group size": ``compile_axial_slices`` with
   ``lighthit.slice_channels.GEMM_GROUP`` set to each of ``GROUPS``; a group
   of points that share their rows is deposited by a matrix product when it
   has at least that many points, otherwise point by point;
2. "response": ``response_two_fields`` and ``response_per_band`` of the
   basis for ``OMS`` OMs at 10-40 m, on a synthetic kernel of one
   band with the same frequencies (degree 16).

Usage::

    PYTHONPATH=src python scripts/shower_basis/time_axial_slices.py
"""
from __future__ import annotations

import timeit

import numba
import numpy as np

import lighthit as lh
import lighthit.slice_channels as slice_channels
from lighthit.axial_slices import compile_axial_slices
from lighthit.basis_response import response_per_band, response_two_fields

ELEMENTS = 400_000
REPEATS = 3
GROUPS = (1, 8, 32, 128, 10 ** 9)
OMS = 400
OMEGA = np.linspace(0.0, 1.2, 65)
OPTIONS = dict(azimuthal_degree=4, cell_m=0.25, axial_order=3, stencil_m=0.2,
               stencil_threshold_m=0.03, time_step_ns=0.02, time_deposit="linear")


def shower() -> lh.LightElements:
    """Field 0 of the synthetic shower."""
    pose = lh.SourcePose([0.0, 0.0, 0.0], [0.1, 0.2, 0.97], 0.0)
    return lh.SyntheticShower.gaussian(pose, charged_track_length_m=10.0, elements=ELEMENTS,
                                       seed=7).elements.field(0)


def best(call) -> float:
    """Shortest of ``REPEATS`` runs, s."""
    call()
    return min(timeit.repeat(call, number=1, repeat=REPEATS))


def group_sizes(elements) -> None:
    reference = None
    for group in GROUPS:
        slice_channels.GEMM_GROUP = group
        seconds = best(lambda: compile_axial_slices(elements, 32, OMEGA, **OPTIONS))
        source = compile_axial_slices(elements, 32, OMEGA, **OPTIONS)
        if reference is None:
            reference = source.channels
        difference = np.abs(source.channels - reference).max() / np.abs(reference).max()
        print(f"GEMM_GROUP {group:>10}: compile {seconds:.2f} s, "
              f"largest difference / largest channel {difference:.1e}")
    slice_channels.GEMM_GROUP = 32


def response(elements) -> None:
    from lighthit._directional_numba import PreparedDirectionalKernel
    from lighthit.cache import CacheGrid
    from lighthit.directional import DirectionalCache
    from lighthit.green import SolverSettings

    settings = SolverSettings(scattering_degree=16, spatial_degree=16, k_max_per_m=3.0,
                              k_panel_per_m=0.05, k_order=8)
    cache = DirectionalCache.build(lh.synthetic_medium(), settings,
                                   CacheGrid.geometric(3.0, 60.0, n_radii=32, omega_per_ns=OMEGA),
                                   acceptance_degree=0, radial_phase="flight")
    prepared = PreparedDirectionalKernel.from_cache(cache)
    bundle = dict(degree=prepared.degree, acceptance_degree=prepared.acceptance_degree,
                  pair_lambda=prepared.pair_lambda, pair_mu=prepared.pair_mu,
                  omega=prepared.omega_per_ns, log_r=prepared.log_r, phase=prepared.radial_phase,
                  coefficients=prepared.coefficients[None, :, :, :, :, 1, :],
                  absorption=np.array([prepared.absorption_per_m]),
                  speed=np.array([prepared.speed_m_per_ns]), _norm_cache={})
    source = compile_axial_slices(elements, 32, OMEGA, **OPTIONS)
    rng = np.random.default_rng(3)
    offsets = rng.normal(size=(OMS, 3))
    offsets *= rng.uniform(10.0, 40.0, OMS)[:, None] / np.linalg.norm(offsets, axis=1)[:, None]
    positions = source.frame.centre_m + offsets
    looks = np.tile([0.0, 0.0, -1.0], (OMS, 1))
    alpha = np.array([4 * np.pi])
    two_fields = best(lambda: response_two_fields(
        bundle, source, source, receivers_m=positions, look_directions=looks, alpha=alpha,
        first_scale=np.ones(1), second_scale=np.zeros(1), out_scale=np.ones((1, OMS))))
    per_band = best(lambda: response_per_band(
        bundle, [source], receivers_m=positions, look_directions=looks, alpha=alpha,
        out_scale=np.ones((1, OMS)), channel_dtype=np.complex128))
    print(f"response: {len(source.z_m)} points, {OMS} OMs, {len(OMEGA)} frequencies, "
          f"degree {bundle['degree']}: response_two_fields {two_fields:.2f} s, "
          f"response_per_band {per_band:.2f} s")


def main() -> None:
    elements = shower()
    print(f"{len(elements)} elements, {numba.get_num_threads()} Numba threads")
    group_sizes(elements)
    response(elements)


if __name__ == "__main__":
    main()
