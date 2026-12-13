r"""Stationary order 1 of explicit primary segments.

Why
---
Selecting OMs needs the charge over all time. Depositing photons into a
histogram would also resolve the emission clock and the output window.
Here the segment subdivision is geometric. The same spectral cone, physical
Henyey-Greenstein (HG) phase function, acceptance and first-entry path
integral as in prompt transport apply to each segment. There is no source
grouping, detector selection, atlas interpolation or further approximation.

Notation
--------
========================  ==========================================  =====
symbol                    name                                        unit
========================  ==========================================  =====
:math:`n_b`               phase index at wavelength node b            1
:math:`c_0,c_2`           coefficient0, coefficient2 of one element   nm
:math:`s_{0b},s_{2b}`     s0w, s2w of the spectral tables              1/nm
:math:`H_{ibj}`           detected order 1 per photon of i at OM j    pe
========================  ==========================================  =====

Method
------
1. Prepare the spectral tables and OM acceptance polynomial once for all OMs.
2. At node b retain :math:`\beta_i n_b>1` and fix the cone cosine to
   :math:`1/(\beta_i n_b)`. The segment solver averages over source position
   and cone azimuth and integrates the HG path to the first glass entry
   with analytic extinction (prepared geometry, :mod:`lighthit.prompt`).
3. Add :math:`Q_j=\sum_{b,i}(c_{0i}s_{0b}+c_{2i}s_{2b})H_{ibj}` over open
   cones. As the time integral of a shifted impulse is one, neither the
   time origin nor the emission clock occurs.

Longitudinal and path quadrature still need convergence checks.
See docs/muon-primary-transport.md, "Stationary charge".
"""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter, process_time
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .. import prompt
from ..sources import SpectralLightElements

if TYPE_CHECKING:
    from ..transport import TransportKernel


class StationaryCharge(NamedTuple):
    """All-time charge per OM in pe and diagnostics of each radiating band."""
    charge_pe: np.ndarray
    metadata: dict


def first_scattering_charge_only(kernel: TransportKernel, elements: SpectralLightElements,
                                 *, config: prompt.PromptConfig | None = None) -> StationaryCharge:
    r"""Integrate order 1 of uniform segments over all arrival times.

    Parameters
    ----------
    kernel : TransportKernel
        OMs and wavelength rule. The caller sets the quadrature, normally
        :func:`~lighthit.muon.optics_contract.primary_spectral_quadrature`
        for the composite rule on the optical knots.
    elements : SpectralLightElements
        Spectral segments, with their actual velocities and thresholds.
    config : PromptConfig, optional
        Segment integration without screening, so every OM is included.

    Returns
    -------
    StationaryCharge
        Charge (J,) in pe and per-band work. Batching J OMs shares setup.

    Notes
    -----
    See docs/muon-primary-transport.md, "Stationary charge". The segment
    solver must support the distance of each emitting segment to the OM.

    Example
    -------
    A closed cone at every wavelength gives zero.

    >>> from lighthit.direct_ring import example_kernel, example_step
    >>> kernel = example_kernel([[10., 0., 0.]])
    >>> first_scattering_charge_only(kernel, example_step(beta=0.5)).charge_pe.tolist()
    [0.0]
    """
    if not isinstance(elements, SpectralLightElements) or elements.cone_model != "spectral":
        raise ValueError("requires SpectralLightElements with spectral cones")
    settings = config or prompt.PromptConfig(element_method="segment", screen=False)
    if settings.element_method != "segment" or settings.screen:
        raise ValueError("stationary exact-segment route requires segment and screen=False")

    # 1. Optical data shared by every element and receiver.
    tables = prompt.spectral_tables(kernel)
    detector = kernel.detector
    count = len(detector.positions_m)
    receivers = _stationary_receivers(kernel)
    charge_pe = np.zeros(count)
    diagnostics = []
    wall, cpu = perf_counter(), process_time()
    for j, phase in enumerate(tables["phase_index"]):
        # 2. A non-scattering or dark band contributes nothing.
        if tables["mus"][j] == 0 or (tables["s0w"][j] == 0 and tables["s2w"][j] == 0):
            continue
        active = elements.beta * phase > 1.
        if not active.any():
            continue
        source = elements if active.all() else elements.subset(active)
        source = replace(source, reference_phase_index=float(phase), cone_model="frozen")
        result = prompt.order1(
            algorithm="segment", kernel=kernel, elements=source, segments=prompt.Segments.of_elements(source),
            tables={key: value[j:j + 1] for key, value in tables.items()}, config=settings,
            compute_bins=False, **receivers)
        if result.metadata.get("order1_segments_too_close", 0):
            raise ValueError("segment enters unsupported point-detector near field")
        if result.bins.shape != (count, 0):
            raise RuntimeError("charge-only kernel unexpectedly allocated time bins")

        # 3. The segment solver already includes the spectral weights.
        charge_pe += result.charge
        diagnostics.append(result.metadata)
    return StationaryCharge(charge_pe, dict(
        cpu_seconds=process_time() - cpu, wall_seconds=perf_counter() - wall,
        elements=len(elements), receivers=count, wavelength_nodes=len(tables["wavelength_nm"]),
        computed_order=1, computed_bins=False, source_grouping=False,
        path_integration="prepared geometry with analytic extinction",
        emission_clock_used=False, wavelengths=diagnostics))


def _stationary_receivers(kernel):
    """Receiver arrays of prompt.order1, with all OMs in the work list.

    The unit interval and zero origins satisfy the shared interface.
    compute_bins=False bypasses them in grid selection and deposition.
    """
    detector = kernel.detector
    count = len(detector.positions_m)
    alpha = np.ascontiguousarray(kernel.acceptance()["alpha"], float)
    return dict(positions_m=np.ascontiguousarray(detector.positions_m, float),
                looks=np.ascontiguousarray(-detector.orientations, float),
                areas_m2=np.asarray(detector.effective_area_m2, float),
                polynomial=prompt.acceptance_polynomial(alpha),
                origins_ns=np.zeros(count), edges_ns=np.array([0., 1.]),
                work=np.arange(count, dtype=np.int64), order0_charge=np.zeros(count))
