r"""Stationary order 1 of explicit primary segments.

Why
---
Selecting the OMs of an event needs only the order-1 charge integrated over
all arrival times. The time integral of a shifted impulse is one, so
neither the emission clock, a time grid nor the output window enters, and
the work left is the Henyey-Greenstein (HG) path integral of each segment at
each wavelength node, with the same spectral cone, phase function,
acceptance and first-entry path integral as in prompt transport
(:mod:`lighthit.prompt`). The segments are the explicit ones given; there is
no source grouping, OM selection, atlas interpolation or other
approximation here.

Notation
--------
===========================  ===============================================  =====
symbol                       name in the code                                 unit
===========================  ===============================================  =====
:math:`b`                    wavelength node                                  1
:math:`i`                    segment (element)                                1
:math:`j`                    OM                                               1
:math:`n_b`                  ``n_phase``, phase index at node :math:`b`       1
:math:`\beta_i`              ``elements.beta``                                1
:math:`\mu_{s,b}`            ``tables["mus"]``, scattering coefficient        1/m
:math:`c_{0i},\ c_{2i}`      ``coefficient0``, ``coefficient2``: the          nm
                             photon yield of segment :math:`i` is
                             :math:`dN/d\lambda = \lambda^{-2}
                             (c_0 + c_2/n^2)` photons per nm
:math:`s_{0b},\ s_{2b}`      ``tables["s0w"]``, ``["s2w"]``: the weights      1/nm
                             :math:`w_b\eta_b/\lambda_b^2` and
                             :math:`w_b\eta_b/(\lambda_b^2 n_b^2)` of node
                             :math:`b` (quadrature weight, OM efficiency)
:math:`H_{ibj}`              detected order 1 per photon of :math:`i`         pe
                             at OM :math:`j`, node :math:`b`
:math:`Q_{bj}`               ``charge_at_node_pe``                            pe
:math:`Q_j`                  ``charge_pe``                                    pe
===========================  ===============================================  =====

Method
------
1. Prepare the spectral tables and the OM acceptance polynomial once for
   all OMs.
2. At node :math:`b` (a node with :math:`\mu_{s,b} = 0`, or with
   :math:`s_{0b} = s_{2b} = 0`, gives :math:`H = 0` and is skipped) keep the
   segments with :math:`\beta_i n_b > 1` and fix the cone cosine to
   :math:`\cos\theta_c = 1/(\beta_i n_b)`. The segment solver averages over the
   source position and the cone azimuth and integrates the HG path to the
   first glass entry with analytic extinction (prepared geometry,
   :mod:`lighthit.prompt`). It returns

   .. math::
       Q_{bj} = \sum_i (c_{0i}\, s_{0b} + c_{2i}\, s_{2b})\, H_{ibj} .
3. Add the nodes, :math:`Q_j = \sum_b Q_{bj}`. Nodes with a closed cone for
   every segment add nothing.

Approximations: the longitudinal and path quadratures of the segment solver
(:class:`lighthit.prompt.PromptConfig`) are not bounds; the test
``tests/test_first_charge_only.py::test_stationary_directional_charge_matches_time_transport``
compares the result with the time-integrated order 1 of the binned route
(relative difference below 3e-3 on its case). The number of segments, not
the accuracy, is controlled by the caller (:func:`lighthit.muon.universal_primary.split_source`).
Docs: ``docs/muon-primary-transport.md``, "Stationary charge".
"""
from __future__ import annotations

from time import perf_counter, process_time
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .. import prompt
from ..sources import SpectralLightElements
from .muon_integral import elements_with_open_cone, node_is_dark

if TYPE_CHECKING:
    from ..transport import TransportKernel


class StationaryCharge(NamedTuple):
    """All-time charge per OM and the diagnostics of the computation.

    Attributes
    ----------
    charge_pe : ndarray
        :math:`Q_j`, expected photoelectrons of every OM integrated over all
        arrival times, shape ``(J,)``.
    metadata : dict
        ``cpu_seconds``, ``wall_seconds`` (this call), ``elements`` (number
        of segments), ``receivers`` (:math:`J`), ``wavelength_nodes``,
        ``computed_order`` (1), ``computed_bins`` (False),
        ``source_grouping`` (False), ``path_integration`` (a description),
        ``emission_clock_used`` (False) and ``wavelengths``, the metadata of
        the segment solver for every node that contributed.
    """
    charge_pe: np.ndarray
    metadata: dict


def first_scattering_charge_only(kernel: TransportKernel, elements: SpectralLightElements,
                                 *, config: prompt.PromptConfig | None = None) -> StationaryCharge:
    r"""Integrate order 1 of uniform segments over all arrival times.

    .. math::
        Q_j = \sum_b Q_{bj}, \qquad
        Q_{bj} = \sum_{i:\ \beta_i n_b > 1}
        (c_{0i}\, s_{0b} + c_{2i}\, s_{2b})\, H_{ibj} .

    Parameters
    ----------
    kernel : TransportKernel
        OMs and wavelength rule. The caller sets the quadrature, normally
        :func:`~lighthit.muon.optics_contract.primary_spectral_quadrature`
        for the composite rule on the optical knots.
    elements : SpectralLightElements
        Spectral segments (``cone_model="spectral"``), with their actual
        velocities and thresholds.
    config : PromptConfig, optional
        Segment integration without screening, so every OM is included;
        ``element_method="segment"`` and ``screen=False`` are required.

    Returns
    -------
    StationaryCharge
        :math:`Q_j` in pe, shape ``(J,)``, and the diagnostics.

    Raises
    ------
    ValueError
        For elements without spectral cones, a config that is not
        ``segment`` and unscreened, or a segment that enters the near field
        of a point detector, which the segment solver does not support.

    Notes
    -----
    Batching the :math:`J` OMs shares the setup of the tables. See
    docs/muon-primary-transport.md, "Stationary charge". Limits: a closed
    cone at every node gives exactly zero; a medium without scattering gives
    zero order 1.

    Example
    -------
    A closed cone at every wavelength gives zero.

    >>> from lighthit.direct_ring import example_kernel, example_step
    >>> kernel = example_kernel([[10., 0., 0.]])
    >>> first_scattering_charge_only(kernel, example_step(beta=0.5)).charge_pe.tolist()
    [0.0]
    """
    settings = _checked_settings(elements, config)

    # 1. Optical data shared by every element and receiver.
    tables = prompt.spectral_tables(kernel)
    receivers = _stationary_receivers(kernel)
    n_oms = len(receivers["positions_m"])
    charge_pe = np.zeros(n_oms)
    node_metadata = []
    wall, cpu = perf_counter(), process_time()
    for b, n_phase in enumerate(tables["phase_index"]):
        if node_is_dark(tables, b):
            continue
        # 2. Freeze the cone at node b, cos(theta_c) = 1/(beta_i n_b) for the
        #    open cones beta_i n_b > 1, and integrate order 1 of them.
        source = elements_with_open_cone(elements, n_phase)
        if source is None:
            continue
        result = prompt.order1(
            algorithm="segment", kernel=kernel, elements=source,
            segments=prompt.Segments.of_elements(source),
            tables={key: value[b:b + 1] for key, value in tables.items()}, config=settings,
            compute_bins=False, **receivers)
        _check_node_result(result, n_oms)

        # 3. The segment solver already includes the spectral weights:
        #    result.charge is Q_bj.
        charge_at_node_pe = result.charge
        charge_pe += charge_at_node_pe
        node_metadata.append(result.metadata)
    return StationaryCharge(charge_pe, _stationary_metadata(
        elements=elements, tables=tables, n_oms=n_oms, node_metadata=node_metadata,
        cpu_seconds=process_time() - cpu, wall_seconds=perf_counter() - wall))


def _checked_settings(elements: SpectralLightElements,
                      config: prompt.PromptConfig | None) -> prompt.PromptConfig:
    """The segment settings of the call; spectral cones and an unscreened segment solver."""
    if not isinstance(elements, SpectralLightElements) or elements.cone_model != "spectral":
        raise ValueError("requires SpectralLightElements with spectral cones")
    settings = config or prompt.PromptConfig(element_method="segment", screen=False)
    if settings.element_method != "segment" or settings.screen:
        raise ValueError(
            "stationary exact-segment route requires segment and screen=False, got "
            f"element_method={settings.element_method!r}, screen={settings.screen}")
    return settings


def _check_node_result(result, n_oms: int) -> None:
    """Refuse a near-field segment and a solver that allocated time bins."""
    if result.metadata.get("order1_segments_too_close", 0):
        raise ValueError("segment enters unsupported point-detector near field")
    if result.bins.shape != (n_oms, 0):
        raise RuntimeError("charge-only kernel unexpectedly allocated time bins")


def _stationary_metadata(*, elements: SpectralLightElements, tables: dict, n_oms: int,
                         node_metadata: list, cpu_seconds: float, wall_seconds: float) -> dict:
    """The diagnostics of :class:`StationaryCharge`."""
    return dict(
        cpu_seconds=cpu_seconds, wall_seconds=wall_seconds,
        elements=len(elements), receivers=n_oms, wavelength_nodes=len(tables["wavelength_nm"]),
        computed_order=1, computed_bins=False, source_grouping=False,
        path_integration="prepared geometry with analytic extinction",
        emission_clock_used=False, wavelengths=node_metadata)


def _stationary_receivers(kernel: TransportKernel) -> dict[str, np.ndarray]:
    """Receiver arguments of :func:`lighthit.prompt.order1`, with all OMs in the work list.

    Returns
    -------
    dict
        ``positions_m`` (J, 3) m; ``looks`` (J, 3), the unit vectors along
        which an OM looks at arriving light, the negative of
        ``detector.orientations`` (as in :class:`lighthit.prompt.PromptOMs`);
        ``areas_m2`` (J,); ``polynomial``, the acceptance in monomials of
        the cosine; ``work`` (J,) every OM; ``origins_ns`` zeros (J,),
        ``edges_ns`` [0, 1] and ``order0_charge`` zeros (J,): the shared
        interface needs them, ``compute_bins=False`` bypasses them in grid
        selection and deposition.
    """
    detector = kernel.detector
    n_oms = len(detector.positions_m)
    alpha = np.ascontiguousarray(kernel.acceptance()["alpha"], float)
    return dict(positions_m=np.ascontiguousarray(detector.positions_m, float),
                looks=np.ascontiguousarray(-detector.orientations, float),
                areas_m2=np.asarray(detector.effective_area_m2, float),
                polynomial=prompt.acceptance_polynomial(alpha),
                origins_ns=np.zeros(n_oms), edges_ns=np.array([0., 1.]),
                work=np.arange(n_oms, dtype=np.int64), order0_charge=np.zeros(n_oms))
