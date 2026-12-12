r"""Prompt orders 0 and 1 and order :math:`\ge 2` on the axial-slice basis of a source: the hybrid route.

Why
---
The muon route computes the slow pieces of a stopping muon, whose light
the primary-track atlases do not cover, as a source of their own: orders 0
and 1 by the prompt solver, order :math:`\ge 2` by the directional tables on
an axial-slice basis (``muon/ge2_beta_response.py``). The same route with
``representation="cells"`` is the cloud-in-cell reference of order
:math:`\ge 2` (the reference cases of ``experiments/harness``). Which order
comes from where, and why none is counted twice: :mod:`lighthit.hybrid_orders`.

Notation
--------
As in :mod:`lighthit.hybrid_orders` and :mod:`lighthit.basis_response`; in
addition

=======================================  ===================================  =================
symbol                                   name in the code                     unit
=======================================  ===================================  =================
:math:`b`                                wavelength node                      1
:math:`w_b,\ \eta_b,\ n_b`               quadrature weight, OM efficiency,    nm, 1, 1
                                         phase index
:math:`A^{(0)}_{p,\ell m}, A^{(2)}`      channels of the yield fields         photons
                                         :math:`c_0`, :math:`c_2`
:math:`S_d`                              effective area of OM :math:`d`       m\ :sup:`2`
=======================================  ===================================  =================

Method
------
:func:`transport_hybrid_basis` checks the arguments and sends a source with
spectral cones (each wavelength its own Cherenkov angle) to
:func:`lighthit.spectral_hybrid.transport_spectral_hybrid`. A source with
frozen cones (one angle for all wavelengths, ``cone_model="frozen"``) runs
:func:`frozen_cone_hybrid`:

1. **Elements** above threshold at the smallest phase index, in pieces
   (:func:`lighthit.hybrid_orders.source_pieces`).
2. **Basis** of each piece (:func:`compile_two_fields`): the two Cherenkov
   yield fields on the same points, at all frequencies.
3. **Radial window** of each OM and the far-light screen
   (:mod:`lighthit.radial_tail`).
4. **Readout origins** (:func:`lighthit.hybrid_orders.readout_origins`).
5. **Order** :math:`\ge 2` **charge** at :math:`\omega = 0` of every OM in
   reach, summed over the wavelength nodes,

   .. math::
       q^{(\ge 2)}_d = \sum_b w_b \eta_b S_d \sum_p \Bigl(
           \frac{A^{(0)}_p}{\lambda_b^2} - \frac{A^{(2)}_p}{\lambda_b^2 n_b^2}\Bigr) \cdot K_{b,dp}(0)

   (:func:`lighthit.basis_response.response_two_fields`).
6. **Orders 0 and 1** by the prompt, with :math:`q^{(\ge 2)}` added to its
   selection of OMs.
7. **Active OMs** (:func:`lighthit.hybrid_orders.active_modules`).
8. **Order** :math:`\ge 2` **spectrum** at all frequencies for the active OMs.
9. **Bins** (:func:`lighthit.hybrid_orders.ge2_bins`).

Approximations: those of the basis (:mod:`lighthit.shower_basis`), of the
tables and of the frequency interpolation; measured in docs/accuracy.md.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from .axial_slices import compile_axial_slices
from .axial_source import AxisFrame
from .basis_response import response_two_fields
from .ge2_kernel_store import Ge2KernelStore, frequency_indices
from .hybrid_orders import (SourcePiece, active_modules, check_prompt_clock, ge2_bins,
                            prompt_metadata, readout_origins, source_pieces)
from .radial_tail import (radial_window_counts, screen_radial_tail, spectral_attenuation,
                          two_field_photons)
from .shower_basis import ShowerBasis
from .sources import G4Shower, SpectralLightElements, SyntheticShower
from .spectral_hybrid import transport_spectral_hybrid

if TYPE_CHECKING:
    from .axial_source import AxialSource
    from .prompt import PromptConfig
    from .transport import HybridTransportResponse, TransportKernel

__all__ = ["TwoFieldSource", "compile_two_fields", "frozen_cone_hybrid", "transport_hybrid_basis"]


def transport_hybrid_basis(kernel: TransportKernel, source: G4Shower | SyntheticShower | SpectralLightElements,
                           basis: ShowerBasis, *, frequency_nodes: int = 65,
                           prompt_config: PromptConfig | None = None,
                           store: Ge2KernelStore | None = None, representation: str = "basis",
                           track_stencil_center: str = "axis",
                           near_points: str = "raise") -> HybridTransportResponse:
    r"""Prompt orders 0 and 1 and order :math:`\ge 2` on the axial-slice basis of ``source``.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    source : G4Shower, SyntheticShower or SpectralLightElements
    basis : lighthit.shower_basis.ShowerBasis
    frequency_nodes : int
        Table frequencies used (:func:`lighthit.ge2_kernel_store.frequency_indices`);
        65, all frequencies of the data bundle (``experiments/ideas/shower-frequency-nodes.toml``:
        33 raised order :math:`\ge 2` bin L1 from 0.309 % to 1.33 % on a 100 GeV electron).
    prompt_config : lighthit.prompt.PromptConfig, optional
        Orders 0 and 1; the prompt's default when None.
    store : lighthit.ge2_kernel_store.Ge2KernelStore, optional
        ``kernel.ge2_kernel_store()`` when None, for both cone models (before
        the rewrite the frozen-cone route failed on None,
        ``tests/test_hybrid_basis.py``).
    representation : str
        ``"basis"`` (:func:`lighthit.axial_slices.compile_axial_slices`) or
        ``"cells"``: the cloud-in-cell lattice of ``KernelConfig.cell_m``
        (:func:`lighthit.axial_fast.compile_axial_source_fast`), a reference.
    track_stencil_center : str
        Spectral cones only: ``"axis"``, or ``"centroid"`` to put the stencils
        of the ``track_uid`` piece on the centroids of its slices.
    near_points : str
        ``"raise"`` when a source point is closer than the table's
        :math:`r_{min}` to an OM, or ``"exclude"`` (spectral cones only) to
        leave it out of order :math:`\ge 2`; the caller adds its light
        (:mod:`lighthit.near_field`).

    Returns
    -------
    lighthit.transport.HybridTransportResponse
        Method ``"hybrid-basis"``; ``metadata`` records the basis, the
        radial window, the origins, the prompt and the timings.

    Example
    -------
    Orders 0 and 1 need the first-entry tables of a data bundle, whose build
    takes minutes; the call is therefore not run here (it is run in
    ``tests/test_hybrid_basis.py`` on small tables):

    >>> kernel = model.kernel(config)  # README.md, "Tables"  # doctest: +SKIP
    >>> response = transport_hybrid_basis(kernel, shower, ShowerBasis())  # doctest: +SKIP
    >>> response.method, response.charge_components_pe.shape == (len(kernel.detector), 3)  # doctest: +SKIP
    ('hybrid-basis', True)

    A source that is not a shower is refused before any table is read:

    >>> from lighthit.ge2_kernel_store import example_ge2_kernel
    >>> transport_hybrid_basis(example_ge2_kernel(), None, ShowerBasis())
    Traceback (most recent call last):
    ...
    TypeError: the shower basis requires a shower source
    """
    if representation not in ("basis", "cells"):
        raise ValueError("representation must be 'basis' or 'cells'")
    if near_points not in ("raise", "exclude"):
        raise ValueError("near_points must be 'raise' or 'exclude'")
    if not isinstance(source, (G4Shower, SyntheticShower, SpectralLightElements)):
        raise TypeError("the shower basis requires a shower source")
    if not isinstance(basis, ShowerBasis):
        raise TypeError("ge2_basis must be a ShowerBasis")
    store = kernel.ge2_kernel_store() if store is None else store
    elements = source if isinstance(source, SpectralLightElements) else source.elements
    options = dict(frequency_nodes=frequency_nodes, prompt_config=prompt_config, store=store,
                   representation=representation)
    if elements.cone_model == "spectral":
        return transport_spectral_hybrid(kernel, source, elements=elements, basis=basis,
                                         track_stencil_center=track_stencil_center,
                                         near_points=near_points, **options)
    if near_points != "raise":
        raise ValueError("near_points='exclude' requires the spectral cone model")
    if track_stencil_center != "axis":
        raise ValueError("component source policies require spectral transport")
    if basis.apply_tolerance_pe:
        raise ValueError("apply_tolerance_pe requires the spectral cone model")
    return frozen_cone_hybrid(kernel, source, elements=elements, basis=basis, **options)


@dataclass(frozen=True)
class TwoFieldSource:
    r"""The basis of one piece: the two Cherenkov yield fields on the same points (step 2).

    Attributes
    ----------
    piece : lighthit.hybrid_orders.SourcePiece
    first : lighthit.axial_source.AxialSource
        Channels :math:`A^{(0)}` of the field :math:`c_0`.
    second : lighthit.axial_source.AxialSource
        Channels :math:`A^{(2)}` of the field :math:`c_2`.
    """
    piece: SourcePiece
    first: AxialSource
    second: AxialSource


def compile_two_fields(piece: SourcePiece, basis: ShowerBasis, *, degree: int, omega_per_ns: np.ndarray,
                       representation: str, lattice_cell_m: float) -> TwoFieldSource:
    r"""Step 2: the basis of the two yield fields of a piece, in the frame of its field :math:`c_0`.

    Parameters
    ----------
    piece : lighthit.hybrid_orders.SourcePiece
    basis : lighthit.shower_basis.ShowerBasis
    degree : int
        Source degree :math:`L_s`.
    omega_per_ns : (W,) array
        rad/ns.
    representation : str
        ``"basis"`` or ``"cells"``.
    lattice_cell_m : float
        Cell of the cloud-in-cell lattice (``"cells"``), m.

    Returns
    -------
    TwoFieldSource

    Example
    -------
    >>> from lighthit.hybrid_orders import SourcePiece
    >>> from lighthit.sources import CherenkovTrack
    >>> steps = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0).to_elements(step_m=0.5)
    >>> piece = SourcePiece(label="whole source", elements=steps, azimuthal_degree=0,
    ...                     cell_m=0.25, transverse="stencil")
    >>> both = compile_two_fields(piece, ShowerBasis(), degree=2, omega_per_ns=np.zeros(1),
    ...                           representation="basis", lattice_cell_m=0.5)
    >>> both.first.channels.shape == both.second.channels.shape
    True
    """
    field0, field2 = piece.elements.field(0), piece.elements.field(2)
    frame = AxisFrame.of(field0)
    if representation == "basis":
        first, second = compile_axial_slices(
            [field0, field2], degree, omega_per_ns, azimuthal_degree=piece.azimuthal_degree,
            cell_m=piece.cell_m, axial_order=basis.axial_order, transverse=piece.transverse,
            stencil_m=basis.stencil_m, stencil_threshold_m=basis.stencil_threshold_m,
            time_step_ns=basis.time_step_ns, time_deposit=basis.time_deposit, frame=frame)
    else:
        from .axial_fast import compile_axial_source_fast
        first, second = (compile_axial_source_fast(
            item, degree, omega_per_ns, azimuthal_degree=piece.azimuthal_degree,
            cell_m=lattice_cell_m, element_order=2, frame=frame)
            for item in (field0, field2))
    return TwoFieldSource(piece=piece, first=first, second=second)


def frozen_cone_hybrid(kernel: TransportKernel, source: G4Shower | SyntheticShower | SpectralLightElements,
                       *, elements: SpectralLightElements, basis: ShowerBasis, frequency_nodes: int,
                       prompt_config: PromptConfig | None, store: Ge2KernelStore,
                       representation: str) -> HybridTransportResponse:
    r"""The hybrid of a source with frozen cones (steps 1-9 of the module docstring).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    source : G4Shower, SyntheticShower or SpectralLightElements
        Passed to the prompt.
    elements : lighthit.sources.SpectralLightElements
        The elements of ``source``.
    basis : lighthit.shower_basis.ShowerBasis
    frequency_nodes : int
    prompt_config : lighthit.prompt.PromptConfig or None
    store : lighthit.ge2_kernel_store.Ge2KernelStore
    representation : str
        ``"basis"`` or ``"cells"``.

    Returns
    -------
    lighthit.transport.HybridTransportResponse

    Example
    -------
    Orders 0 and 1 need the first-entry tables of a data bundle, whose build
    takes minutes; the call is therefore not run here (it is run in
    ``tests/test_hybrid_basis.py`` on small tables):

    >>> kernel = model.kernel(config)  # README.md, "Tables"  # doctest: +SKIP
    >>> response = frozen_cone_hybrid(  # doctest: +SKIP
    ...     kernel, shower, elements=shower.elements, basis=ShowerBasis(), frequency_nodes=65,
    ...     prompt_config=None, store=kernel.ge2_kernel_store(), representation="basis")
    >>> response.method  # doctest: +SKIP
    'hybrid-basis'
    """
    from .transport import HybridTransportResponse  # the response type of the routes' layer
    began = perf_counter()
    timings = {}
    indices = frequency_indices(kernel.config.omega_per_ns, frequency_nodes)
    omega = kernel.config.omega_per_ns[indices]
    output_omega = (kernel.config.readout_omega_per_ns
                    if kernel.config.readout_omega_per_ns is not None else omega)
    edges = kernel.config.relative_time_edges_ns

    # 1. elements above threshold at the smallest phase index, in pieces
    stage = perf_counter()
    sample = kernel.medium.sample(kernel.wavelength.wavelength_nm)
    valid = elements.beta * float(np.min(sample["phase_index"])) > 1
    if not np.any(valid):
        raise ValueError("source is below Cherenkov threshold over the wavelength range")
    original_coefficient = float(elements.coefficient0.sum())
    if not np.all(valid):
        elements = elements.subset(valid)
    degree = int(kernel.config.source_degree)
    if basis.track_uid is not None and representation != "basis":
        raise ValueError("track_uid is supported only by the shower basis")
    pieces = source_pieces(elements, basis, int(kernel.config.azimuthal_degree))

    # 2. the basis of each piece
    compiled = [compile_two_fields(piece, basis, degree=degree, omega_per_ns=omega,
                                   representation=representation,
                                   lattice_cell_m=kernel.config.cell_m)
                for piece in pieces]
    timings["compile_seconds"] = perf_counter() - stage

    # 3. radial windows and the far-light screen
    positions = kernel.detector.positions_m
    looks = np.ascontiguousarray(-kernel.detector.orientations, float)
    area = np.asarray(kernel.detector.effective_area_m2, float)
    alpha = np.ascontiguousarray(kernel.acceptance()["alpha"], float)
    low, cache_high = kernel.config.radial_range_m
    high = cache_high if basis.radial_high_m is None else basis.radial_high_m
    if not low < high <= cache_high:
        raise ValueError("basis radial_high_m must lie inside the kernel radial range")
    wavelengths = kernel.wavelength.wavelength_nm
    attenuation = spectral_attenuation(kernel)
    peak_efficiency = float(np.max(kernel.detector.spectral_weight(wavelengths)))
    windows = [radial_window_counts(kernel, points_m=item.first.points_m(),
                                    photons=two_field_photons(kernel, item.first, item.second),
                                    receivers_m=positions, radial_window_m=(low, high),
                                    attenuation=attenuation, efficiency=peak_efficiency)
               for item in compiled]
    used = sum(window.used for window in windows)
    far = sum(window.far for window in windows)
    near = sum(window.near for window in windows)
    tail = sum(window.tail_pe for window in windows)
    if np.any(near):
        raise ValueError(
            f"{int(np.count_nonzero(near))} OMs have source points closer than "
            f"the validated radial minimum {low:g} m")
    radial_tail = screen_radial_tail(tail, basis, high)

    # 4. readout origins
    origins = readout_origins(elements, positions, group_index=float(np.min(sample["group_index"])),
                              radial_high_m=high, relative_time_edges_ns=edges)

    # 5. order >= 2 charge at omega = 0 of every OM in reach
    charge = np.zeros((len(positions), 3))
    scale0 = 1.0 / wavelengths ** 2
    scale2 = 1.0 / (wavelengths ** 2 * sample["phase_index"] ** 2)
    efficiency = np.array([float(kernel.detector.spectral_weight(float(w))) for w in wavelengths])
    out_scale = (kernel.wavelength.weight_nm * efficiency)[:, None] * area[None, :]
    stage = perf_counter()
    bundle = store.bundle(kernel, indices)
    timings["ge2_prepare_seconds"] = perf_counter() - stage
    stage = perf_counter()
    for item, window in zip(compiled, windows, strict=True):
        work = np.flatnonzero(window.used > 0)
        if len(work):
            zero0 = replace(item.first, channels=np.ascontiguousarray(item.first.channels[:, :, :1]))
            zero2 = replace(item.second, channels=np.ascontiguousarray(item.second.channels[:, :, :1]))
            charge[work, 2] += response_two_fields(
                bundle, zero0, zero2, receivers_m=positions[work],
                look_directions=looks[work], alpha=alpha, first_scale=scale0,
                second_scale=scale2, out_scale=out_scale[:, work],
                frequencies=slice(0, 1), radial_window_m=(low, high))[0].real
    timings["zero_apply_seconds"] = perf_counter() - stage

    # 6. orders 0 and 1, with the order >= 2 charge in the selection
    stage = perf_counter()
    prompt = kernel.transport_prompt(
        source, prompt_config, selection_extra_charge=charge[:, 2],
        time_origin_ns=origins.time_origin_ns if origins.local else None)
    timings["prompt_elapsed_seconds"] = perf_counter() - stage
    check_prompt_clock(prompt, edges, origins.time_origin_ns)
    charge[:, :2] = prompt.charge_orders_pe

    # 7. active OMs
    active = active_modules(charge, reachable=used > 0, prompt_charge_pe=prompt.charge_pe,
                            threshold_pe=kernel.config.threshold_pe)

    # 8. order >= 2 spectrum of the active OMs
    spectrum = np.zeros((len(omega), len(positions)), complex)
    stage = perf_counter()
    for item, window in zip(compiled, windows, strict=True):
        work = active & (window.used > 0)
        if np.any(work):
            spectrum[:, work] += response_two_fields(
                bundle, item.first, item.second, receivers_m=positions[work],
                look_directions=looks[work], alpha=alpha, first_scale=scale0,
                second_scale=scale2, out_scale=out_scale[:, work],
                radial_window_m=(low, high))
    timings["full_apply_seconds"] = perf_counter() - stage

    # 9. bins: prompt orders 0 and 1, order >= 2 from its spectrum
    stage = perf_counter()
    # omega = 0: the charge pass of step 5 (every reachable OM; the spectrum
    # pass covers the active OMs only), so the bins and the reported charge
    # of order >= 2 agree for every OM
    spectrum[0] = charge[:, 2]
    if not np.all(prompt.computed[active]):
        raise ValueError("prompt did not compute every hybrid-active OM")
    components = np.zeros((len(positions), len(edges) - 1, 3))
    components[active, :, :2] = prompt.bins_orders_pe[active]
    if np.any(active):
        components[active, :, 2] = ge2_bins(spectrum[:, active], omega_per_ns=omega,
                                            output_omega_per_ns=output_omega,
                                            time_origin_ns=origins.time_origin_ns[active],
                                            relative_time_edges_ns=edges)
    timings["readout_seconds"] = perf_counter() - stage
    elapsed = perf_counter() - began
    metadata = {
        **timings,
        "elapsed_seconds": elapsed,
        "rte_elapsed_seconds": elapsed - timings["prompt_elapsed_seconds"],
        "ge2_source": ("axial-slice shower basis with axial m=0 track"
                       if basis.track_uid is not None else
                       "axial-slice shower basis" if representation == "basis"
                       else "reference cloud-in-cell cells"),
        "ge2_basis": asdict(basis),
        "ge2_basis_summary": (
            {**{key: value for key, value in compiled[0].first.summary.items()
                if key != "photons"}, "cells": len(compiled[0].first.z_m)}
            if len(compiled) == 1 else
            {"cells": sum(len(item.first.z_m) for item in compiled),
             "components": [{"name": item.piece.label, "elements": len(item.piece.elements),
                             "cells": len(item.first.z_m),
                             "azimuthal_degree": item.first.azimuthal_degree}
                            for item in compiled]}),
        "ge2_kernel_store_bytes": store.nbytes,
        "radial_window_m": [float(low), float(high)],
        "radial_windowed_modules": int(np.count_nonzero(far)),
        "radial_source_points_skipped": int(far.sum()),
        "radial_source_points_used_min": int(used.min()),
        "radial_source_points_used_max": int(used.max()),
        "radial_tail_estimate_max_pe": float(tail.max()),
        "radial_tail_tolerance_pe": basis.radial_tail_tolerance_pe,
        "radial_tail": radial_tail,
        "time_origin": ("earliest local segment and fastest group flight"
                        if origins.local else "earliest element start and fastest group flight"),
        "source_extent_m": origins.source_extent_m,
        "source_time_span_ns": origins.source_time_span_ns,
        "source_elements": len(elements),
        "source_coefficient_fraction_dropped":
            1 - float(elements.coefficient0.sum()) / original_coefficient,
        "active_modules": int(active.sum()),
        "threshold_pe": kernel.config.threshold_pe,
        "wavelength_nodes": len(wavelengths),
        "azimuthal_degree": int(kernel.config.azimuthal_degree),
        "source_degree": degree,
        "spectrum_computed_orders": [2],
        "frequency_nodes_computed": len(omega),
        "frequency_nodes_readout": len(output_omega),
        "frequency_interpolation": "cubic after OM time-origin demodulation",
        **prompt_metadata(prompt),
    }
    return HybridTransportResponse(
        detector=kernel.detector, omega_per_ns=omega.copy(), relative_time_edges_ns=edges.copy(),
        spectrum_ge2_pe=spectrum.copy(), components_pe=components, charge_components_pe=charge,
        time_origin_ns=origins.time_origin_ns, active=active, method="hybrid-basis",
        metadata=metadata)
