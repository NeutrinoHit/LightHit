r"""Order 1 of a spectral cone: units of one frozen cone, the screen of the OMs and the fine pass.

Why
---
Step 5 of :func:`lighthit.prompt.transport_prompt`. Order 1 counts the
light of every pencil of a cone (:mod:`lighthit.prompt_pencils`); the
grouped algorithm and the segment algorithm both take one cone per element.
A spectral cone opens at the phase index :math:`n_b` of every wavelength
node, so its order 1 is computed in *units*, each a set of nodes with one
cone frozen at one index. Most OMs of an event see too little light to pass
the threshold; for a spectral cone a cheap screen of all units together
picks the OMs that need the fine pass with time bins. A cone frozen at the
reference index is one unit with all nodes (:func:`frozen_order1`), and
:func:`lighthit.receiver_prompt.grouped_order1` screens its OMs inside the
one call.

Notation
--------
=========================  ===================================  ==================
symbol                     name in the code                     unit
=========================  ===================================  ==================
:math:`b,\ B`              wavelength node, their number        1
:math:`n_b,\ \bar n`       phase index, index of the fused      1
                           unit
:math:`s_{0,b}`            ``s0w`` of :func:`lighthit.prompt.   1/nm
                           spectral_tables`
:math:`\beta`              speed of an element over c           1
:math:`q_0`                order 0 of an OM                     pe
:math:`\tilde q_1`         order 1 of the screen                pe
:math:`q_1`                order 1 of the fine pass             pe
:math:`q_e`                ``selection_extra_charge``           pe
:math:`T,\ m`              threshold, ``screen_margin``         pe, 1
:math:`\epsilon`           ``batch_charge_tolerance_pe``        pe
:math:`\xi`                smallest :math:`\tilde q_1/q_1` of   1
                           the fine OMs
=========================  ===================================  ==================

Method
------
5. **Units** (:func:`band_units`, :func:`spectral_units`): band :math:`b`
   holds the elements with :math:`\beta n_b > 1`, the cone at :math:`n_b`.
   With ``fuse_bands`` (grouped algorithm, elements) one shared unit holds
   the elements above threshold in every band, the cone at the
   :math:`s_0`-weighted mean index

   .. math::
       \bar n = \frac{\sum_b s_{0,b}\, n_b}{\sum_b s_{0,b}},

   and every band keeps a unit of its other elements. Then, with
   ``selection_extra_charge``, the grouped algorithm, ``screen`` and a
   nonzero threshold (:func:`spectral_order1`):

   a. **screen** (:func:`screen_units`): the coarse charge
      :math:`\tilde q_1 = \sum_u \tilde q_{1,u}` of every unit :math:`u` at
      every computed OM (the screen pencils of
      :func:`lighthit.prompt_pencils.compress_screen`);
   b. **selection**: the fine pass runs where
      :math:`q_0 + q_e + m\max(\tilde q_1 + \epsilon, 0) \ge T`;
   c. **fine pass** (:func:`fine_units`): charge and time bins of every unit;
   d. **check** (:func:`lighthit.receiver_prompt.check_screen`): while
      :math:`\xi m < 1`, the OMs left at the screen with
      :math:`q_0 + q_e + \max(\tilde q_1 + \epsilon, 0)/\xi \ge T` get the
      fine pass too, and :math:`\xi` is taken again over all fine OMs,
      until no OM is added.

The screen leaves an OM at ``order1_level`` 1 (:math:`\tilde q_1`, no
bins) when :math:`q_0 + q_e + m\max(\tilde q_1 + \epsilon, 0) < T`. This
keeps its true charge below :math:`T` only while :math:`q_1 \le m\,\tilde q_1`;
step d checks the ratio on the OMs of the fine pass, and
``tests/test_prompt_units.py`` checks that no OM above the threshold is
left. Measured on Geant4 electrons with ``python scripts/prompt_screen.py``
(``docs/prompt.md``, "Screen"): :math:`\xi` = 0.91 with the default
``screen_*`` settings on a 10 and a 100 GeV electron, 0.85-0.92 when one of
them is halved or doubled; no OM above the threshold missed.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Iterator

import numpy as np

from .prompt import Segments, order1
from .receiver_prompt import SCREEN_LEVEL, check_screen
from .receiver_segment import FULL_LEVEL
from .sources import CherenkovTrack

if TYPE_CHECKING:
    from .prompt import PromptConfig, PromptOMs, PromptSource
    from .receiver_segment import Order1Result
    from .sources import SpectralLightElements
    from .transport import TransportKernel


@dataclass(frozen=True)
class BandUnit:
    """Bands whose order 1 is computed together, and the elements that emit in them (step 5).

    Attributes
    ----------
    bands : list of int
        The wavelength nodes.
    valid : (N,) bool array
        The elements of the unit.
    cone_index : float
        Phase index of the frozen cone of the unit.
    fused : bool
        The shared unit of the elements above threshold in every band.
    tables : dict
        :func:`spectral_tables` on ``bands``.
    """
    bands: list
    valid: np.ndarray
    cone_index: float
    fused: bool
    tables: dict


def band_units(tables: dict, band_valid: list, *, fuse: bool) -> list[BandUnit]:
    r"""Bands computed together and the elements of each (step 5).

    Without fusion every band :math:`b` is a unit of its elements, the cone
    at :math:`n_b`. With fusion the first unit holds the elements above
    threshold in every band, the cone at

    .. math::
        \bar n = \frac{\sum_b s_{0,b}\, n_b}{\sum_b s_{0,b}},

    and every band keeps a unit of its other elements.

    Parameters
    ----------
    tables : dict
        :func:`spectral_tables`.
    band_valid : list of (N,) bool arrays
        The elements above threshold in every band.
    fuse : bool
        One shared unit.

    Returns
    -------
    list of BandUnit
        The shared unit first.

    Example
    -------
    >>> tables = dict(wavelength_nm=np.array([400.0, 500.0]), phase_index=np.array([1.35, 1.34]),
    ...               s0w=np.array([1.0, 1.0]))
    >>> units = band_units(tables, [np.array([True, True]), np.array([True, False])], fuse=True)
    >>> [unit.bands for unit in units], units[0].valid.tolist(), round(units[0].cone_index, 3)
    ([[0, 1], [0], [1]], [True, False], 1.345)
    """
    phase = np.asarray(tables["phase_index"], float)
    single = [BandUnit(bands=[band], valid=band_valid[band], cone_index=float(phase[band]), fused=False,
                       tables={key: value[band:band + 1] for key, value in tables.items()})
              for band in range(len(tables["wavelength_nm"]))]
    if not fuse:
        return single
    everywhere = np.logical_and.reduce(band_valid)
    weight = np.asarray(tables["s0w"], float)
    fused = BandUnit(bands=list(range(len(tables["wavelength_nm"]))), valid=everywhere,
                     cone_index=float(np.sum(weight * phase) / np.sum(weight)), fused=True, tables=tables)
    return [fused] + [replace(unit, valid=unit.valid & ~everywhere) for unit in single]


@dataclass(frozen=True)
class SpectralUnit:
    """Bands whose order 1 is computed together, with their elements (step 5).

    Attributes
    ----------
    bands : list of int
        The wavelength nodes.
    fused : bool
        The shared unit of ``fuse_bands``.
    elements : lighthit.sources.SpectralLightElements
        The elements of the unit, with the cone frozen at ``cone_index``.
    segments : Segments
        Their segments.
    tables : dict
        :func:`spectral_tables` on ``bands``.
    config : PromptConfig
        Its settings: the fused faces and rings, the batch tolerance of its
        bands.
    """
    bands: list
    fused: bool
    elements: SpectralLightElements
    segments: Segments
    tables: dict
    config: PromptConfig

    @property
    def label(self) -> int | list[int]:
        """The bands of a fused unit, the band of another."""
        return self.bands if self.fused else self.bands[0]


@dataclass(frozen=True)
class SpectralUnits:
    """The units of a spectral cone (step 5).

    Attributes
    ----------
    units : list of SpectralUnit
        Units with at least one element.
    fused : dict or None
        Faces, rings, cone index and elements of the shared unit
        (``order1_fused_bands`` of the metadata).
    """
    units: list
    fused: dict | None


def spectral_units(prepared: PromptSource, config: PromptConfig, *, tables: dict) -> SpectralUnits:
    r"""Split the elements of a spectral cone into units with one frozen cone each (step 5).

    The units of :func:`band_units`, with ``fuse_bands`` for the grouped
    algorithm of elements (not of a track); band :math:`b` holds the
    elements with :math:`\beta n_b > 1`. The fused unit takes the fused
    faces and rings. The batch tolerance is shared among the bands.

    Parameters
    ----------
    prepared : PromptSource
    config : PromptConfig
    tables : dict
        :func:`spectral_tables`.

    Returns
    -------
    SpectralUnits

    Example
    -------
    A shower of 400 elements; a quarter of them, of :math:`\beta = 0.745`,
    emit only on the nodes of the larger indices. One OM 3 m from it, one
    27 m away:

    >>> import lighthit as lh
    >>> from dataclasses import replace
    >>> from lighthit import prompt
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0], [0.0, 25.0, -10.0]])
    >>> shower = lh.SyntheticShower.gaussian(lh.SourcePose([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0),
    ...                                      charged_track_length_m=5.0, elements=400, seed=5)
    >>> beta = np.where(np.arange(400) % 4 == 0, 0.745, shower.elements.beta)
    >>> elements = replace(shower.elements, cone_model="spectral", beta=beta)
    >>> settings = prompt.PromptConfig(fuse_bands=True)
    >>> tables = prompt.spectral_tables(kernel)
    >>> oms = prompt.PromptOMs.of(kernel, np.zeros(2))
    >>> prepared = prompt.prepare_source(kernel, elements, settings, tables=tables, positions_m=oms.positions_m)
    >>> split = spectral_units(prepared, settings, tables=tables)
    >>> len(split.units), split.units[0].fused, len(split.units[0].elements), split.units[1].label
    (15, True, 300, 0)
    """
    elements = prepared.elements
    bands = len(tables["wavelength_nm"])
    band_config = replace(config, batch_charge_tolerance_pe=config.batch_charge_tolerance_pe / bands)
    fuse = (config.fuse_bands and prepared.algorithm == "grouped"
            and not isinstance(prepared.source, CherenkovTrack))
    band_valid = [elements.beta * phase > 1 for phase in tables["phase_index"]]
    raw = band_units(tables, band_valid, fuse=fuse)

    units = []
    for unit in raw:
        if not np.any(unit.valid):
            continue
        subset = elements if np.all(unit.valid) else elements.subset(unit.valid)
        subset = replace(subset, reference_phase_index=unit.cone_index, cone_model="frozen")
        if isinstance(prepared.source, CherenkovTrack):
            segments = Segments.of_track(replace(prepared.source, reference_phase_index=unit.cone_index))
        else:
            segments = Segments.of_elements(subset)
        unit_config = band_config
        if unit.fused:
            unit_config = replace(band_config, pixel_face=int(config.fused_pixel_face),
                                  ring_nodes=int(config.fused_ring_nodes),
                                  batch_charge_tolerance_pe=(config.batch_charge_tolerance_pe
                                                             * len(unit.bands) / bands))
        units.append(SpectralUnit(bands=unit.bands, fused=unit.fused, elements=subset, segments=segments,
                                  tables=unit.tables, config=unit_config))
    fused = ({"pixel_face": int(config.fused_pixel_face), "ring_nodes": int(config.fused_ring_nodes),
              "cone_phase_index": raw[0].cone_index,
              "fused_elements": int(np.count_nonzero(raw[0].valid))} if fuse else None)
    return SpectralUnits(units=units, fused=fused)


@dataclass
class Order1Screen:
    r"""The coarse order 1 of the screen and the OMs it selects (steps 5a-b).

    Attributes
    ----------
    coarse_pe : (N,) array
        :math:`\tilde q_1` summed over the units, pe.
    base_pe : (N,) array
        :math:`q_0 + q_e`, pe.
    work : (W,) int array
        The computed OMs.
    fine : (F,) int array
        The OMs selected for the fine pass.
    margin : float
        :math:`m`.
    tolerance_pe : float
        :math:`\epsilon`, pe.
    threshold_pe : float
        :math:`T`, pe.
    omission : (N, 2) array
        Skipped batches and their charge (0: no batch is skipped).
    timings : dict
        s.
    """
    coarse_pe: np.ndarray
    base_pe: np.ndarray
    work: np.ndarray
    fine: np.ndarray
    margin: float
    tolerance_pe: float
    threshold_pe: float
    omission: np.ndarray
    timings: dict


def screen_units(kernel: TransportKernel, units: list, *, prepared: PromptSource, oms: PromptOMs,
                 work: np.ndarray, polynomial: np.ndarray, order0_pe: np.ndarray,
                 config: PromptConfig) -> Order1Screen:
    r"""The coarse order 1 of every unit and the OMs of the fine pass (steps 5a-b).

    .. math::
        \tilde q_1 = \sum_{units} \tilde q_{1,u}, \qquad
        \text{fine:}\quad q_0 + q_e + m\max(\tilde q_1 + \epsilon, 0) \ge T .

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    units : list of SpectralUnit
    prepared : PromptSource
        Clock origins.
    oms : PromptOMs
    work : (W,) int array
        The computed OMs.
    polynomial : (K,) array
        :func:`acceptance_polynomial`.
    order0_pe : (N,) array
        :math:`q_0`, pe.
    config : PromptConfig
        ``screen_margin``, ``batch_charge_tolerance_pe``.

    Returns
    -------
    Order1Screen

    Notes
    -----
    ``tests/test_prompt_units.py`` checks that no OM above the threshold is
    left at the screen.

    Example
    -------
    A shower of 400 elements; a quarter of them, of :math:`\beta = 0.745`,
    emit only on the nodes of the larger indices. One OM 3 m from it, one
    27 m away:

    >>> import lighthit as lh
    >>> from dataclasses import replace
    >>> from lighthit import prompt
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0], [0.0, 25.0, -10.0]])
    >>> shower = lh.SyntheticShower.gaussian(lh.SourcePose([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0),
    ...                                      charged_track_length_m=5.0, elements=400, seed=5)
    >>> beta = np.where(np.arange(400) % 4 == 0, 0.745, shower.elements.beta)
    >>> elements = replace(shower.elements, cone_model="spectral", beta=beta)
    >>> settings = prompt.PromptConfig(fuse_bands=True)
    >>> tables = prompt.spectral_tables(kernel)
    >>> oms = prompt.PromptOMs.of(kernel, np.zeros(2))
    >>> prepared = prompt.prepare_source(kernel, elements, settings, tables=tables, positions_m=oms.positions_m)
    >>> polynomial = prompt.acceptance_polynomial(kernel.acceptance()["alpha"])
    >>> units = spectral_units(prepared, settings, tables=tables).units
    >>> screen = screen_units(kernel, units, prepared=prepared, oms=oms, work=np.arange(2), polynomial=polynomial,
    ...                       order0_pe=np.zeros(2), config=settings)
    >>> screen.coarse_pe.round(4), screen.fine
    (array([0.4726, 0.0022]), array([0]))
    """
    coarse_pe = np.zeros(len(oms.positions_m))
    omission = np.zeros((len(oms.positions_m), 2))
    timings = {}
    for unit in units:
        result = order1(algorithm=prepared.algorithm, kernel=kernel, elements=unit.elements,
                        segments=unit.segments, positions_m=oms.positions_m, looks=oms.looks,
                        areas_m2=oms.areas_m2, origins_ns=prepared.origins_ns, work=work, tables=unit.tables,
                        polynomial=polynomial, edges_ns=oms.edges_ns, config=unit.config,
                        order0_charge=order0_pe, coarse_only=True)
        coarse_pe += result.charge
        omission += result.metadata.pop("order1_batch_omission", 0.)
        for key, value in result.metadata["timings"].items():
            timings[key] = timings.get(key, 0.0) + value
    base_pe = order0_pe + oms.extra_pe
    tolerance_pe = config.batch_charge_tolerance_pe
    fine = work[(base_pe[work] + config.screen_margin * np.maximum(coarse_pe[work] + tolerance_pe, 0.0))
                >= oms.threshold_pe]
    return Order1Screen(coarse_pe=coarse_pe, base_pe=base_pe, work=work, fine=fine,
                        margin=config.screen_margin, tolerance_pe=tolerance_pe,
                        threshold_pe=oms.threshold_pe, omission=omission, timings=timings)


@dataclass
class Order1Charges:
    """Order 1 at every OM with its levels and record (step 5).

    Attributes
    ----------
    charge_pe : (N,) array
        :math:`q_1` (fine) or :math:`\\tilde q_1` (screen only), pe.
    bins_pe : (N, E - 1) array
        Bins of the fine OMs, pe.
    level : (N,) int8 array
        ``order1_level``: 0 not computed, 1 screen only, 2 fine.
    metadata : dict
        Per-unit numerics, the screen record, ``order1_batch_omission``.
    timings : dict
        s.
    screen : Order1Screen or None
        The screen of a spectral cone.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    level: np.ndarray
    metadata: dict
    timings: dict
    screen: Order1Screen | None = None


def add_timings(total: dict, timings: dict) -> None:
    """Add the run times ``timings`` into ``total``, key by key.

    Parameters
    ----------
    total, timings : dict of float
        s.

    Example
    -------
    >>> total = {"a": 1.0}
    >>> add_timings(total, {"a": 0.5, "b": 2.0})
    >>> total
    {'a': 1.5, 'b': 2.0}
    """
    for key, value in timings.items():
        total[key] = total.get(key, 0.0) + value


def fine_units(kernel: TransportKernel, units: list, *, prepared: PromptSource, oms: PromptOMs,
               targets: np.ndarray, polynomial: np.ndarray, order0_pe: np.ndarray) -> Iterator[Order1Result]:
    """Charge and bins of every unit at the OMs ``targets``, without screen (step 5c).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    units : list of SpectralUnit
    prepared : PromptSource
        Algorithm and clock origins.
    oms : PromptOMs
    targets : (F,) int array
        The OMs.
    polynomial : (K,) array
        :func:`acceptance_polynomial`.
    order0_pe : (N,) array
        :math:`q_0`, pe.

    Yields
    ------
    lighthit.receiver_segment.Order1Result
        One per unit, computed when it is asked for (the bins of all
        units together would hold many copies of the bin table).

    Example
    -------
    A shower of 400 elements; a quarter of them, of :math:`\beta = 0.745`,
    emit only on the nodes of the larger indices. One OM 3 m from it, one
    27 m away:

    >>> import lighthit as lh
    >>> from dataclasses import replace
    >>> from lighthit import prompt
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0], [0.0, 25.0, -10.0]])
    >>> shower = lh.SyntheticShower.gaussian(lh.SourcePose([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0),
    ...                                      charged_track_length_m=5.0, elements=400, seed=5)
    >>> beta = np.where(np.arange(400) % 4 == 0, 0.745, shower.elements.beta)
    >>> elements = replace(shower.elements, cone_model="spectral", beta=beta)
    >>> settings = prompt.PromptConfig(fuse_bands=True)
    >>> tables = prompt.spectral_tables(kernel)
    >>> oms = prompt.PromptOMs.of(kernel, np.zeros(2))
    >>> prepared = prompt.prepare_source(kernel, elements, settings, tables=tables, positions_m=oms.positions_m)
    >>> polynomial = prompt.acceptance_polynomial(kernel.acceptance()["alpha"])
    >>> units = spectral_units(prepared, settings, tables=tables).units
    >>> results = fine_units(kernel, units, prepared=prepared, oms=oms, targets=np.array([0]),
    ...                      polynomial=polynomial, order0_pe=np.zeros(2))
    >>> round(sum(float(result.charge[0]) for result in results), 4)
    0.5705
    """
    for unit in units:
        yield order1(algorithm=prepared.algorithm, kernel=kernel, elements=unit.elements, segments=unit.segments,
                     positions_m=oms.positions_m, looks=oms.looks, areas_m2=oms.areas_m2,
                     origins_ns=prepared.origins_ns, work=targets, tables=unit.tables, polynomial=polynomial,
                     edges_ns=oms.edges_ns, config=replace(unit.config, screen=False), order0_charge=order0_pe)


def spectral_order1(kernel: TransportKernel, prepared: PromptSource, config: PromptConfig, *, tables: dict,
                    oms: PromptOMs, work: np.ndarray, polynomial: np.ndarray, order0_pe: np.ndarray,
                    screened: bool) -> Order1Charges:
    r"""Order 1 of a spectral cone: units, screen, fine pass and its check (steps 5a-d).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    prepared : PromptSource
    config : PromptConfig
    tables : dict
        :func:`spectral_tables`.
    oms : PromptOMs
    work : (W,) int array
        The computed OMs.
    polynomial : (K,) array
        :func:`acceptance_polynomial`.
    order0_pe : (N,) array
        :math:`q_0`, pe.
    screened : bool
        Run the screen (``selection_extra_charge`` given, grouped algorithm,
        ``config.screen`` and a nonzero threshold).

    Returns
    -------
    Order1Charges

    Example
    -------
    A shower of 400 elements; a quarter of them, of :math:`\beta = 0.745`,
    emit only on the nodes of the larger indices. One OM 3 m from it, one
    27 m away:

    >>> import lighthit as lh
    >>> from dataclasses import replace
    >>> from lighthit import prompt
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0], [0.0, 25.0, -10.0]])
    >>> shower = lh.SyntheticShower.gaussian(lh.SourcePose([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0),
    ...                                      charged_track_length_m=5.0, elements=400, seed=5)
    >>> beta = np.where(np.arange(400) % 4 == 0, 0.745, shower.elements.beta)
    >>> elements = replace(shower.elements, cone_model="spectral", beta=beta)
    >>> settings = prompt.PromptConfig(fuse_bands=True)
    >>> tables = prompt.spectral_tables(kernel)
    >>> oms = prompt.PromptOMs.of(kernel, np.zeros(2))
    >>> prepared = prompt.prepare_source(kernel, elements, settings, tables=tables, positions_m=oms.positions_m)
    >>> polynomial = prompt.acceptance_polynomial(kernel.acceptance()["alpha"])
    >>> result = spectral_order1(kernel, prepared, settings, tables=tables, oms=oms, work=np.arange(2),
    ...                          polynomial=polynomial, order0_pe=np.zeros(2), screened=True)
    >>> result.level, result.charge_pe.round(4), result.metadata["order1_global_screen"]["fine_modules"]
    (array([2, 1], dtype=int8), array([0.5705, 0.0022]), 1)
    """
    count = len(oms.positions_m)
    charge = np.zeros(count)
    bins = np.zeros((count, len(oms.edges_ns) - 1))
    level = np.zeros(count, dtype=np.int8)
    omission = np.zeros((count, 2))
    timings = {}
    metadata = {"order1_spectral_cone": True, "order1_by_wavelength": []}
    split = spectral_units(prepared, config, tables=tables)

    # a-b. screen and selection
    fine = work
    screen = None
    if screened:
        screen = screen_units(kernel, split.units, prepared=prepared, oms=oms, work=work,
                              polynomial=polynomial, order0_pe=order0_pe, config=config)
        charge += screen.coarse_pe
        omission += screen.omission
        add_timings(timings, screen.timings)
        level[work] = SCREEN_LEVEL
        fine = screen.fine
        metadata["order1_global_screen"] = {"enabled": True, "fine_modules": len(fine),
                                            "coarse_only_modules": len(work) - len(fine),
                                            "margin": config.screen_margin}
        charge[fine] = 0.0
        omission[fine] = 0.0

    # c. fine pass
    if len(fine):
        for unit, result in zip(split.units, fine_units(kernel, split.units, prepared=prepared, oms=oms,
                                                        targets=fine, polynomial=polynomial,
                                                        order0_pe=order0_pe)):
            unit_metadata = result.metadata
            charge[fine] += result.charge[fine]
            bins += result.bins
            omission += unit_metadata.pop("order1_batch_omission", 0.)
            unit_level = unit_metadata.pop("order1_level", None)
            if unit_level is None:
                unit_level = np.zeros(count, dtype=np.int8)
                unit_level[fine] = FULL_LEVEL
            level = np.maximum(level, unit_level)
            add_timings(timings, unit_metadata.pop("timings"))
            wavelength_nm = (tables["wavelength_nm"][unit.label].tolist() if unit.fused
                             else float(tables["wavelength_nm"][unit.label]))
            metadata["order1_by_wavelength"].append({"wavelength_nm": wavelength_nm, "fused_bands": unit.fused,
                                                     "source_elements": len(unit.elements), **unit_metadata})

    # d. check of the screen: widen the selection while the screen was too low
    if screen is not None and len(fine):
        def fine_pass(targets: np.ndarray) -> np.ndarray:
            """The fine pass of every unit at the OMs ``targets`` that the check adds (step d).

            Parameters
            ----------
            targets : (V,) int array
                The OMs left at the screen that the check computes fine.

            Returns
            -------
            (V,) array
                Their :math:`q_1`, pe; charge, bins, omission and level of the
                call are updated.
            """
            charge[targets] = 0.0
            omission[targets] = 0.0
            for result in fine_units(kernel, split.units, prepared=prepared, oms=oms, targets=targets,
                                     polynomial=polynomial, order0_pe=order0_pe):
                charge[targets] += result.charge[targets]
                bins[targets] += result.bins[targets]
                omission[:] += result.metadata.pop("order1_batch_omission", 0.)
                add_timings(timings, result.metadata.pop("timings"))
            level[targets] = FULL_LEVEL
            return charge[targets]

        check = check_screen(coarse_pe=screen.coarse_pe, fine_pe=charge, fine=fine, work=work, level=level,
                             base_pe=screen.base_pe, tolerance_pe=screen.tolerance_pe, margin=config.screen_margin,
                             threshold_pe=oms.threshold_pe, fine_pass=fine_pass)
        # xi is inf when no fine OM has light; JSON keeps None for it
        ratio = check.smallest_ratio
        metadata["order1_global_screen"]["coarse_over_fine_ratio_min"] = ratio if np.isfinite(ratio) else None
        if check.widened is not None:
            metadata["order1_global_screen"]["widened_modules"] = len(check.widened)
            metadata["order1_global_screen"]["fine_modules"] = int((level == FULL_LEVEL).sum())
            metadata["order1_global_screen"]["coarse_only_modules"] = int((level == SCREEN_LEVEL).sum())
    metadata["order1_batch_omission"] = omission
    metadata["order1_fused_bands"] = split.fused
    return Order1Charges(charge_pe=charge, bins_pe=bins, level=level, metadata=metadata, timings=timings,
                         screen=screen)


def frozen_order1(kernel: TransportKernel, prepared: PromptSource, config: PromptConfig, *, tables: dict,
                  oms: PromptOMs, work: np.ndarray, polynomial: np.ndarray,
                  order0_pe: np.ndarray) -> Order1Charges:
    """Order 1 of a cone frozen at the reference index: one call of :func:`order1` with all nodes (step 5).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    prepared : PromptSource
    config : PromptConfig
    tables : dict
        :func:`spectral_tables`.
    oms : PromptOMs
    work : (W,) int array
        The computed OMs.
    polynomial : (K,) array
        :func:`acceptance_polynomial`.
    order0_pe : (N,) array
        :math:`q_0`, pe.

    Returns
    -------
    Order1Charges

    Notes
    -----
    With the grouped algorithm, ``config.screen`` and a nonzero threshold
    :func:`lighthit.receiver_prompt.grouped_order1` screens the OMs inside
    the call.

    Example
    -------
    The same shower with its cone frozen at the reference index:

    >>> import lighthit as lh
    >>> from lighthit import prompt
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0], [0.0, 25.0, -10.0]])
    >>> shower = lh.SyntheticShower.gaussian(lh.SourcePose([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0),
    ...                                      charged_track_length_m=5.0, elements=400, seed=5)
    >>> settings = prompt.PromptConfig()
    >>> tables = prompt.spectral_tables(kernel)
    >>> oms = prompt.PromptOMs.of(kernel, np.zeros(2))
    >>> prepared = prompt.prepare_source(kernel, shower, settings, tables=tables, positions_m=oms.positions_m)
    >>> polynomial = prompt.acceptance_polynomial(kernel.acceptance()["alpha"])
    >>> result = frozen_order1(kernel, prepared, settings, tables=tables, oms=oms, work=np.arange(2),
    ...                        polynomial=polynomial, order0_pe=np.zeros(2))
    >>> result.level, result.charge_pe.round(4)
    (array([2, 1], dtype=int8), array([0.7566, 0.0027]))
    """
    result = order1(algorithm=prepared.algorithm, kernel=kernel, elements=prepared.elements,
                    segments=prepared.segments, positions_m=oms.positions_m, looks=oms.looks,
                    areas_m2=oms.areas_m2, origins_ns=prepared.origins_ns, work=work, tables=tables,
                    polynomial=polynomial, edges_ns=oms.edges_ns, config=config, order0_charge=order0_pe,
                    selection_extra_charge=oms.extra_pe)
    metadata = result.metadata
    timings = metadata.pop("timings")
    level = metadata.pop("order1_level", None)
    if level is None:
        level = np.zeros(len(oms.positions_m), dtype=np.int8)
        level[work] = FULL_LEVEL
    return Order1Charges(charge_pe=result.charge, bins_pe=result.bins, level=np.asarray(level),
                         metadata=metadata, timings=timings)
