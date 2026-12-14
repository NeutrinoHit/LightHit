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
                           spectral_tables`: yield of the
                           node, :math:`w_b\eta_b/\lambda_b^2`
:math:`\beta`              speed of an element over c           1
:math:`q_0`                order 0 of an OM                     pe
:math:`\tilde q_1`         order 1 of the screen                pe
:math:`q_1`                order 1 of the fine pass             pe
:math:`q_e`                ``selection_extra_charge``: light    pe
                           of the other orders at the OM
:math:`T,\ m`              ``PromptOMs.threshold_pe``, the      pe, 1
                           charge an OM needs to be kept;
                           ``screen_margin``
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

   and every band keeps a unit of its other elements. The weight
   :math:`s_{0,b} = w_b\,\eta_b/\lambda_b^2` is the Frank-Tamm photon yield
   per nm of the node (:math:`1/\lambda^2`) times its quadrature weight
   :math:`w_b` and the OM efficiency :math:`\eta_b`
   (:func:`lighthit.prompt.spectral_tables`). Then, with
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
from functools import partial
from typing import TYPE_CHECKING, Iterator

import numpy as np

from .prompt import Segments, order1
from .receiver_prompt import SCREEN_LEVEL, ScreenCheck, check_screen
from .receiver_segment import FULL_LEVEL
from .sources import CherenkovTrack

if TYPE_CHECKING:
    from .prompt import PromptConfig, PromptOMs, PromptSource
    from .receiver_segment import Order1Result
    from .sources import SpectralLightElements
    from .transport import TransportKernel


@dataclass(frozen=True)
class BandUnit:
    """The plan of a unit: its bands, the mask of its elements and its frozen index (step 5).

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
    bands: list[int]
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

    Notes
    -----
    With equal weights :math:`s_{0,b}`, :math:`\bar n` is the plain mean of
    the :math:`n_b`; a node of a larger weight pulls it towards its index.

    Example
    -------
    Two nodes of equal weight, :math:`n = 1.35, 1.34`, so
    :math:`\bar n = 1.345`; element 0 is above threshold in both, element 1
    in the first only:

    >>> tables = dict(wavelength_nm=np.array([400.0, 500.0]), phase_index=np.array([1.35, 1.34]),
    ...               s0w=np.array([1.0, 1.0]))
    >>> units = band_units(tables, [np.array([True, True]), np.array([True, False])], fuse=True)
    >>> [unit.bands for unit in units], units[0].valid.tolist(), round(units[0].cone_index, 3)
    ([[0, 1], [0], [1]], [True, False], 1.345)

    A node of weight 3 against 1 gives :math:`\bar n = (3 \cdot 1.35 + 1.34)/4 = 1.3475`,
    and without fusion every node keeps its own index:

    >>> tables["s0w"] = np.array([3.0, 1.0])
    >>> round(band_units(tables, [np.array([True]), np.array([True])], fuse=True)[0].cone_index, 4)
    1.3475
    >>> [unit.cone_index for unit in band_units(tables, [np.array([True]), np.array([True])], fuse=False)]
    [1.35, 1.34]
    """
    phase_index = np.asarray(tables["phase_index"], float)
    node_count = len(tables["wavelength_nm"])
    band_only_units = [BandUnit(bands=[band], valid=band_valid[band], cone_index=float(phase_index[band]),
                                fused=False, tables={key: value[band:band + 1] for key, value in tables.items()})
                       for band in range(node_count)]
    if not fuse:
        return band_only_units
    above_threshold_everywhere = np.logical_and.reduce(band_valid)
    s0 = np.asarray(tables["s0w"], float)
    fused_unit = BandUnit(bands=list(range(node_count)), valid=above_threshold_everywhere,
                          cone_index=float(np.sum(s0 * phase_index) / np.sum(s0)), fused=True, tables=tables)
    other_units = [replace(unit, valid=unit.valid & ~above_threshold_everywhere) for unit in band_only_units]
    return [fused_unit] + other_units


@dataclass(frozen=True)
class SpectralUnit:
    """A unit ready for order 1: its elements with the cone frozen, their segments and its settings (step 5).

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
    bands: list[int]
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
        (``order1_fused_bands`` of the metadata); None without fusion.
    """
    units: list[SpectralUnit]
    fused: dict | None


def spectral_units(prepared: PromptSource, config: PromptConfig, *, tables: dict) -> SpectralUnits:
    r"""Split the elements of a spectral cone into units with one frozen cone each (step 5).

    The units of :func:`band_units`, with ``fuse_bands`` for the grouped
    algorithm of elements (not of a track); band :math:`b` holds the
    elements with :math:`\beta n_b > 1`. The fused unit takes the fused
    faces and rings.

    The batch tolerance :math:`\epsilon` of ``config`` is shared by the
    units: a unit of the bands :math:`\mathcal B_u` gets

    .. math::
        \epsilon_u = \epsilon\,\frac{|\mathcal B_u|}{F B},

    with :math:`F = 2` when there is a fused unit and :math:`F = 1`
    otherwise. The single-band units hold at most :math:`B` bands and the
    fused unit all :math:`B`, so :math:`\sum_u \epsilon_u \le \epsilon`, the
    single :math:`\epsilon` that the selection of :func:`screen_units` adds;
    with :math:`F = 1` the fused unit alone would take :math:`\epsilon` and
    the sum could reach :math:`2\epsilon`.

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
    27 m away. The tables of the example kernel have :math:`B = 32` nodes,
    :math:`n_b` from 1.3300 to 1.3500; the slow elements pass
    :math:`\beta n_b > 1` where :math:`n_b > 1/0.745 = 1.3423`, on 14
    nodes, the other 300 elements on all 32. The threshold of the OMs is
    :math:`T = 0.01` pe, the margin :math:`m = 3`:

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

    The 15 units are the fused one and the 14 nodes of the slow elements; the
    fused one holds 400 - 100 = 300 elements.
    """
    elements = prepared.elements
    node_count = len(tables["wavelength_nm"])
    is_track = isinstance(prepared.source, CherenkovTrack)
    fuse = config.fuse_bands and prepared.algorithm == "grouped" and not is_track
    # eps_u = eps |B_u| / (F B): F = 2 shares eps between the fused unit and the single bands
    shares = 2 if fuse else 1
    band_config = replace(config, batch_charge_tolerance_pe=config.batch_charge_tolerance_pe / (shares * node_count))
    # band b holds the elements above the Cherenkov threshold there: beta n_b > 1
    band_valid = [elements.beta * n_b > 1 for n_b in tables["phase_index"]]
    planned = band_units(tables, band_valid, fuse=fuse)

    units = []
    for plan in planned:
        if not np.any(plan.valid):
            continue
        subset = elements if np.all(plan.valid) else elements.subset(plan.valid)
        subset = replace(subset, reference_phase_index=plan.cone_index, cone_model="frozen")
        if is_track:
            segments = Segments.of_track(replace(prepared.source, reference_phase_index=plan.cone_index))
        else:
            segments = Segments.of_elements(subset)
        unit_config = band_config
        if plan.fused:
            unit_config = replace(band_config, pixel_face=int(config.fused_pixel_face),
                                  ring_nodes=int(config.fused_ring_nodes),
                                  batch_charge_tolerance_pe=(config.batch_charge_tolerance_pe
                                                             * len(plan.bands) / (shares * node_count)))
        units.append(SpectralUnit(bands=plan.bands, fused=plan.fused, elements=subset, segments=segments,
                                  tables=plan.tables, config=unit_config))
    fused_record = None
    if fuse:
        fused_record = {"pixel_face": int(config.fused_pixel_face), "ring_nodes": int(config.fused_ring_nodes),
                        "cone_phase_index": planned[0].cone_index,
                        "fused_elements": int(np.count_nonzero(planned[0].valid))}
    return SpectralUnits(units=units, fused=fused_record)


def add_timings(total: dict, timings: dict) -> None:
    """Add the run times ``timings`` into ``total``, key by key.

    Parameters
    ----------
    total, timings : dict of float
        Run time of each part of the computation, s, keyed by the name of the part.

    Example
    -------
    >>> total = {"a": 1.0}
    >>> add_timings(total, {"a": 0.5, "b": 2.0})
    >>> total
    {'a': 1.5, 'b': 2.0}
    """
    for key, value in timings.items():
        total[key] = total.get(key, 0.0) + value


def order1_level(metadata: dict, *, count: int, computed: np.ndarray) -> np.ndarray:
    """Pop ``order1_level`` from the metadata of an order-1 call; all ``computed`` OMs are fine if it has none.

    Parameters
    ----------
    metadata : dict
        Metadata of :func:`lighthit.prompt.order1`; ``order1_level`` is removed.
    count : int
        The number of OMs, N.
    computed : (W,) int array
        The OMs of the call.

    Returns
    -------
    (N,) int8 array
        0 not computed, 1 screen only, 2 fine.

    Example
    -------
    >>> order1_level({}, count=3, computed=np.array([0, 2]))
    array([2, 0, 2], dtype=int8)
    >>> order1_level({"order1_level": np.array([1, 0, 0], dtype=np.int8)}, count=3, computed=np.array([0]))
    array([1, 0, 0], dtype=int8)
    """
    level = metadata.pop("order1_level", None)
    if level is None:
        level = np.zeros(count, dtype=np.int8)
        level[computed] = FULL_LEVEL
    return np.asarray(level)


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
        Run time of each part of the computation, s, keyed by the name of
        the part in :func:`lighthit.prompt.order1`.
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
    27 m away. The tables of the example kernel have :math:`B = 32` nodes,
    :math:`n_b` from 1.3300 to 1.3500; the slow elements pass
    :math:`\beta n_b > 1` where :math:`n_b > 1/0.745 = 1.3423`, on 14
    nodes, the other 300 elements on all 32. The threshold of the OMs is
    :math:`T = 0.01` pe, the margin :math:`m = 3`:
    OM 0 has :math:`\tilde q_1 = 0.4726` pe and :math:`3 \cdot 0.4726 \ge T`: fine.
    OM 1 has :math:`3 \cdot 0.0022 = 0.0066 < T`: it stays at the screen.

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
    om_count = len(oms.positions_m)
    coarse_pe = np.zeros(om_count)
    omission = np.zeros((om_count, 2))
    timings = {}
    for unit in units:
        result = order1(algorithm=prepared.algorithm, kernel=kernel, elements=unit.elements,
                        segments=unit.segments, positions_m=oms.positions_m, looks=oms.looks,
                        areas_m2=oms.areas_m2, origins_ns=prepared.origins_ns, work=work, tables=unit.tables,
                        polynomial=polynomial, edges_ns=oms.edges_ns, config=unit.config,
                        order0_charge=order0_pe, coarse_only=True)
        coarse_pe += result.charge
        omission += result.metadata.pop("order1_batch_omission", 0.)
        add_timings(timings, result.metadata["timings"])
    # selection: q_0 + q_e + m max(q~_1 + eps, 0) >= T
    base_pe = order0_pe + oms.extra_pe
    tolerance_pe = config.batch_charge_tolerance_pe
    reach_pe = base_pe[work] + config.screen_margin * np.maximum(coarse_pe[work] + tolerance_pe, 0.0)
    fine = work[reach_pe >= oms.threshold_pe]
    return Order1Screen(coarse_pe=coarse_pe, base_pe=base_pe, work=work, fine=fine,
                        margin=config.screen_margin, tolerance_pe=tolerance_pe,
                        threshold_pe=oms.threshold_pe, omission=omission, timings=timings)


@dataclass
class Order1Charges:
    r"""Order 1 at every OM with its levels and record (step 5).

    Attributes
    ----------
    charge_pe : (N,) array
        :math:`q_1` (fine) or :math:`\tilde q_1` (screen only), pe.
    bins_pe : (N, E - 1) array
        Bins of the fine OMs, pe.
    level : (N,) int8 array
        ``order1_level``: 0 not computed, 1 screen only, 2 fine.
    metadata : dict
        Per-unit numerics, the screen record, ``order1_batch_omission``.
    timings : dict
        Run time of each part of the computation, s, keyed by the name of
        the part in :func:`lighthit.prompt.order1`.
    screen : Order1Screen or None
        The screen of a spectral cone.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    level: np.ndarray
    metadata: dict
    timings: dict
    screen: Order1Screen | None = None


def fine_units(kernel: TransportKernel, units: list, *, prepared: PromptSource, oms: PromptOMs,
               targets: np.ndarray, polynomial: np.ndarray, order0_pe: np.ndarray) -> Iterator[Order1Result]:
    r"""Charge and bins of every unit at the OMs ``targets``, without screen (step 5c).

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
    27 m away. The tables of the example kernel have :math:`B = 32` nodes,
    :math:`n_b` from 1.3300 to 1.3500; the slow elements pass
    :math:`\beta n_b > 1` where :math:`n_b > 1/0.745 = 1.3423`, on 14
    nodes, the other 300 elements on all 32. The threshold of the OMs is
    :math:`T = 0.01` pe, the margin :math:`m = 3`:
    The fine charge of OM 0 is the sum over the 15 units:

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


@dataclass
class Order1Totals:
    r"""Order 1 summed over the units and the passes of a spectral cone (steps 5a-d).

    Attributes
    ----------
    charge_pe : (N,) array
        :math:`\tilde q_1` of the OMs at the screen, :math:`q_1` of the fine ones, pe.
    bins_pe : (N, E - 1) array
        Bins of the fine OMs, pe.
    level : (N,) int8 array
        ``order1_level``.
    omission : (N, 2) array
        Skipped batches and their charge.
    timings : dict
        Run time of each part of the computation, s.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    level: np.ndarray
    omission: np.ndarray
    timings: dict

    @classmethod
    def empty(cls, oms: PromptOMs) -> Order1Totals:
        """Totals of zero at every OM of ``oms``.

        Example
        -------
        >>> from types import SimpleNamespace
        >>> totals = Order1Totals.empty(SimpleNamespace(positions_m=np.zeros((3, 3)), edges_ns=np.arange(5.0)))
        >>> totals.charge_pe.shape, totals.bins_pe.shape, totals.omission.shape
        ((3,), (3, 4), (3, 2))
        """
        om_count = len(oms.positions_m)
        return cls(charge_pe=np.zeros(om_count), bins_pe=np.zeros((om_count, len(oms.edges_ns) - 1)),
                   level=np.zeros(om_count, dtype=np.int8), omission=np.zeros((om_count, 2)), timings={})

    def add_screen(self, screen: Order1Screen) -> None:
        """Step 5a: take the coarse charge of the screen; its OMs are at the screen level."""
        self.charge_pe += screen.coarse_pe
        self.omission += screen.omission
        add_timings(self.timings, screen.timings)
        self.level[screen.work] = SCREEN_LEVEL

    def forget_screen(self, fine: np.ndarray) -> None:
        """Step 5b: the charge and omission of the OMs ``fine`` are taken again by the fine pass."""
        self.charge_pe[fine] = 0.0
        self.omission[fine] = 0.0

    def add_fine_unit(self, result: Order1Result, fine: np.ndarray) -> dict:
        """Step 5c: add the fine order 1 of one unit at the OMs ``fine``.

        Returns
        -------
        dict
            The metadata of the unit that is not a total (its numerics).
        """
        unit_metadata = result.metadata
        self.charge_pe[fine] += result.charge[fine]
        self.bins_pe += result.bins
        self.omission += unit_metadata.pop("order1_batch_omission", 0.)
        unit_level = order1_level(unit_metadata, count=len(self.level), computed=fine)
        self.level = np.maximum(self.level, unit_level)
        add_timings(self.timings, unit_metadata.pop("timings"))
        return unit_metadata

    def add_check_pass(self, targets: np.ndarray, *, kernel: TransportKernel, units: list,
                       prepared: PromptSource, oms: PromptOMs, polynomial: np.ndarray,
                       order0_pe: np.ndarray) -> np.ndarray:
        """Step 5d: the fine pass of every unit at the OMs ``targets`` that the check adds.

        Parameters
        ----------
        targets : (V,) int array
            The OMs left at the screen that the check computes fine.
        kernel, units, prepared, oms, polynomial, order0_pe
            As in :func:`fine_units`.

        Returns
        -------
        (V,) array
            Their :math:`q_1`, pe; charge, bins, omission, timings and level
            of the call are updated.
        """
        self.charge_pe[targets] = 0.0
        self.omission[targets] = 0.0
        for result in fine_units(kernel, units, prepared=prepared, oms=oms, targets=targets,
                                 polynomial=polynomial, order0_pe=order0_pe):
            self.charge_pe[targets] += result.charge[targets]
            self.bins_pe[targets] += result.bins[targets]
            self.omission[:] += result.metadata.pop("order1_batch_omission", 0.)
            add_timings(self.timings, result.metadata.pop("timings"))
        self.level[targets] = FULL_LEVEL
        return self.charge_pe[targets]


def screen_record(*, fine_count: int, work_count: int, margin: float) -> dict:
    """The ``order1_global_screen`` record after the selection (step 5b).

    Example
    -------
    >>> screen_record(fine_count=1, work_count=3, margin=3.0)
    {'enabled': True, 'fine_modules': 1, 'coarse_only_modules': 2, 'margin': 3.0}
    """
    return {"enabled": True, "fine_modules": fine_count, "coarse_only_modules": work_count - fine_count,
            "margin": margin}


def add_check_to_record(record: dict, check: ScreenCheck, level: np.ndarray) -> None:
    r"""Add the result of the check (step 5d) to the ``order1_global_screen`` record.

    :math:`\xi` is ``inf`` when no fine OM has light; the record keeps None,
    which JSON can hold. After a widening the counts are those of ``level``.

    Example
    -------
    >>> record = screen_record(fine_count=1, work_count=3, margin=3.0)
    >>> add_check_to_record(record, ScreenCheck(smallest_ratio=float("inf"), widened=None), np.array([2, 1, 1]))
    >>> record["coarse_over_fine_ratio_min"]
    >>> check = ScreenCheck(smallest_ratio=0.25, widened=np.array([1]))
    >>> add_check_to_record(record, check, np.array([2, 2, 1]))
    >>> record["coarse_over_fine_ratio_min"], record["widened_modules"], record["fine_modules"]
    (0.25, 1, 2)
    """
    ratio = check.smallest_ratio
    record["coarse_over_fine_ratio_min"] = ratio if np.isfinite(ratio) else None
    if check.widened is not None:
        record["widened_modules"] = len(check.widened)
        record["fine_modules"] = int((level == FULL_LEVEL).sum())
        record["coarse_only_modules"] = int((level == SCREEN_LEVEL).sum())


def unit_record(unit: SpectralUnit, unit_metadata: dict, *, tables: dict) -> dict:
    """The ``order1_by_wavelength`` entry of a unit: its wavelength (or those of the fused unit) and numerics."""
    wavelength_nm = (tables["wavelength_nm"][unit.label].tolist() if unit.fused
                     else float(tables["wavelength_nm"][unit.label]))
    return {"wavelength_nm": wavelength_nm, "fused_bands": unit.fused, "source_elements": len(unit.elements),
            **unit_metadata}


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
    27 m away. The tables of the example kernel have :math:`B = 32` nodes,
    :math:`n_b` from 1.3300 to 1.3500; the slow elements pass
    :math:`\beta n_b > 1` where :math:`n_b > 1/0.745 = 1.3423`, on 14
    nodes, the other 300 elements on all 32. The threshold of the OMs is
    :math:`T = 0.01` pe, the margin :math:`m = 3`:
    OM 0 gets the fine pass (level 2, :math:`q_1 = 0.5705`), OM 1 keeps its
    screen charge (level 1, :math:`\tilde q_1 = 0.0022`); one fine OM:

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
    totals = Order1Totals.empty(oms)
    metadata = {"order1_spectral_cone": True, "order1_by_wavelength": []}
    fine_settings = dict(kernel=kernel, prepared=prepared, oms=oms, polynomial=polynomial, order0_pe=order0_pe)

    # 5. units
    cone_units = spectral_units(prepared, config, tables=tables)

    # 5a-b. screen and selection
    fine = work
    screen = None
    if screened:
        screen = screen_units(kernel, cone_units.units, prepared=prepared, oms=oms, work=work,
                              polynomial=polynomial, order0_pe=order0_pe, config=config)
        totals.add_screen(screen)
        fine = screen.fine
        metadata["order1_global_screen"] = screen_record(fine_count=len(fine), work_count=len(work),
                                                         margin=config.screen_margin)
        totals.forget_screen(fine)

    # 5c. fine pass
    if len(fine):
        for unit, result in zip(cone_units.units, fine_units(units=cone_units.units, targets=fine,
                                                             **fine_settings)):
            unit_metadata = totals.add_fine_unit(result, fine)
            metadata["order1_by_wavelength"].append(unit_record(unit, unit_metadata, tables=tables))

    # 5d. check of the screen: widen the selection while the screen was too low
    if screen is not None and len(fine):
        check = check_screen(coarse_pe=screen.coarse_pe, fine_pe=totals.charge_pe, fine=fine, work=work,
                             level=totals.level, base_pe=screen.base_pe, tolerance_pe=screen.tolerance_pe,
                             margin=config.screen_margin, threshold_pe=oms.threshold_pe,
                             fine_pass=partial(totals.add_check_pass, units=cone_units.units, **fine_settings))
        add_check_to_record(metadata["order1_global_screen"], check, totals.level)
    metadata["order1_batch_omission"] = totals.omission
    metadata["order1_fused_bands"] = cone_units.fused
    return Order1Charges(charge_pe=totals.charge_pe, bins_pe=totals.bins_pe, level=totals.level,
                         metadata=metadata, timings=totals.timings, screen=screen)


def frozen_order1(kernel: TransportKernel, prepared: PromptSource, config: PromptConfig, *, tables: dict,
                  oms: PromptOMs, work: np.ndarray, polynomial: np.ndarray,
                  order0_pe: np.ndarray) -> Order1Charges:
    r"""Order 1 of a cone frozen at the reference index: one call of :func:`order1` with all nodes (step 5).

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
    The same shower with its cone frozen at the reference index; OM 0 is
    fine (level 2), OM 1 stays at the screen (level 1):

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
    level = order1_level(metadata, count=len(oms.positions_m), computed=work)
    return Order1Charges(charge_pe=result.charge, bins_pe=result.bins, level=level,
                         metadata=metadata, timings=timings)
