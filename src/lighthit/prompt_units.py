r"""Order 1 of a source: units of one frozen cone, the screen of the OMs and the fine pass.

Why
---
Step 5 of :func:`lighthit.prompt.transport_prompt`. Order 1 counts the
light of every pencil of a cone (:mod:`lighthit.prompt_pencils`); the
grouped algorithm and the segment algorithm both take one cone per element.
A spectral cone opens at the phase index :math:`n_b` of every wavelength
node, so its order 1 is computed in *units*, each a set of nodes with one
cone frozen at one index; a cone frozen at the reference index is one unit
with all nodes. Most OMs of an event see too little light to pass the
threshold: a cheap screen of all units together picks the OMs that need the
fine pass with time bins.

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
:math:`\mu_{a,b}`          ``mua``, absorption of the node       1/m
:math:`L`                  :data:`SHARED_CONE_PATH_M`           m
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
:func:`order1_of_cone` runs step 5 of :func:`lighthit.prompt.transport_prompt`:

5. **Units** (:func:`cone_units`; :func:`band_units`): band :math:`b`
   holds the elements with :math:`\beta n_b > 1`, the cone at :math:`n_b`.
   With ``fuse_bands`` (grouped algorithm, elements) one shared unit holds
   the elements above threshold in every band, the cone at the mean index of
   the light left after :math:`L` of water (:func:`shared_cone_index`)

   .. math::
       \bar n = \frac{\sum_b s_{0,b}\, e^{-\mu_{a,b} L}\, n_b}
                     {\sum_b s_{0,b}\, e^{-\mu_{a,b} L}},

   and every band keeps a unit of its other elements. The yield
   :math:`s_{0,b} = w_b\,\eta_b/\lambda_b^2` is the Frank-Tamm photon yield
   per nm of the node (:math:`1/\lambda^2`) times its quadrature weight
   :math:`w_b` and the OM efficiency :math:`\eta_b`
   (:func:`lighthit.prompt.spectral_tables`). Then, where the screen
   applies (:func:`lighthit.prompt.screen_applies`):

   a. **screen** (:func:`screen_units`): the coarse charge
      :math:`\tilde q_1 = \sum_u \tilde q_{1,u}` of every unit :math:`u` at
      every computed OM (the screen pencils of
      :func:`lighthit.prompt_pencils.compress_screen`);
   b. **selection**: the fine pass runs where
      :math:`q_0 + q_e + m\max(\tilde q_1 + \epsilon, 0) \ge T`;
   c. **fine pass**: charge and time bins of every unit by
      :func:`lighthit.receiver_prompt.grouped_order1` or
      :func:`lighthit.receiver_segment.segment_order1`;
   d. **check** (:func:`lighthit.receiver_prompt.check_screen`): while
      :math:`\xi m < 1`, the OMs left at the screen with
      :math:`q_0 + q_e + \max(\tilde q_1 + \epsilon, 0)/\xi \ge T` go through
      steps c and d too, with :math:`\xi` over all fine OMs, until none is
      found.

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
from typing import TYPE_CHECKING

import numpy as np

from .order1_unit import LightUnit
from .prompt import Segments
from .receiver_prompt import SCREEN_LEVEL, ScreenCheck, check_screen, grouped_order1, screened_order1
from .receiver_segment import FULL_LEVEL, segment_order1
from .sources import CherenkovTrack

if TYPE_CHECKING:
    from .order1_unit import OMGeometry
    from .prompt import PromptConfig, PromptOMs, PromptSource
    from .receiver_segment import Order1Result
    from .transport import TransportKernel


#: Path in water :math:`L` over which the light of the shared cone is absorbed
#: before its index is averaged, m (:func:`shared_cone_index`). Against a cone per
#: band on Geant4 events of 1 TeV and an electron at 4 to 20 m from an OM
#: (``python scripts/route_speed/shared_cone.py``; ``docs/prompt.md``, "One cone
#: for all bands"), the order 1 of an OM is within 0.64 % (rms 0.08 to 0.24 %) with
#: 40 m, 0.93 % with 20 m and 1.85 % with the emitted light, 0 m.
SHARED_CONE_PATH_M = 40.0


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


def shared_cone_index(tables: dict) -> float:
    r"""Phase index of the cone that all bands share: the mean over the light left after :math:`L` of water.

    .. math::
        \bar n = \frac{\sum_b s_{0,b}\, e^{-\mu_{a,b} L}\, n_b}{\sum_b s_{0,b}\, e^{-\mu_{a,b} L}},
        \qquad L = 40\ \mathrm m .

    The OMs see the light that the water let through, and the water absorbs
    the ends of the spectrum first. The mean over the emitted light
    (:math:`L = 0`) counts light that does not arrive. One path serves OMs at every distance; its price is at
    :data:`SHARED_CONE_PATH_M`.

    Parameters
    ----------
    tables : dict
        :func:`lighthit.prompt.spectral_tables`.

    Returns
    -------
    float
        :math:`\bar n`, between the smallest and the largest :math:`n_b`.

    Example
    -------
    Two nodes of equal yield. In water that absorbs both alike the mean is
    the plain one; a node that keeps a third of its light on the way
    counts a third:

    >>> tables = dict(phase_index=np.array([1.35, 1.34]), s0w=np.array([1.0, 1.0]), mua=np.array([0.05, 0.05]))
    >>> round(shared_cone_index(tables), 6)
    1.345
    >>> tables["mua"] = np.array([0.05 + np.log(3.0) / SHARED_CONE_PATH_M, 0.05])
    >>> round(shared_cone_index(tables), 6)
    1.3425
    """
    absorption = np.asarray(tables["mua"], float)
    # counted from the clearest node, so that the weights never underflow together
    transmission = np.exp(-(absorption - absorption.min()) * SHARED_CONE_PATH_M)
    arriving = np.asarray(tables["s0w"], float) * transmission
    return float(np.sum(arriving * np.asarray(tables["phase_index"], float)) / np.sum(arriving))


def band_units(tables: dict, band_valid: list, *, fuse: bool) -> list[BandUnit]:
    r"""Bands computed together and the elements of each (step 5).

    Without fusion every band :math:`b` is a unit of its elements, the cone
    at :math:`n_b`. With fusion the first unit holds the elements above
    threshold in every band, the cone at :math:`\bar n` of
    :func:`shared_cone_index`, and every band keeps a unit of its other
    elements.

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
    Two nodes of equal weight in water that absorbs both alike, :math:`n = 1.35, 1.34`, so
    :math:`\bar n = 1.345`; element 0 is above threshold in both, element 1
    in the first only:

    >>> tables = dict(wavelength_nm=np.array([400.0, 500.0]), phase_index=np.array([1.35, 1.34]),
    ...               s0w=np.array([1.0, 1.0]), mua=np.array([0.05, 0.05]))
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
    fused_unit = BandUnit(bands=list(range(node_count)), valid=above_threshold_everywhere,
                          cone_index=shared_cone_index(tables), fused=True, tables=tables)
    other_units = [replace(unit, valid=unit.valid & ~above_threshold_everywhere) for unit in band_only_units]
    return [fused_unit] + other_units


@dataclass(frozen=True)
class SpectralUnit(LightUnit):
    """A unit of a cone (step 5): its light and the wavelength nodes it covers.

    Attributes
    ----------
    bands : list of int
        The wavelength nodes.
    fused : bool
        The shared unit of ``fuse_bands``.
    """
    bands: list[int]
    fused: bool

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


def cone_units(prepared: PromptSource, config: PromptConfig, *, tables: dict) -> SpectralUnits:
    """The units of a source (step 5): those of :func:`spectral_units`, or one for a cone at the reference index.

    Example
    -------
    ``tests/test_prompt_units.py`` compares both cones; the single unit of a
    frozen cone holds every element and every node:

    >>> import lighthit as lh
    >>> from lighthit import prompt
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0]])
    >>> tables = prompt.spectral_tables(kernel)
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> settings = prompt.PromptConfig()
    >>> prepared = prompt.prepare_source(kernel, track, settings, tables=tables, positions_m=np.array([[3.0, 0, 0]]))
    >>> units = cone_units(prepared, settings, tables=tables).units
    >>> len(units), units[0].bands == list(range(32)), units[0].elements is prepared.elements
    (1, True, True)
    """
    if prepared.spectral_cone:
        return spectral_units(prepared, config, tables=tables)
    every_band = list(range(len(tables["wavelength_nm"])))
    unit = SpectralUnit(elements=prepared.elements, segments=prepared.segments, tables=tables, config=config,
                        bands=every_band, fused=False)
    return SpectralUnits(units=[unit], fused=None)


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
    timings : dict
        Run time of each part of the screen, s.
    """
    coarse_pe: np.ndarray
    base_pe: np.ndarray
    work: np.ndarray
    fine: np.ndarray
    margin: float
    tolerance_pe: float
    threshold_pe: float
    timings: dict


def screen_units(kernel: TransportKernel, units: list, geometry: OMGeometry, *, oms: PromptOMs, work: np.ndarray,
                 order0_pe: np.ndarray, config: PromptConfig) -> Order1Screen:
    r"""The coarse order 1 of every unit and the OMs of the fine pass (steps 5a-b).

    .. math::
        \tilde q_1 = \sum_{units} \tilde q_{1,u}, \qquad
        \text{fine:}\quad q_0 + q_e + m\max(\tilde q_1 + \epsilon, 0) \ge T .

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    units : list of SpectralUnit
    geometry : lighthit.order1_unit.OMGeometry
        The OMs with the clocks of the source.
    oms : PromptOMs
        :math:`T` and :math:`q_e`.
    work : (W,) int array
        The computed OMs.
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
    >>> geometry = oms.geometry(prepared.origins_ns, polynomial)
    >>> screen = screen_units(kernel, units, geometry, oms=oms, work=np.arange(2), order0_pe=np.zeros(2),
    ...                       config=settings)
    >>> screen.coarse_pe.round(4), screen.fine
    (array([0.4726, 0.0022]), array([0]))
    """
    # a. the coarse charge of every unit
    coarse_pe = np.zeros(len(geometry))
    timings = {}
    for unit in units:
        result = screened_order1(kernel, unit, geometry, work)
        coarse_pe += result.charge
        add_timings(timings, result.metadata["timings"])

    # b. selection: q_0 + q_e + m max(q~_1 + eps, 0) >= T
    base_pe = order0_pe + oms.extra_pe
    tolerance_pe = config.batch_charge_tolerance_pe
    reach_pe = base_pe[work] + config.screen_margin * np.maximum(coarse_pe[work] + tolerance_pe, 0.0)
    fine = work[reach_pe >= oms.threshold_pe]
    return Order1Screen(coarse_pe=coarse_pe, base_pe=base_pe, work=work, fine=fine,
                        margin=config.screen_margin, tolerance_pe=tolerance_pe,
                        threshold_pe=oms.threshold_pe, timings=timings)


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
        Numerics of the units and the screen record.
    timings : dict
        Run time of each part of the computation, s.
    screen : Order1Screen or None
        The screen, if it ran.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    level: np.ndarray
    metadata: dict
    timings: dict
    screen: Order1Screen | None = None


@dataclass
class Order1Totals:
    r"""Order 1 summed over the units and the passes (steps 5a-d).

    Attributes
    ----------
    charge_pe : (N,) array
        :math:`\tilde q_1` of the OMs at the screen, :math:`q_1` of the fine ones, pe.
    bins_pe : (N, E - 1) array
        Bins of the fine OMs, pe.
    level : (N,) int8 array
        ``order1_level``.
    numerics : list of dict
        The metadata of every unit in the fine pass.
    timings : dict
        Run time of each part of the computation, s.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    level: np.ndarray
    numerics: list[dict]
    timings: dict

    @classmethod
    def empty(cls, geometry: OMGeometry) -> Order1Totals:
        """Totals of zero at every OM of ``geometry``.

        Example
        -------
        >>> from lighthit.order1_unit import OMGeometry
        >>> totals = Order1Totals.empty(OMGeometry(np.zeros((3, 3)), np.zeros((3, 3)), np.ones(3), np.zeros(3),
        ...                                        np.arange(5.0), np.ones(1)))
        >>> totals.charge_pe.shape, totals.bins_pe.shape
        ((3,), (3, 4))
        """
        om_count = len(geometry)
        return cls(charge_pe=np.zeros(om_count), bins_pe=np.zeros((om_count, len(geometry.edges_ns) - 1)),
                   level=np.zeros(om_count, dtype=np.int8), numerics=[], timings={})

    def add_screen(self, screen: Order1Screen) -> None:
        """Step 5a: take the coarse charge of the screen; its OMs are at the screen level."""
        self.charge_pe += screen.coarse_pe
        self.level[screen.work] = SCREEN_LEVEL
        add_timings(self.timings, screen.timings)

    def begin_fine_pass(self, targets: np.ndarray) -> None:
        """Step 5c: the OMs ``targets`` leave the screen level; the units replace their screen charge."""
        self.charge_pe[targets] = 0.0
        self.level[targets] = FULL_LEVEL

    def add_unit(self, number: int, targets: np.ndarray, result: Order1Result) -> None:
        """Step 5c: add order 1 of the unit ``number`` at the OMs ``targets``, with its run times and numerics.

        Example
        -------
        >>> from lighthit.order1_unit import OMGeometry
        >>> from lighthit.receiver_segment import Order1Result
        >>> totals = Order1Totals.empty(OMGeometry(np.zeros((2, 3)), np.zeros((2, 3)), np.ones(2), np.zeros(2),
        ...                                        np.arange(3.0), np.ones(1)))
        >>> fine = np.array([1])
        >>> totals.begin_fine_pass(fine)
        >>> totals.add_unit(0, fine, Order1Result(charge=np.array([0.0, 2.0]), bins=np.ones((2, 2)),
        ...                                       metadata=dict(timings={}, order1_groups_total=5)))
        >>> totals.charge_pe, totals.level, totals.numerics
        (array([0., 2.]), array([0, 2], dtype=int8), [{'order1_groups_total': 5}])
        """
        self.charge_pe[targets] += result.charge[targets]
        self.bins_pe[targets] += result.bins[targets]
        add_timings(self.timings, result.metadata.pop("timings"))
        if number == len(self.numerics):
            self.numerics.append(result.metadata)
        else:
            add_numerics(self.numerics[number], result.metadata)


def add_numerics(numerics: dict, added: dict) -> None:
    """Add the numerics of the OMs that the check of the screen computed to those of the same unit (step 5d).

    Example
    -------
    >>> numerics = dict(order1_groups_total=9, order1_surface_numerics={"3": {}},
    ...                 order1_oms_with_sources_inside_glass=[3])
    >>> add_numerics(numerics, dict(order1_groups_total=4, order1_surface_numerics={"1": {}},
    ...                             order1_oms_with_sources_inside_glass=[1]))
    >>> numerics["order1_groups_total"], numerics["order1_oms_with_sources_inside_glass"]
    (13, [1, 3])
    """
    numerics["order1_groups_total"] += added["order1_groups_total"]
    numerics["order1_surface_numerics"].update(added["order1_surface_numerics"])
    numerics["order1_oms_with_sources_inside_glass"] = sorted(
        numerics["order1_oms_with_sources_inside_glass"] + added["order1_oms_with_sources_inside_glass"])


def screen_record(screen: Order1Screen, check: ScreenCheck | None, level: np.ndarray) -> dict:
    r"""The ``order1_global_screen`` record of the metadata: the OMs at each level and the check (steps 5b, 5d).

    :math:`\xi` is ``inf`` when no fine OM has light; the record keeps None,
    which JSON can hold. ``widened_modules`` counts the fine OMs beyond the
    selection, once the check had to look for missed OMs.

    Example
    -------
    >>> screen = Order1Screen(coarse_pe=np.ones(3), base_pe=np.zeros(3), work=np.arange(3), fine=np.array([0]),
    ...                       margin=3.0, tolerance_pe=0.0, threshold_pe=1.0, timings={})
    >>> check = ScreenCheck(smallest_ratio=0.25, missed=np.empty(0, int))
    >>> record = screen_record(screen, check, np.array([2, 2, 1]))
    >>> record["fine_modules"], record["coarse_only_modules"], record["widened_modules"]
    (2, 1, 1)
    >>> dark = ScreenCheck(smallest_ratio=float("inf"), missed=None)
    >>> screen_record(screen, dark, np.array([2, 1, 1]))["coarse_over_fine_ratio_min"] is None
    True
    """
    record = {"enabled": True, "fine_modules": int(np.sum(level == FULL_LEVEL)),
              "coarse_only_modules": int(np.sum(level == SCREEN_LEVEL)), "margin": screen.margin}
    if check is not None:
        ratio = check.smallest_ratio
        record["coarse_over_fine_ratio_min"] = ratio if np.isfinite(ratio) else None
        if check.missed is not None:
            record["widened_modules"] = record["fine_modules"] - len(screen.fine)
    return record


def unit_record(unit: SpectralUnit, numerics: dict, *, tables: dict) -> dict:
    """The ``order1_by_wavelength`` entry of a unit: its wavelength (or those of the fused unit) and numerics."""
    wavelength_nm = (tables["wavelength_nm"][unit.label].tolist() if unit.fused
                     else float(tables["wavelength_nm"][unit.label]))
    return {"wavelength_nm": wavelength_nm, "fused_bands": unit.fused, "source_elements": len(unit.elements),
            **numerics}


def order1_of_cone(kernel: TransportKernel, prepared: PromptSource, config: PromptConfig, *, tables: dict,
                   oms: PromptOMs, work: np.ndarray, polynomial: np.ndarray, order0_pe: np.ndarray,
                   screened: bool) -> Order1Charges:
    r"""Order 1 of a source at the OMs ``work``: units, screen, fine pass and its check (steps 5a-d).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    prepared : PromptSource
        The elements, their cone, the algorithm and the clock origins.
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
        Run the screen (:func:`lighthit.prompt.screen_applies`).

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
    OM 0 gets the fine pass (level 2, :math:`q_1 = 0.5757`), OM 1 keeps its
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
    >>> result = order1_of_cone(kernel, prepared, settings, tables=tables, oms=oms, work=np.arange(2),
    ...                         polynomial=polynomial, order0_pe=np.zeros(2), screened=True)
    >>> result.level, result.charge_pe.round(4), result.metadata["order1_global_screen"]["fine_modules"]
    (array([2, 1], dtype=int8), array([0.5757, 0.0022]), 1)

    The same shower with its cone frozen at the reference index, one unit:

    >>> prepared = prompt.prepare_source(kernel, shower, settings, tables=tables, positions_m=oms.positions_m)
    >>> result = order1_of_cone(kernel, prepared, settings, tables=tables, oms=oms, work=np.arange(2),
    ...                         polynomial=polynomial, order0_pe=np.zeros(2), screened=True)
    >>> result.level, result.charge_pe.round(4)
    (array([2, 1], dtype=int8), array([0.7678, 0.0027]))
    """
    # 5. the units of the cone and the algorithm of order 1
    cone = cone_units(prepared, config, tables=tables)
    geometry = oms.geometry(prepared.origins_ns, polynomial)
    order1 = segment_order1
    if prepared.algorithm == "grouped":
        # Q of the source: the fused unit writes it, the bands after it read it
        order1 = partial(grouped_order1, full_spectrum_charge_pe=np.zeros(len(geometry)))
    totals = Order1Totals.empty(geometry)

    # 5a-b. screen and selection
    fine = work
    screen, check = None, None
    if screened:
        screen = screen_units(kernel, cone.units, geometry, oms=oms, work=work, order0_pe=order0_pe, config=config)
        totals.add_screen(screen)
        fine = screen.fine

    while fine is not None and len(fine):
        # 5c. fine pass: order 1 of every unit
        totals.begin_fine_pass(fine)
        for number, unit in enumerate(cone.units):
            totals.add_unit(number, fine, order1(kernel, unit, geometry, fine))
        if screen is None:
            break

        # 5d. the OMs that the screen may have missed go through 5c too
        check = check_screen(coarse_pe=screen.coarse_pe, fine_pe=totals.charge_pe, level=totals.level,
                             base_pe=screen.base_pe, tolerance_pe=screen.tolerance_pe, margin=screen.margin,
                             threshold_pe=screen.threshold_pe)
        fine = check.missed

    return Order1Charges(charge_pe=totals.charge_pe, bins_pe=totals.bins_pe, level=totals.level,
                         metadata=order1_record(prepared, cone, totals, screen=screen, check=check, tables=tables),
                         timings=totals.timings, screen=screen)


def order1_record(prepared: PromptSource, cone: SpectralUnits, totals: Order1Totals, *, screen: Order1Screen | None,
                  check: ScreenCheck | None, tables: dict) -> dict:
    """The metadata of step 5: the numerics of every unit of a spectral cone, or of the one unit, and the screen."""
    if prepared.spectral_cone:
        record = {"order1_spectral_cone": True, "order1_fused_bands": cone.fused,
                  "order1_by_wavelength": [unit_record(unit, numerics, tables=tables)
                                           for unit, numerics in zip(cone.units, totals.numerics)]}
    else:
        record = dict(totals.numerics[0]) if totals.numerics else {}
    if screen is not None:
        record["order1_global_screen"] = screen_record(screen, check, totals.level)
    return record
