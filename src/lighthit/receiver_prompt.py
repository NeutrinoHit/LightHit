r"""Order 1 of a shower at the first entry into the glass: screening, selection of the OMs and the fine pass.

Why
---
The compressed pencils of a shower (:func:`lighthit.prompt_pencils.compress`) are
grouped per OM (:meth:`lighthit.receiver_first_atlas.FirstEntryAtlas.pencil_groups`)
and read from the order-1 tables of the glass bundle. Most OMs of an event
see too little light to pass the threshold; a cheap charge-only screening
on coarse pencils picks the OMs that need the fine pass with its time bins.
The tables depend on the spectrum: the full spectrum of the kernel reads
the adaptive atlas (:mod:`lighthit.receiver_first_adaptive`), one band of
it the band tables (:mod:`lighthit.receiver_first_spectral`), any other
spectrum the glass geometry (:mod:`lighthit.receiver_geometry`).

Notation
--------
=========================  ===================================  ==================
symbol                     name in the code                     unit
=========================  ===================================  ==================
:math:`q_0`                ``order0_charge``, order 0 of an OM  pe
:math:`\tilde q_1`         coarse (screening) order 1           pe
:math:`q_1`                fine order 1                         pe
:math:`q_e`                ``selection_extra_charge``, other    pe
                           light counted for the selection
:math:`m`                  ``config.screen_margin``             1
:math:`T`                  ``kernel.config.threshold_pe``       pe
:math:`A`                  ``areas``, collection area           m\ :sup:`2`
:math:`Q`                  full-spectrum order 1 of the OM in   pe
                           the last event
:math:`B`                  wavelengths of the kernel            1
:math:`\xi`                smallest :math:`\tilde q_1/q_1` of   1
                           the fine OMs
:math:`\epsilon`           ``tolerance_pe`` of                  pe
                           :func:`check_screen`; 0 here
=========================  ===================================  ==================

Method
------
:func:`grouped_order1`, for the OMs ``work``:

1. **Screening** (:meth:`FirstEntryPrompt.screen`): coarse pencils
   (:func:`lighthit.prompt_pencils.compress_screen`) grouped in angle cells
   of ratio :data:`SCREEN_THETA_RATIO` and in two emission-time cells
   (:data:`CHARGE_ONLY_CLOCK_STEP_NS`), charge only, in one compiled loop
   over the OMs (:func:`lighthit._receiver_screening.screen_batch`).
2. **Selection**: the fine pass runs where
   :math:`q_0 + q_e + m\max(\tilde q_1, 0) \ge T`.
3. **Fine pass** (:meth:`FirstEntryPrompt.evaluate`): the fine pencils,
   optionally with a coarser parent hierarchy, grouped with the full
   settings and read with time bins; the time budget of a band is
   :math:`\epsilon_{band}\,|q| + 10^{-3}|Q|/(B A)`
   (:data:`lighthit.receiver_first_spectral.BAND_RELATIVE_TOLERANCE`,
   :data:`COMMON_CHARGE_BUDGET`).
4. **Check of the screening** (:func:`check_screen`): if the smallest
   :math:`\tilde q_1/q_1` of the selected OMs, :math:`\xi`, gives
   :math:`\xi m < 1`, the screening may have missed OMs; those with
   :math:`q_0 + q_e + \max(\tilde q_1, 0)/\xi \ge T` get the fine pass
   too, :math:`\xi` is taken again over all fine OMs, and so on until no OM
   is added.

The OMs left at the screening keep :math:`\tilde q_1` and no bins
(``order1_level`` 1); the fine ones have level 2.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from inspect import signature
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Callable

import numpy as np

from .receiver import SphereSurface
from .receiver_segment import FULL_LEVEL, PHASE_FUNCTION_TOLERANCE, Order1Result

if TYPE_CHECKING:
    from ._receiver_screening import ScreenCharges
    from .prompt import PromptConfig, Segments
    from .receiver_first_spectral import PreparedBand
    from .sources import SpectralLightElements
    from .transport import TransportKernel

#: Emission-time cell of the screening groups, ns. The charge does not
#: depend on the emission time, so one step longer than any clock is
#: enough. A cell is :math:`\lfloor\tau/\Delta\rfloor`: with
#: :math:`\Delta = 10^{300}` a clock :math:`\tau < 0` before the origin of
#: the OM falls in cell :math:`-1` and :math:`\tau \ge 0` in cell 0. With
#: :math:`\Delta =` ``math.inf``, :math:`\tau/\Delta` is :math:`-0.0` for
#: :math:`\tau < 0`, :math:`\lfloor -0.0\rfloor = -0.0` counts as cell 0, and
#: the two cells merge: the groups, and so the screened charges, change.
#: The value is kept so that the screening stays as it was.
CHARGE_ONLY_CLOCK_STEP_NS = 1e300

#: Relative width of the angle cells of the screening, against
#: ``merge_theta_ratio`` = 0.08 of the fine pass: a coarser grouping only for
#: the selection, guarded by step 4.
SCREEN_THETA_RATIO = .3

#: Budget of the bin L1 error of the full spectrum, relative to the charge;
#: :math:`1/\sqrt N = 0.002` for :math:`N = 2.5\cdot 10^5` pe, so it is below
#: the Poisson error of every OM with fewer photoelectrons.
COMMON_RELATIVE_TOLERANCE = .002

#: Share of the full-spectrum charge :math:`Q` added to the budget of every
#: band, divided among the :math:`B` bands: the bands together get at most
#: :math:`10^{-3} Q` more, half of :data:`COMMON_RELATIVE_TOLERANCE`.
#: Chosen by hand. :math:`Q` is the last full-spectrum charge of the OM on
#: this kernel (``kernel._first_entry_common_charge``): the budget of a band
#: depends on what the kernel computed before, and is 0 when it computed no
#: full spectrum for that OM.
COMMON_CHARGE_BUDGET = .001

#: Screening level in ``order1_level``.
SCREEN_LEVEL = 1


@dataclass(frozen=True)
class OpticalUnit:
    """The tables an optics reads (:meth:`FirstEntryPrompt.optical_unit`).

    Attributes
    ----------
    common : bool
        The full spectrum of the kernel: the adaptive atlas.
    band : lighthit.receiver_first_spectral.PreparedBand or None
        The band tables of a single stored band; None with ``common`` or
        for the geometry.
    """
    common: bool
    band: PreparedBand | None


@dataclass(frozen=True)
class OMOrder1:
    """Order 1 of one OM after the collection area (in :func:`grouped_order1`).

    Attributes
    ----------
    index : int
        The OM.
    charge : float
        Charge, pe.
    bins : (E - 1,) array
        Time bins, pe; empty for the screening.
    metadata : dict
        Numerics of the groups and the lookup.
    """
    index: int
    charge: float
    bins: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class OMResponse:
    """Order 1 of one OM before the collection area (:meth:`FirstEntryPrompt.evaluate`).

    Attributes
    ----------
    charge : float
        Charge per unit area.
    bins : (E - 1,) array
        Charge per time bin per unit area.
    metadata : dict
        Counts of groups and pencils, timings and the time-budget record.
    """
    charge: float
    bins: np.ndarray
    metadata: dict


class FirstEntryPrompt:
    """The order-1 tables of a kernel's glass bundle and their use for one OM.

    Attributes
    ----------
    directory : Path
        The bundle.
    surface : SphereSurface
        The glass.
    fine : FirstEntryAtlas
        ``q1-reference``, the full-spectrum atlas.
    adaptive : AdaptiveFirstEntry
        ``q1-adaptive``.
    geometry : ReceiverGeometry
        ``geometry``.
    spectral : SpectralFirstEntry or None
        ``q1-bands`` if the bundle has it.
    radius_range : tuple of two floats
        Distances covered by every table, m; pencils outside are skipped
        when grouping.
    """

    def __init__(self, kernel: TransportKernel) -> None:
        """Load and check the tables of ``kernel.config.first_entry_tables``.

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel
            Kernel with a glass bundle.

        Example
        -------
        ``tests/test_receiver_prompt.py`` builds a small bundle and loads it.
        """
        from .prompt import spectral_tables
        from .receiver_first_adaptive import AdaptiveFirstEntry
        from .receiver_first_atlas import FirstEntryAtlas
        from .receiver_geometry import ReceiverGeometry
        directory = kernel.config.first_entry_tables
        if directory is None:
            raise FileNotFoundError('first-entry Q1 needs a prepared first_entry_tables directory')
        self.directory = Path(directory)
        self.surface = SphereSurface(kernel._receiver_contract()['radius_m'])
        self.fine = FirstEntryAtlas.load(self.directory / 'q1-reference')
        self.fine.validate(tables=spectral_tables(kernel), surface=self.surface, g=kernel.medium.g)
        self.adaptive = AdaptiveFirstEntry.load(self.directory / 'q1-adaptive', fine=self.fine)
        self.geometry = ReceiverGeometry.load(self.directory / 'geometry')
        self.spectral = None
        if (self.directory / 'q1-bands/manifest.json').exists():
            from .receiver_first_spectral import SpectralFirstEntry
            self.spectral = SpectralFirstEntry.load(self.directory / 'q1-bands')
            if self.spectral.radius_m != self.fine.radius_m or self.spectral.g != self.fine.g:
                raise ValueError('spectral Q1 tables belong to another receiver geometry')
            self.spectral.check_geometry(self.geometry)
        if not np.isclose(self.geometry.g, kernel.medium.g, rtol=0, atol=PHASE_FUNCTION_TOLERANCE):
            raise ValueError('geometry CDF belongs to another phase function')
        R = float(self.fine.radius_m)
        ranges = [self.fine.radii_m, self.adaptive.coarse.radii_m, np.asarray(self.geometry.radii_unit, float) * R]
        if self.spectral is not None:
            ranges.append(self.spectral.radii_m)
        self.radius_range = (max(float(r[0]) for r in ranges), min(float(r[-1]) for r in ranges))

    def screen(self, pencils: dict, positions: np.ndarray, looks: np.ndarray, origins: np.ndarray,
               targets: np.ndarray, polynomial: np.ndarray, config: PromptConfig, tables: dict) -> ScreenCharges | None:
        """Step 1: the coarse charge of the OMs ``targets``, or None where the screening does not apply.

        The same charges as :meth:`evaluate` with ``coarse=True`` OM by OM,
        in OM batches on threads (:func:`lighthit.prompt.thread_count`).
        None for an optics without its own tables, or when a radial rule
        is ill-conditioned (the caller then screens OM by OM).

        Parameters
        ----------
        pencils : dict
            Screening pencils (:func:`lighthit.prompt_pencils.compress_screen`)
            with ``_first_entry_shape``.
        positions, looks : (N, 3) arrays
            OM centres (m) and unit looks.
        origins : (N,) array
            Clock origins, ns.
        targets : (T,) int array
            OMs to screen.
        polynomial : (<=4,) array
            Cubic acceptance.
        config : lighthit.prompt.PromptConfig
            Grouping settings.
        tables : dict
            Optics.

        Returns
        -------
        lighthit._receiver_screening.ScreenCharges or None

        Example
        -------
        ``tests/test_receiver_prompt.py`` compares it with :meth:`evaluate`.
        """
        from concurrent.futures import ThreadPoolExecutor
        from . import _receiver_first_groups
        from ._portable import same_values
        from ._receiver_screening import GAUSS_ETA, GAUSS_WEIGHTS, ScreenCharges, inverse_angle_rule, screen_batch
        from .prompt import thread_count
        from .receiver_first_atlas import theta_cells
        from .receiver_first_rows import optical_tables
        common = all(same_values(tables[key], self.fine.tables[key]) for key in self.fine.tables)
        band = None if self.spectral is None else self.spectral.band(tables)
        if not common and band is None:
            return None
        polynomial = np.pad(np.asarray(polynomial, float), (0, 4 - len(polynomial)))
        if (not all(np.isfinite(a).all() for a in (positions, looks, origins, polynomial))
                or not np.allclose(np.linalg.norm(looks, axis=1), 1., rtol=0, atol=1e-12)):
            raise ValueError('finite receiver geometry and unit propagation looks required')
        rule = inverse_angle_rule(eta=GAUSS_ETA, weight=GAUSS_WEIGHTS)
        cells = theta_cells(float(config.merge_theta_min), SCREEN_THETA_RATIO)
        source = dict(
            position=pencils['position'], direction=pencils['direction'], w0=pencils['w0'], w2=pencils['w2'],
            clocks=pencils['time'], major=pencils['major'], var_major=pencils['var_major'],
            var_minor=pencils['var_minor'], shape=pencils['_first_entry_shape'], polynomial=polynomial,
            R=self.fine.radius_m, radial_log_step=float(config.merge_log_r), clock_step=CHARGE_ONLY_CLOCK_STEP_NS,
            theta_min=float(config.merge_theta_min), theta_ratio=SCREEN_THETA_RATIO,
            speed_ref=float(np.max(self.fine.tables['speed'])), gauss_x=rule.tangent, gauss_w=rule.weighted_sec2,
            covariance_tolerance=1 / float(config.smoothing_factor) ** 2, selected=None, radial_only=True,
            hierarchy_parent=pencils.get('hierarchy_parent'), next_node=pencils.get('next_node'),
            hierarchy_smoothing=float(config.smoothing_factor), theta_thresholds=cells.thresholds,
            theta_lut=cells.lut, theta_first=cells.first, geometry_ids=None, geometry_count=0,
            hierarchy_time_var=None, hierarchy_time_var_max=0., r_min=self.radius_range[0],
            r_max=self.radius_range[1])
        # Numba passes the arguments by position, after receiver, look and origin
        names = list(signature(_receiver_first_groups.pencil_groups.py_func).parameters)[3:]
        source_arguments = tuple(source[name] for name in names)
        if common:
            from ._receiver_first_lookup import charge_groups
            atlas = self.adaptive.coarse
            optics = atlas.tables
            evaluate = charge_groups
            lookup = (np.log(atlas.radii_m), atlas.radius_m, atlas.g, optics['mut'], optics['mus'], optics['s0w'],
                      optics['s2w'], float(np.max(optics['speed'])), atlas.hit_charge, atlas.miss_charge)
        else:
            from ._receiver_band_first import charge_only
            bands = self.spectral
            optics = optical_tables(tables)
            evaluate = charge_only
            lookup = (bands.radius_m, bands.g, np.log(bands.radii_m), float(bands.tables['mut'][band]),
                      float(bands.tables['mus'][band]), float(bands.tables['speed'][band]), float(optics['s0w'][0]),
                      float(optics['s2w'][0]), bands.hit_charge[band], bands.miss_charge[band])

        def block(ids: np.ndarray) -> ScreenCharges:
            """The screened charges of the OMs ``ids``."""
            return screen_batch(positions=positions, looks=looks, origins=origins, targets=ids,
                                source_arguments=source_arguments, evaluate=evaluate, lookup_arguments=lookup)

        count = min(len(targets), thread_count())
        if count == 0:
            return ScreenCharges(np.empty(0), np.empty(0, dtype=int), np.empty(0, dtype=int))
        chunks = np.array_split(np.asarray(targets, np.int64), count)
        try:
            if count == 1:
                return block(chunks[0])
            with ThreadPoolExecutor(max_workers=count) as pool:
                parts = list(pool.map(block, chunks))
            return ScreenCharges(*(np.concatenate([part[field] for part in parts]) for field in range(3)))
        except ValueError as error:
            # an ill-conditioned radial rule: the caller screens OM by OM
            if not str(error).startswith('finite radial quadrature'):
                raise
            return None

    def optical_unit(self, tables: dict) -> OpticalUnit:
        """Which tables ``tables`` read, decided once before the loop over the OMs.

        Parameters
        ----------
        tables : dict
            Optics.

        Returns
        -------
        OpticalUnit

        Example
        -------
        ``tests/test_receiver_prompt.py`` evaluates the three kinds.
        """
        from ._portable import same_values
        from .receiver_first_rows import optical_tables
        from .receiver_first_spectral import PreparedBand
        common = all(same_values(tables[key], self.fine.tables[key]) for key in self.fine.tables)
        band = None if common or self.spectral is None else self.spectral.band(tables)
        if band is None:
            return OpticalUnit(common=common, band=None)
        return OpticalUnit(common=common, band=PreparedBand(band=band, tables=optical_tables(tables)))

    def evaluate(self, pencils: dict, receiver: np.ndarray, look: np.ndarray, origin: float, polynomial: np.ndarray,
                 config: PromptConfig, tables: dict, edges: np.ndarray, *, coarse: bool = False,
                 absolute_time_budget: float = 0., unit: OpticalUnit | None = None) -> OMResponse:
        """Order 1 of one OM: its groups, then the tables of the optics.

        Parameters
        ----------
        pencils : dict
            Compressed pencils.
        receiver, look : (3,) arrays
            OM centre (m) and unit look.
        origin : float
            Clock origin, ns.
        polynomial : (<=4,) array
            Cubic acceptance.
        config : lighthit.prompt.PromptConfig
            Grouping settings.
        tables : dict
            Optics.
        edges : (E,) array
            Time edges, ns; empty for the charge only.
        coarse : bool
            The screening grouping of step 1, radial pencil rules only.
        absolute_time_budget : float
            :math:`B_{abs}` of a band, per unit area.
        unit : OpticalUnit, optional
            :meth:`optical_unit` of ``tables``, found once by the caller.

        Returns
        -------
        OMResponse

        Example
        -------
        ``tests/test_receiver_prompt.py`` compares it with the screening.
        """
        merge = (replace(config, merge_tau_ns=CHARGE_ONLY_CLOCK_STEP_NS, merge_theta_ratio=SCREEN_THETA_RATIO)
                 if coarse else config)
        stage = perf_counter()
        grouping = self.fine.pencil_groups(
            pencils=pencils, receiver=receiver, look=look, polynomial=polynomial, config=merge, origin_ns=origin,
            covariance_tolerance=pencils.get('_covariance_tolerance', 1 / (float(config.smoothing_factor) ** 2)),
            radial_only=coarse, radius_range=self.radius_range)
        groups = grouping.groups
        metadata = grouping.metadata
        metadata['group_seconds'] = perf_counter() - stage
        stage = perf_counter()
        unit = self.optical_unit(tables) if unit is None else unit
        lookup = dict(radii=groups.radii, angles=groups.angles, clocks=groups.clocks, spreads=groups.spreads,
                      moments=groups.moments, time_edges_ns=edges)
        if unit.common:
            response = self.adaptive.sum_groups(**lookup, relative_tolerance=COMMON_RELATIVE_TOLERANCE)
            metadata.update(response.numerics)
            metadata['full_spectrum'] = True
        elif unit.band is not None:
            response = self.spectral.sum_groups(**lookup, tables=tables, geometry=self.geometry,
                                                absolute_tolerance=absolute_time_budget, prepared=unit.band)
            metadata.update(response.numerics, partial_spectrum=True, prepared_band=True)
        else:
            response = self.geometry.sum_groups(**lookup, surface=self.surface, tables=tables)
            metadata.update(partial_spectrum=True, absolute_tail_bound=response.tail_bound)
        metadata['lookup_seconds'] = perf_counter() - stage
        return OMResponse(charge=response.charge, bins=response.bins, metadata=metadata)


def first_entry_backend(kernel: TransportKernel) -> FirstEntryPrompt:
    """The kernel's :class:`FirstEntryPrompt`, loaded once and kept on the kernel.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel

    Returns
    -------
    FirstEntryPrompt

    Example
    -------
    ``tests/test_receiver_prompt.py`` runs events through it.
    """
    backend = getattr(kernel, '_first_entry_prompt', None)
    if backend is None:
        backend = FirstEntryPrompt(kernel)
        kernel._first_entry_prompt = backend
    return backend


@dataclass(frozen=True)
class ScreenCheck:
    r"""The check of the screening on the OMs of the fine pass (step 4).

    Attributes
    ----------
    smallest_ratio : float
        :math:`\xi = \min \tilde q_1/q_1` over the OMs computed fine at the
        end of the check, the added ones included; ``inf`` when no fine OM
        has light.
    widened : (V,) int array or None
        The OMs left at the screening that the check computed fine, in the
        order it added them; None when :math:`\xi m \ge 1` on the OMs of the
        selection.
    """
    smallest_ratio: float
    widened: np.ndarray | None


def smallest_screen_ratio(*, coarse_pe: np.ndarray, fine_pe: np.ndarray, fine: np.ndarray) -> float:
    r"""The smallest ratio of the screened to the fine charge over the fine OMs (step 4).

    .. math::
        \xi = \max\Bigl(0,\ \min_{j\ \mathrm{fine},\ q_{1,j} > 0}
        \frac{\tilde q_{1,j}}{q_{1,j}}\Bigr).

    A fine OM without light, :math:`q_1 = 0`, says nothing of the ratio and
    is left out; a screened charge :math:`\tilde q_1 \le 0` under light
    gives :math:`\xi = 0`. A charge that is not finite (NaN, inf) on a fine
    OM raises ``ValueError``: no ratio, and so no bound, follows from it.

    Parameters
    ----------
    coarse_pe : (N,) array
        :math:`\tilde q_1`, pe.
    fine_pe : (N,) array
        :math:`q_1`, pe.
    fine : (F,) int array
        The fine OMs.

    Returns
    -------
    float
        :math:`\xi`; ``inf`` when no fine OM has light (none, too).

    Example
    -------
    >>> smallest_screen_ratio(coarse_pe=np.array([1.0, 0.3, 0.0]), fine_pe=np.array([2.0, 0.4, 0.0]),
    ...                       fine=np.arange(3))
    0.5
    """
    fine = np.asarray(fine, dtype=np.int64)
    if not (np.all(np.isfinite(coarse_pe[fine])) and np.all(np.isfinite(fine_pe[fine]))):
        raise ValueError("the screened and the fine charges of the fine OMs must be finite")
    lit = fine[fine_pe[fine] > 0]
    if not len(lit):
        return float('inf')
    return max(float((coarse_pe[lit] / fine_pe[lit]).min()), 0.0)


def check_screen(*, coarse_pe: np.ndarray, fine_pe: np.ndarray, fine: np.ndarray, work: np.ndarray,
                 level: np.ndarray, base_pe: np.ndarray, tolerance_pe: float, margin: float, threshold_pe: float,
                 fine_pass: Callable[[np.ndarray], np.ndarray]) -> ScreenCheck:
    r"""Widen the selection until no OM left at the screening can reach the threshold (step 4).

    The selection gave the fine pass to the OMs with
    :math:`q_0 + q_e + m\max(\tilde q_1 + \epsilon, 0) \ge T`. If
    :math:`\xi m < 1` (:func:`smallest_screen_ratio` over the fine OMs) an
    OM left at the screening may still reach :math:`T`, and the check
    iterates:

    1. the OMs left at the screening with
       :math:`q_0 + q_e + \max(\tilde q_1 + \epsilon, 0)/\xi \ge T` are
       computed fine (``fine_pass``); for :math:`\xi = 0` all of them are;
    2. :math:`\xi` is taken again over all fine OMs, the added ones
       included;
    3. repeat until step 1 adds no OM.

    The one assumption: an OM not computed fine has a ratio
    :math:`\tilde q_1/q_1` no smaller than the smallest one measured,
    :math:`\xi`, so its charge is at most
    :math:`\max(\tilde q_1 + \epsilon, 0)/\xi`. The iteration ends because
    every pass adds at least one OM of the finite set ``work`` or stops: at
    most ``len(work)`` passes. :func:`grouped_order1` and
    :func:`lighthit.prompt_units.spectral_order1` share this rule.

    Parameters
    ----------
    coarse_pe : (N,) array
        :math:`\tilde q_1`, pe.
    fine_pe : (N,) array
        :math:`q_1` of the fine OMs, pe.
    fine : (F,) int array
        The fine OMs of the selection; with none, :math:`\xi = \infty` and
        the check adds no OM.
    work : (W,) int array
        The computed OMs.
    level : (N,) int array
        ``order1_level``; :data:`SCREEN_LEVEL` for the OMs left at the
        screening.
    base_pe : (N,) array
        :math:`q_0 + q_e`, pe.
    tolerance_pe : float
        :math:`\epsilon`, pe.
    margin : float
        :math:`m`.
    threshold_pe : float
        :math:`T`, pe.
    fine_pass : callable
        Computes the OMs it is given fine, stores their charge, bins and
        level for the caller, and returns their :math:`q_1`, pe.

    Returns
    -------
    ScreenCheck

    Raises
    ------
    ValueError
        If a charge of a fine OM, or :math:`\tilde q_1` or
        :math:`q_0 + q_e` of a computed OM, is not finite.

    Example
    -------
    The screening saw half the light of the fine OM 0 and a quarter of that
    of OM 1. With :math:`m = 1.5`, :math:`\xi m = 0.75 < 1`: the first pass
    adds OM 1 (:math:`0.6/0.5 \ge 1`), whose ratio 0.25 makes the second
    pass add OM 2 (:math:`0.3/0.25 \ge 1`); OM 3 stays
    (:math:`0.2/0.25 < 1`):

    >>> true_pe = np.array([2.0, 2.4, 0.6, 0.4])
    >>> settings = dict(fine=np.array([0]), work=np.arange(4), level=np.array([2, 1, 1, 1]),
    ...                 base_pe=np.zeros(4), tolerance_pe=0.0, threshold_pe=1.0,
    ...                 fine_pass=lambda oms: true_pe[oms])
    >>> coarse_pe, fine_pe = np.array([1.0, 0.6, 0.3, 0.2]), np.array([2.0, 0.0, 0.0, 0.0])
    >>> check_screen(coarse_pe=coarse_pe, fine_pe=fine_pe, margin=3.0, **settings).widened is None
    True
    >>> check = check_screen(coarse_pe=coarse_pe, fine_pe=fine_pe, margin=1.5, **settings)
    >>> check.widened, check.smallest_ratio
    (array([1, 2]), 0.25)
    """
    fine = np.asarray(fine, dtype=np.int64)
    charge_pe = np.array(fine_pe, dtype=float)
    is_fine = np.zeros(len(charge_pe), bool)
    is_fine[fine] = True
    if not (np.all(np.isfinite(coarse_pe[work])) and np.all(np.isfinite(base_pe[work]))):
        raise ValueError("the screened charge and q0 + qe of the computed OMs must be finite")
    smallest = smallest_screen_ratio(coarse_pe=coarse_pe, fine_pe=charge_pe, fine=fine)
    if not smallest * margin < 1.0:
        return ScreenCheck(smallest_ratio=smallest, widened=None)
    left = work[level[work] == SCREEN_LEVEL]
    passes = []
    while True:
        # 1. an OM left at the screening has q1 <= max(q1~ + eps, 0)/xi
        left = left[~is_fine[left]]
        if smallest > 0:
            added = left[base_pe[left] + np.maximum(coarse_pe[left] + tolerance_pe, 0.0) / smallest
                         >= threshold_pe]
        else:
            added = left
        if not len(added):
            break
        charge_pe[added] = fine_pass(added)
        is_fine[added] = True
        passes.append(added)
        # 2. xi over all fine OMs
        smallest = smallest_screen_ratio(coarse_pe=coarse_pe, fine_pe=charge_pe, fine=np.flatnonzero(is_fine))
    widened = np.concatenate(passes) if passes else left[:0]
    return ScreenCheck(smallest_ratio=smallest, widened=widened)


def grouped_order1(kernel: TransportKernel, elements: SpectralLightElements, segments: Segments,
                   positions: np.ndarray, looks: np.ndarray, areas: np.ndarray, origins: np.ndarray,
                   work: np.ndarray, tables: dict, polynomial: np.ndarray, edges: np.ndarray,
                   config: PromptConfig, order0_charge: np.ndarray, *, coarse_only: bool = False,
                   selection_extra_charge: np.ndarray | None = None, reuse_geometry: bool = False) -> Order1Result:
    """Order 1 of a shower at the OMs ``work``: screening, selection, fine pass and its check (steps 1-4).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Kernel with a glass bundle.
    elements, segments
        Light elements and their segments (:func:`lighthit.prompt_pencils.compress`).
    positions, looks : (N, 3) arrays
        OM centres (m) and unit looks.
    areas : (N,) array
        Collection areas, m\\ :sup:`2`.
    origins : (N,) array
        Clock origins, ns.
    work : (W,) int array
        OMs to compute.
    tables : dict
        Optics.
    polynomial : (<=4,) array
        Cubic acceptance.
    edges : (E,) array
        Time edges, ns.
    config : lighthit.prompt.PromptConfig
        Grouping and screening settings.
    order0_charge : (N,) array
        :math:`q_0`, pe.
    coarse_only : bool
        Only the screening.
    selection_extra_charge : (N,) array, optional
        :math:`q_e`, pe.
    reuse_geometry : bool
        Share the geometry of pencils with equal positions in the fine pass.

    Returns
    -------
    lighthit.receiver_segment.Order1Result

    Example
    -------
    ``tests/test_receiver_prompt.py`` runs events through it.
    """
    from concurrent.futures import ThreadPoolExecutor
    from .prompt_pencils import compress, compress_screen
    from .prompt import thread_count
    backend = first_entry_backend(kernel)
    optical_unit = None if coarse_only else backend.optical_unit(tables)
    count = len(positions)
    charge = np.zeros(count)
    bins = np.zeros((count, len(edges) - 1))
    level = np.zeros(count, np.int8)
    common_charge = getattr(kernel, '_first_entry_common_charge', None)
    if common_charge is None or len(common_charge) != count:
        common_charge = np.zeros(count)
        kernel._first_entry_common_charge = common_charge
    timings = {}
    statistics = {}
    groups_total = 0

    def apply(pencils: dict, targets: np.ndarray, coarse: bool) -> list[OMOrder1]:
        """Order 1 of the OMs ``targets``, times the area."""
        from ._prompt_numba import pencil_shape
        if '_first_entry_shape' not in pencils:
            pencils['_first_entry_shape'] = pencil_shape(pencils['direction'], pencils['major'], pencils['pos_cov'])
        if reuse_geometry and not coarse:
            from ._receiver_emission_geometry import share_pencil_geometry
            share_pencil_geometry(pencils)
        if coarse:
            start = perf_counter()
            screened = backend.screen(pencils=pencils, positions=positions, looks=looks, origins=origins,
                                      targets=targets, polynomial=polynomial, config=config, tables=tables)
            if screened is not None:
                timings['order1_screen_group_lookup_seconds'] = perf_counter() - start
                return [OMOrder1(index=int(index), charge=screened.charge[j] * areas[index], bins=np.empty(0),
                                 metadata=dict(groups=int(screened.groups[j]),
                                               covariance_samples=int(screened.samples[j]),
                                               group_seconds=0., lookup_seconds=0., batched_screen=True))
                        for j, index in enumerate(targets)]

        def one(index: int) -> OMOrder1:
            """Order 1 of one OM, with the time budget of step 3."""
            budget = (COMMON_CHARGE_BUDGET * abs(common_charge[index]) / len(kernel.wavelength.wavelength_nm)
                      / areas[index] if not coarse and areas[index] > 0 else 0.)
            response = backend.evaluate(pencils=pencils, receiver=positions[index], look=looks[index],
                                        origin=float(origins[index]), polynomial=polynomial, config=config,
                                        tables=tables, edges=np.empty(0) if coarse else edges, coarse=coarse,
                                        absolute_time_budget=budget, unit=optical_unit)
            metadata = response.metadata
            if not coarse and metadata.get('full_spectrum'):
                common_charge[index] = response.charge * areas[index]
            if 'bin_l1_bound' in metadata:
                metadata['bin_l1_bound_pe'] = metadata['bin_l1_bound'] * areas[index]
                metadata['bin_l1_budget_pe'] = metadata.get('bin_l1_budget', 0.) * areas[index]
            return OMOrder1(index=int(index), charge=response.charge * areas[index],
                            bins=response.bins * areas[index], metadata=metadata)

        workers = min(len(targets), thread_count())
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                return list(pool.map(one, targets))
        return [one(index) for index in targets]

    # 1. screening
    stage = perf_counter()
    screen = coarse_only or (config.screen and kernel.config.threshold_pe > 0 and len(work) > 0)
    fine = work
    if screen:
        pencils = compress_screen(elements, segments, config)
        timings['order1_screen_compress_seconds'] = perf_counter() - stage
        stage = perf_counter()
        for om in apply(pencils, work, True):
            charge[om.index] = om.charge
            level[om.index] = SCREEN_LEVEL
            groups_total += om.metadata['groups']
            timings['order1_screen_group_seconds'] = (timings.get('order1_screen_group_seconds', 0.)
                                                      + om.metadata['group_seconds'])
            timings['order1_screen_lookup_seconds'] = (timings.get('order1_screen_lookup_seconds', 0.)
                                                       + om.metadata['lookup_seconds'])
        timings['order1_screen_eval_seconds'] = perf_counter() - stage

        # 2. selection
        if not coarse_only:
            extra = np.zeros(count) if selection_extra_charge is None else np.asarray(selection_extra_charge, float)
            fine = work[(order0_charge[work] + extra[work] + config.screen_margin * np.maximum(charge[work], 0.))
                        >= kernel.config.threshold_pe]
    coarse_charge = charge.copy()

    # 3. fine pass
    if not coarse_only and len(fine):
        stage = perf_counter()
        face = int(getattr(config, 'fine_parent_pixel_face', 0))
        if face and int(config.pixel_face) % face == 0 and face < int(config.pixel_face):
            pencils = compress(elements, cone_cosine=segments.cone_cosine, config=config, parent_pixel_face=face)
            pencils['_hierarchy_smoothing'] = float(config.fine_parent_smoothing)
            pencils['_hierarchy_time_spread_ns'] = float(config.fine_parent_time_spread_ns)
        else:
            pencils = compress(elements, cone_cosine=segments.cone_cosine, config=config)
        if getattr(config, 'fine_covariance_tolerance', None) is not None:
            pencils['_covariance_tolerance'] = float(config.fine_covariance_tolerance)
        timings['order1_compress_seconds'] = perf_counter() - stage
        stage = perf_counter()
        for om in apply(pencils, fine, False):
            charge[om.index] = om.charge
            bins[om.index] = om.bins
            level[om.index] = FULL_LEVEL
            statistics[str(om.index)] = om.metadata
            groups_total += om.metadata['groups']
        timings['order1_eval_seconds'] = perf_counter() - stage

        # 4. check of the screening
        if screen:
            def fine_pass(targets: np.ndarray) -> np.ndarray:
                """The fine pass of the OMs ``targets`` that the check adds (step 4).

                Parameters
                ----------
                targets : (V,) int array
                    The OMs left at the screening that the check computes fine.

                Returns
                -------
                (V,) array
                    Their :math:`q_1`, pe; charge, bins, level and statistics
                    of the call are updated.
                """
                nonlocal groups_total
                stage = perf_counter()
                for om in apply(pencils, targets, False):
                    charge[om.index] = om.charge
                    bins[om.index] = om.bins
                    level[om.index] = FULL_LEVEL
                    statistics[str(om.index)] = om.metadata
                    groups_total += om.metadata['groups']
                timings['order1_eval_seconds'] += perf_counter() - stage
                return charge[targets]

            check_screen(coarse_pe=coarse_charge, fine_pe=charge, fine=fine, work=work, level=level,
                         base_pe=order0_charge + extra, tolerance_pe=0.0, margin=config.screen_margin,
                         threshold_pe=kernel.config.threshold_pe, fine_pass=fine_pass)
    metadata = dict(timings=timings, order1_level=level, order1_batch_omission=np.zeros((count, 2)),
                    order1_groups_total=groups_total, order1_receiver_reference='first-entry',
                    order1_surface_numerics=statistics,
                    order1_oms_with_sources_inside_glass=sorted(int(key) for key, numerics in statistics.items()
                                                                if numerics.get('pencils_inside_glass', 0)),
                    order1_screen=dict(enabled=screen, fine_modules=int(np.sum(level == FULL_LEVEL)),
                                       coarse_only_modules=int(np.sum(level == SCREEN_LEVEL))),
                    order1_backward_profile='finite sphere CDF with full arrival moments')
    return Order1Result(charge=charge, bins=bins, metadata=metadata)
