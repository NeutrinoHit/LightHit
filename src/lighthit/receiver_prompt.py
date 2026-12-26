r"""Order 1 of a shower at the first entry into the glass: screening, selection of the OMs and the fine pass.

Why
---
The compressed pencils of a shower (:func:`lighthit.prompt_pencils.compress`) are
grouped per OM (:meth:`lighthit.receiver_first_atlas.FirstEntryAtlas.pencil_groups`)
and read from the order-1 tables of the glass bundle. Most OMs of an event
see too little light to pass the threshold; a cheap charge-only screening
on coarse pencils picks the OMs that need the fine pass with its time bins.
On the Geant4 electrons of 10 and 100 GeV of ``scripts/prompt_screen.py``
the screening leaves the smallest ratio :math:`\xi` = 0.91 and misses no OM
above the threshold (``docs/prompt.md``, "Screen").
The tables depend on the spectrum: the full spectrum of the kernel reads
the adaptive atlas (:mod:`lighthit.receiver_first_adaptive`), one band of
it the band tables (:mod:`lighthit.receiver_first_spectral`), any other
spectrum the glass geometry (:mod:`lighthit.receiver_geometry`).

Notation
--------
=========================  =============================================  ==================
symbol                     name in the code                               unit
=========================  =============================================  ==================
:math:`q_0`                ``order0_charge``, order 0 of an OM            pe
:math:`\tilde q_1`         coarse (screening) order 1                     pe
:math:`q_1`                fine order 1                                   pe
:math:`q_e`                ``selection_extra_charge``, light              pe
                           of other orders that the caller
                           counts for the selection (the order
                           >= 2 estimate of the hybrid route,
                           :func:`lighthit.prompt_units.spectral_order1`
                           shares the rule); 0 without it
:math:`m`                  ``config.screen_margin``                       1
:math:`T`                  ``kernel.config.threshold_pe``                 pe
:math:`A`                  ``areas``, collection area                     m\ :sup:`2`
:math:`Q`                  full-spectrum order 1 of the OM in             pe
                           the last event
:math:`B`                  wavelength nodes of the kernel, each 1
                           one band
:math:`\delta_{abs}`       ``absolute_time_budget``, the                  pe/m\ :sup:`2`
                           band share of the bin error
:math:`\xi`                smallest :math:`\tilde q_1/q_1` of             1
                           the fine OMs
:math:`\epsilon`           ``tolerance_pe`` of                            pe
                           :func:`check_screen`; 0 here
=========================  =============================================  ==================

In step 3 :math:`\epsilon_{band}` is
:data:`lighthit.receiver_first_spectral.BAND_RELATIVE_TOLERANCE` (1) and
:math:`q` is the charge of the OM in the band per unit area (pe/m\ :sup:`2`).
The acceptance ``polynomial`` is :math:`a(c) = p_0 + p_1 c + p_2 c^2 + p_3 c^3`
with :math:`c` the cosine of the arrival direction to the OM look and the
coefficients :math:`p_0 \dots p_3` in this order
(:func:`lighthit.prompt.acceptance_polynomial`). ``tables`` is the water
optics on the wavelength nodes of the source, as returned by
:func:`lighthit.prompt.spectral_tables`: ``mut``, ``mus`` (1/m), ``speed``
(m/ns), ``s0w`` and ``s2w`` (spectral weights), each of shape :math:`(B,)`.

Method
------
For the OMs ``targets`` of a unit of light
(:class:`lighthit.order1_unit.LightUnit`); :func:`lighthit.prompt_units.order1_of_cone`
takes the steps in turn over all units of a source:

1. **Screening** (:func:`screened_order1`, :meth:`FirstEntryPrompt.screen`): coarse pencils
   (:func:`lighthit.prompt_pencils.compress_screen`) grouped in angle cells
   of ratio :data:`SCREEN_THETA_RATIO` and in two emission-time cells
   (:data:`CHARGE_ONLY_CLOCK_STEP_NS`), charge only, in one compiled loop
   over the OMs (:func:`lighthit._receiver_prompt_numba.full_spectrum_screen`,
   :func:`lighthit._receiver_prompt_numba.band_screen`).
2. **Selection**: the fine pass runs where
   :math:`q_0 + q_e + m\max(\tilde q_1, 0) \ge T`.
3. **Fine pass** (:func:`grouped_order1`): the fine pencils,
   optionally with a coarser parent hierarchy, grouped with the full
   settings and read with time bins; the time budget of a band is
   :math:`\epsilon_{band}\,|q| + \delta_{abs}` with

   .. math::
       \delta_{abs} = \frac{10^{-3}\,|Q|}{B\,A},

   computed by :func:`band_time_budget` with :data:`COMMON_CHARGE_BUDGET`
   for :math:`10^{-3}`; :math:`\epsilon_{band}` is
   :data:`lighthit.receiver_first_spectral.BAND_RELATIVE_TOLERANCE`.
4. **Check of the screening** (:func:`check_screen`): if the smallest
   :math:`\tilde q_1/q_1` of the selected OMs, :math:`\xi`, gives
   :math:`\xi m < 1`, the screening may have missed OMs; those with
   :math:`q_0 + q_e + \max(\tilde q_1, 0)/\xi \ge T` get the fine pass
   too, :math:`\xi` is taken again over all fine OMs, and so on until no OM
   is added.

The OMs left at the screening keep :math:`\tilde q_1` and no bins
(``order1_level`` 1); the fine ones have level 2.

Approximations
--------------
Step 4 assumes that an OM left at the screening has a ratio
:math:`\tilde q_1/q_1` no smaller than the smallest ratio :math:`\xi`
measured on the fine OMs. The check is a bound on the OMs computed fine,
not a proof for the others.

Charge of the full spectrum
---------------------------
The band budget :math:`\delta_{abs}` uses :math:`Q`, the charge that the
full-spectrum unit of the same source gave each OM. The caller keeps it for
the source (``full_spectrum_charge_pe`` of :func:`grouped_order1`): zeros at
the start, written by the full-spectrum unit, read by the bands after it.
Without such a unit the budget has no absolute part.

See ``docs/order1-tables.md`` for the tables and ``docs/prompt.md`` for the
route.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Callable, NamedTuple

import numpy as np

from ._portable import same_values
from ._prompt_numba import pencil_shape
from ._receiver_emission_geometry import share_pencil_geometry
from ._receiver_prompt_numba import (BandCharge, BandTime, Budget, OMBatch, OMs, SpectrumCharge, SpectrumTime,
                                     band_order1, band_screen, empty_batch, full_spectrum_order1,
                                     full_spectrum_screen)
from ._receiver_screening import GAUSS_ETA, GAUSS_WEIGHTS, ScreenCharges, inverse_angle_rule
from .order1_unit import LightUnit, OMGeometry
from .phase_functions import same_phase_function
from .prompt import spectral_tables, thread_count
from .prompt_pencils import compress, compress_screen, prompt_pool
from .receiver import SphereSurface
from .receiver_first_adaptive import AdaptiveFirstEntry
from .receiver_first_atlas import RADIAL_RULE_FAILURE, FirstEntryAtlas, theta_cells
from .receiver_first_rows import optical_tables
from .receiver_first_spectral import (BAND_RELATIVE_TOLERANCE, PreparedBand, SpectralFirstEntry,
                                      _panel_arguments, checked_edges, primitive_weights)
from .receiver_geometry import ReceiverGeometry
from .receiver_segment import Order1Result

if TYPE_CHECKING:
    from ._receiver_first_groups import PencilGroups
    from .prompt import PromptConfig, Segments
    from .sources import SpectralLightElements
    from .transport import TransportKernel

#: Emission-time cell of the screening groups, ns. The screening groups
#: pencils by the sign of the emission clock, :math:`\tau < 0` and
#: :math:`\tau \ge 0`. The charge itself does not depend on the emission
#: time, but the screened charges, :math:`\xi = 0.91` among them, were
#: measured with these two cells (``scripts/prompt_screen.py``), and merging
#: them changes the groups and so the charges. One step longer than any
#: clock realises the split. A cell is :math:`\lfloor\tau/\Delta\rfloor`: with
#: :math:`\Delta = 10^{300}` a clock :math:`\tau < 0` before the origin of
#: the OM falls in cell :math:`-1` and :math:`\tau \ge 0` in cell 0, so the
#: screening groups in two emission-time cells, before and after the clock
#: origin. With :math:`\Delta =` ``math.inf``, :math:`\tau/\Delta` is
#: :math:`-0.0` for :math:`\tau < 0`, :math:`\lfloor -0.0\rfloor = -0.0`
#: counts as cell 0, and the two cells merge: the groups, and so the
#: screened charges, change.
CHARGE_ONLY_CLOCK_STEP_NS = 1e300

#: Relative width of the angle cells of the screening, against
#: ``merge_theta_ratio`` = 0.08 of the fine pass: a coarser grouping only for
#: the selection, guarded by step 4. Measured with
#: ``python scripts/prompt_screen.py`` (``docs/prompt.md``, "Screen"): on
#: Geant4 electrons of 10 and 100 GeV the ratio 0.3 selects the same OMs
#: as 0.08 and misses no OM above the threshold; the smallest screening
#: ratio :math:`\xi` is 0.91 with 0.3 against 0.92-0.93 with 0.08 (10 and
#: 100 GeV).
SCREEN_THETA_RATIO = .3

#: Budget of the bin L1 error of the full spectrum, relative to the charge;
#: :math:`1/\sqrt N = 0.002` for :math:`N = 2.5\cdot 10^5` pe, so it is below
#: the Poisson error of every OM with fewer photoelectrons. Half and twice
#: the value move the bins of a :math:`\pi^+` of 300 GeV by 2.3e-5 of their Poisson
#: error (docs/shower-route.md, "What the settings are worth").
COMMON_RELATIVE_TOLERANCE = .002

#: Share of the full-spectrum charge :math:`Q` added to the budget of every
#: band, divided among the :math:`B` bands: the bands together get at most
#: :math:`10^{-3} Q` more, half of :data:`COMMON_RELATIVE_TOLERANCE`.
#: :math:`Q` is the charge of the full-spectrum unit of the same source
#: (``full_spectrum_charge_pe`` of :func:`grouped_order1`); without such a
#: unit it is 0. Half and twice the value change nothing for a
#: :math:`\pi^+` of 300 GeV (docs/shower-route.md). "Common" in
#: the names of this module is the full spectrum, common to all bands; other modules read these names, so they stay.
COMMON_CHARGE_BUDGET = .001

#: Largest ``| |look| - 1 |`` of the unit looks of the OMs that the screening
#: accepts. A look is a unit vector in float64 (an error of a few
#: :math:`10^{-16}`). An error :math:`\delta` of its length moves the cosine
#: of the hit by at most :math:`\delta` and an acceptance of degree 3 by at most
#: :math:`9\delta` of its maximum (Markov's inequality): 1e-11 at the limit.
UNIT_LOOK_TOLERANCE = 1e-12

#: Screening level in ``order1_level``.
SCREEN_LEVEL = 1


@contextmanager
def timed(timings: dict, key: str) -> Iterator[None]:
    """Store the wall time (s) of the ``with`` block in ``timings[key]``.

    Example
    -------
    >>> timings = {}
    >>> with timed(timings, 'work_seconds'):
    ...     pass
    >>> timings['work_seconds'] >= 0.0
    True
    """
    start = perf_counter()
    try:
        yield
    finally:
        timings[key] = perf_counter() - start


def covariance_tolerance(smoothing_factor: float) -> float:
    r"""The tolerance :math:`1/s^2` of the width cubature of the groups.

    A group is wide when its angular covariance :math:`C` exceeds
    :math:`s^{-2}(\theta^2 + (R/r)^2)`, with :math:`\theta` its angle to the
    OM look, :math:`R` the radius of the glass and :math:`r` the distance
    (:func:`lighthit._receiver_first_groups.pencil_groups`); the smoothing
    factor :math:`s` is the number of spreads a pencil must be away from
    the cone to count as outside it.

    Parameters
    ----------
    smoothing_factor : float
        :math:`s`, ``PromptConfig.smoothing_factor``.

    Returns
    -------
    float

    Example
    -------
    The default :math:`s = 6` gives :math:`1/36`:

    >>> covariance_tolerance(6.0) == 1 / 36
    True
    """
    return 1 / float(smoothing_factor) ** 2


def band_time_budget(full_spectrum_charge_pe: np.ndarray, wavelength_count: int, area_m2: np.ndarray) -> np.ndarray:
    r"""The absolute time budget of a band at every OM, per unit area (step 3).

    .. math::
        \delta_{abs} = \frac{10^{-3}\,|Q|}{B\,A},

    with :data:`COMMON_CHARGE_BUDGET` for :math:`10^{-3}`. It is 0 for
    :math:`A = 0` (an OM without area has no charge to bin) and for
    :math:`Q = 0` (no full-spectrum charge of the source at the OM yet).

    Parameters
    ----------
    full_spectrum_charge_pe : (T,) array
        :math:`Q`, pe.
    wavelength_count : int
        :math:`B`.
    area_m2 : (T,) array
        :math:`A`, m\ :sup:`2`.

    Returns
    -------
    (T,) array
        :math:`\delta_{abs}`, pe/m\ :sup:`2`.

    Example
    -------
    :math:`Q = 100` pe over :math:`B = 32` bands and :math:`A = 0.5` m\ :sup:`2`:
    :math:`10^{-3}\cdot 100/(32 \cdot 0.5) = 0.00625`; no area and no charge give 0:

    >>> band_time_budget(np.array([100.0, 100.0, 0.0]), 32, np.array([0.5, 0.0, 0.5])).tolist()
    [0.00625, 0.0, 0.0]
    """
    share_pe = COMMON_CHARGE_BUDGET * np.abs(full_spectrum_charge_pe) / wavelength_count
    return np.divide(share_pe, area_m2, out=np.zeros(len(share_pe)), where=area_m2 > 0)


def check_receivers(positions: np.ndarray, looks: np.ndarray, origins: np.ndarray, polynomial: np.ndarray) -> None:
    r"""Raise ``ValueError`` unless the OM geometry is finite and the looks are unit vectors.

    Parameters
    ----------
    positions, looks : (N, 3) arrays
        OM centres (m) and looks.
    origins : (N,) array
        Clock origins, ns.
    polynomial : (4,) array
        Acceptance :math:`p_0 \dots p_3` (module docstring, Notation).

    Example
    -------
    >>> check_receivers(np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]), np.zeros(1), np.ones(4))
    >>> check_receivers(np.zeros((1, 3)), np.array([[0.0, 0.0, 2.0]]), np.zeros(1), np.ones(4))
    Traceback (most recent call last):
    ValueError: finite receiver geometry and unit propagation looks required
    """
    finite = all(np.isfinite(values).all() for values in (positions, looks, origins, polynomial))
    unit_looks = np.allclose(np.linalg.norm(looks, axis=1), 1., rtol=0, atol=UNIT_LOOK_TOLERANCE)
    if not (finite and unit_looks):
        raise ValueError('finite receiver geometry and unit propagation looks required')


def screen_on_threads(block: Callable[[np.ndarray], ScreenCharges], targets: np.ndarray) -> ScreenCharges:
    """The screened charges of ``targets``: ``block`` on chunks of OMs, one chunk per thread.

    The chunks are consecutive, so the concatenated answer follows the
    order of ``targets``. With no target the answer is empty; with one
    thread (``thread_count()`` or a single target) ``block`` runs here.

    Parameters
    ----------
    block : callable
        Maps an int array of OMs to their :class:`ScreenCharges`.
    targets : (M,) int array
        OMs to screen.

    Returns
    -------
    lighthit._receiver_screening.ScreenCharges

    Example
    -------
    >>> def block(ids):
    ...     return ScreenCharges(charge=ids * 0.5, groups=ids, samples=ids)
    >>> screen_on_threads(block, np.array([4, 2, 6])).charge
    array([2., 1., 3.])
    >>> len(screen_on_threads(block, np.empty(0, dtype=int)).charge)
    0
    """
    count = min(len(targets), thread_count())
    if count == 0:
        return ScreenCharges(charge=np.empty(0), groups=np.empty(0, dtype=int), samples=np.empty(0, dtype=int))
    chunks = np.array_split(np.asarray(targets, np.int64), count)
    if count == 1:
        return block(chunks[0])
    parts = list(prompt_pool(thread_count()).map(block, chunks))
    return ScreenCharges(charge=np.concatenate([part.charge for part in parts]),
                         groups=np.concatenate([part.groups for part in parts]),
                         samples=np.concatenate([part.samples for part in parts]))


@dataclass(frozen=True)
class OpticalUnit:
    """The tables an optics reads (:meth:`FirstEntryPrompt.optical_unit`).

    Attributes
    ----------
    full_spectrum : bool
        The full spectrum of the kernel: the adaptive atlas.
    band : lighthit.receiver_first_spectral.PreparedBand or None
        The band tables of a single stored band; None with ``full_spectrum`` or
        for the geometry.
    """
    full_spectrum: bool
    band: PreparedBand | None


@dataclass(frozen=True)
class ChargeLookup:
    """A compiled charge-only kernel and the table arguments it takes, in its order.

    Attributes
    ----------
    screen : callable
        :func:`lighthit._receiver_prompt_numba.full_spectrum_screen` or
        :func:`lighthit._receiver_prompt_numba.band_screen`.
    arguments : tuple
        Table arguments of ``screen``; the order is in the docstring of
        :meth:`FirstEntryPrompt.full_spectrum_lookup` and
        :meth:`FirstEntryPrompt.band_lookup`.
    """
    screen: Callable
    arguments: tuple


class CompiledRead(NamedTuple):
    """A compiled loop over the OMs and the tables it takes (:meth:`FirstEntryPrompt.fine_tables`).

    Attributes
    ----------
    loop : callable
        :func:`lighthit._receiver_prompt_numba.full_spectrum_order1` or
        :func:`lighthit._receiver_prompt_numba.band_order1`.
    tables : tuple
        Its tables, in its order.
    """
    loop: Callable
    tables: tuple


def spectrum_time_grid(atlas: FirstEntryAtlas) -> SpectrumTime:
    """The time tables of one grid of the adaptive atlas, with its quadratic panels.

    Example
    -------
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> adaptive = first_entry_backend(example_glass_kernel([[3., 0., 0.]])).adaptive
    >>> grid = spectrum_time_grid(adaptive.coarse)
    >>> len(grid.sinh_u) == adaptive.coarse.config.time_nodes, bool(grid.variation.max() > 0)
    (True, True)
    """
    layout = atlas.time_rows(np.ones((2, len(atlas.radii_m)), bool))
    hit_cdf, miss_cdf = (atlas.hit_cdf, atlas.miss_cdf) if layout is None else layout
    panels = atlas._time_panels(True)
    return SpectrumTime(maximum=atlas.metadata['time_u_max'], hit_charge=atlas.hit_charge, hit_cdf=hit_cdf,
                        hit_integral=atlas.hit_integral, miss_charge=atlas.miss_charge, miss_cdf=miss_cdf,
                        miss_integral=atlas.miss_integral, time_major=layout is not None, sinh_u=panels.sinh_u,
                        linear=panels.linear, quadratic=panels.quadratic, variation=panels.total_variation)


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
        Counts of groups and pencils, timings (``group_seconds``,
        ``lookup_seconds``, s) and the time-budget record.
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
    reference_atlas : FirstEntryAtlas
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

        Raises
        ------
        FileNotFoundError
            Without ``first_entry_tables``.
        ValueError
            If the tables belong to another receiver geometry or phase function.

        Example
        -------
        The example kernel carries a small bundle; its distance range is the
        overlap of the radii of the tables:

        >>> from lighthit.examples.glass_tables import example_glass_kernel
        >>> backend = FirstEntryPrompt(example_glass_kernel([[3.0, 0.0, 0.0]]))
        >>> round(float(backend.surface.radius_m), 4), backend.spectral is not None
        (0.2159, True)
        >>> bool(backend.radius_range[0] < backend.radius_range[1])
        True
        """
        directory = kernel.config.first_entry_tables
        if directory is None:
            raise FileNotFoundError('first-entry Q1 needs a prepared first_entry_tables directory')
        self.directory = Path(directory)
        self.surface = SphereSurface(kernel.receiver_contract()['radius_m'])
        self.reference_atlas = FirstEntryAtlas.load(self.directory / 'q1-reference')
        self.reference_atlas.validate(tables=spectral_tables(kernel), surface=self.surface,
                                      phase_function=kernel.medium.phase_function)
        self.adaptive = AdaptiveFirstEntry.load(self.directory / 'q1-adaptive', fine=self.reference_atlas)
        self.geometry = ReceiverGeometry.load(self.directory / 'geometry')
        self.spectral = self.load_band_tables()
        if not same_phase_function(self.geometry.phase_function, kernel.medium.phase_function):
            raise ValueError('geometry CDF belongs to another phase function')
        self.radius_range = self.common_radius_range()

    def load_band_tables(self) -> SpectralFirstEntry | None:
        """The band tables ``q1-bands`` of the bundle, checked against the atlas and the geometry; None without them."""
        if not (self.directory / 'q1-bands/manifest.json').exists():
            return None
        spectral = SpectralFirstEntry.load(self.directory / 'q1-bands')
        if spectral.radius_m != self.reference_atlas.radius_m or spectral.phase_function != self.reference_atlas.phase_function:
            raise ValueError('spectral Q1 tables belong to another receiver geometry')
        spectral.check_geometry(self.geometry)
        return spectral

    def common_radius_range(self) -> tuple[float, float]:
        """The distances :math:`r` (m) that every table covers: the largest minimum and the smallest maximum."""
        glass_radius_m = float(self.reference_atlas.radius_m)
        radii_m = [self.reference_atlas.radii_m, self.adaptive.coarse.radii_m,
                   np.asarray(self.geometry.radii_unit, float) * glass_radius_m]
        if self.spectral is not None:
            radii_m.append(self.spectral.radii_m)
        return (max(float(r[0]) for r in radii_m), min(float(r[-1]) for r in radii_m))

    def reads_full_spectrum(self, tables: dict) -> bool:
        """Whether ``tables`` are the full spectrum of the kernel, that the reference atlas holds.

        Example
        -------
        >>> from lighthit.examples.glass_tables import example_glass_kernel
        >>> from lighthit.prompt import spectral_tables
        >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0]])
        >>> FirstEntryPrompt(kernel).reads_full_spectrum(spectral_tables(kernel))
        True
        """
        return all(same_values(tables[key], self.reference_atlas.tables[key]) for key in self.reference_atlas.tables)

    def screening_source_arguments(self, pencils: dict, polynomial: np.ndarray, config: PromptConfig) -> tuple:
        r"""The arguments of the grouping kernel for the coarse pencils ``pencils``, in its order.

        They are the parameters of
        :func:`lighthit._receiver_first_groups.pencil_groups` after receiver,
        look and origin, written here in the order of that signature (Numba
        takes them by position; ``tests/test_receiver_prompt.py`` compares
        the order with the signature).

        Parameters
        ----------
        pencils : dict
            Screening pencils with ``_first_entry_shape``.
        polynomial : (4,) array
            Acceptance :math:`p_0 \dots p_3` (module docstring, Notation), padded to four coefficients.
        config : lighthit.prompt.PromptConfig
            ``merge_theta_min``, ``merge_log_r``, ``smoothing_factor``.

        Returns
        -------
        tuple
            ``position, direction, w0, w2, clocks, major, var_major,
            var_minor, shape, polynomial, R, radial_log_step, clock_step,
            theta_min, theta_ratio, speed_ref, gauss_x, gauss_w,
            covariance_tolerance, selected, radial_only, hierarchy_parent,
            next_node, hierarchy_smoothing, theta_thresholds, theta_lut,
            theta_first, geometry_ids, geometry_count, hierarchy_time_var,
            hierarchy_time_var_max, r_min, r_max``.
        """
        rule = inverse_angle_rule(eta=GAUSS_ETA, weight=GAUSS_WEIGHTS)
        cells = theta_cells(float(config.merge_theta_min), SCREEN_THETA_RATIO)
        return (
            pencils['position'], pencils['direction'], pencils['w0'], pencils['w2'],
            pencils['time'], pencils['major'], pencils['var_major'], pencils['var_minor'],
            pencils['_first_entry_shape'], polynomial,
            self.reference_atlas.radius_m, float(config.merge_log_r), CHARGE_ONLY_CLOCK_STEP_NS,
            float(config.merge_theta_min), SCREEN_THETA_RATIO,
            float(np.max(self.reference_atlas.tables['speed'])),
            rule.tangent, rule.weighted_sec2, covariance_tolerance(config.smoothing_factor),
            None,  # selected: every pencil
            True,  # radial_only
            pencils.get('hierarchy_parent'), pencils.get('next_node'), float(config.smoothing_factor),
            cells.thresholds, cells.lut, cells.first,
            None, 0,  # geometry_ids, geometry_count: no shared geometry
            None, 0.,  # hierarchy_time_var, hierarchy_time_var_max: no time spread
            self.radius_range[0], self.radius_range[1],
            np.inf)  # last_arrival: one clock cell holds all the light already

    def full_spectrum_lookup(self) -> ChargeLookup:
        """The charge-only kernel and its table arguments for the full spectrum (the coarse adaptive atlas).

        Returns
        -------
        ChargeLookup
            ``full_spectrum_screen`` and its arguments: ``log_radii_m``, ``radius_m``
            (of the glass), ``g``, ``mu_t``, ``mu_s``, ``s0w``, ``s2w``,
            the largest ``speed``, ``hit_charge``, ``miss_charge``.
        """
        atlas = self.adaptive.coarse
        optics = atlas.tables
        arguments = (np.log(atlas.radii_m), atlas.radius_m, atlas.g, optics['mut'], optics['mus'], optics['s0w'],
                     optics['s2w'], float(np.max(optics['speed'])), atlas.hit_charge, atlas.miss_charge)
        return ChargeLookup(screen=full_spectrum_screen, arguments=arguments)

    def band_lookup(self, tables: dict, band: int) -> ChargeLookup:
        """The charge-only kernel and its table arguments for one stored band.

        Parameters
        ----------
        tables : dict
            Water optics of the band (module docstring, Notation).
        band : int
            The stored band.

        Returns
        -------
        ChargeLookup
            ``band_screen`` and its arguments: ``radius_m`` (of the glass),
            ``g``, ``log_radii_m``, ``mu_t``, ``mu_s``, ``speed`` of the band,
            ``s0w``, ``s2w``, ``hit_charge``, ``miss_charge`` of the band.
        """
        bands = self.spectral
        optics = optical_tables(tables)
        arguments = (bands.radius_m, bands.g, np.log(bands.radii_m), float(bands.tables['mut'][band]),
                     float(bands.tables['mus'][band]), float(bands.tables['speed'][band]),
                     float(optics['s0w'][0]), float(optics['s2w'][0]), bands.hit_charge[band],
                     bands.miss_charge[band])
        return ChargeLookup(screen=band_screen, arguments=arguments)

    def screen(self, pencils: dict, positions: np.ndarray, looks: np.ndarray, origins: np.ndarray,
               targets: np.ndarray, polynomial: np.ndarray, config: PromptConfig, tables: dict) -> ScreenCharges | None:
        r"""Step 1: the coarse charge of the OMs ``targets``, or None where the screening does not apply.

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
        targets : (M,) int array
            OMs to screen.
        polynomial : (<=4,) array
            Acceptance :math:`p_0 \dots p_3` (module docstring, Notation).
        config : lighthit.prompt.PromptConfig
            Grouping settings.
        tables : dict
            Water optics on the wavelength nodes of the source (module
            docstring, Notation); decides which tables are read.

        Returns
        -------
        lighthit._receiver_screening.ScreenCharges or None

        Example
        -------
        ``tests/test_receiver_prompt.py`` compares it with :meth:`evaluate`;
        without targets the answer is empty:

        >>> from lighthit.examples.glass_tables import example_glass_kernel
        >>> from lighthit.prompt import PromptConfig, spectral_tables
        >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0]])
        >>> backend = FirstEntryPrompt(kernel)
        >>> pencils = dict.fromkeys(["position", "direction", "w0", "w2", "time", "major", "var_major",
        ...                          "var_minor", "_first_entry_shape"], np.zeros((0, 3)))
        >>> screened = backend.screen(pencils, np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]), np.zeros(1),
        ...                           np.empty(0, dtype=int), np.array([1.0]), PromptConfig(), spectral_tables(kernel))
        >>> len(screened.charge)
        0
        """
        unit = self.optical_unit(tables)
        if not unit.full_spectrum and unit.band is None:
            return None
        polynomial = np.pad(np.asarray(polynomial, float), (0, 4 - len(polynomial)))
        check_receivers(positions, looks, origins, polynomial)
        source_arguments = self.screening_source_arguments(pencils, polynomial, config)
        lookup = self.full_spectrum_lookup() if unit.full_spectrum else self.band_lookup(tables, unit.band.band)

        def block(ids: np.ndarray) -> ScreenCharges:
            """The screened charges of the OMs ``ids``."""
            return lookup.screen(positions, looks, origins, ids, source_arguments, lookup.arguments)

        try:
            return screen_on_threads(block, targets)
        except ValueError as error:
            # an ill-conditioned radial rule: the caller screens OM by OM
            if not str(error).startswith(RADIAL_RULE_FAILURE):
                raise
            return None

    def optical_unit(self, tables: dict) -> OpticalUnit:
        """Which tables ``tables`` read, decided once before the loop over the OMs.

        Parameters
        ----------
        tables : dict
            Water optics on the wavelength nodes of the source (module
            docstring, Notation).

        Returns
        -------
        OpticalUnit

        Example
        -------
        The full spectrum of the kernel reads the adaptive atlas; no band is
        prepared for it (``tests/test_receiver_prompt.py`` evaluates the three
        kinds):

        >>> from lighthit.examples.glass_tables import example_glass_kernel
        >>> from lighthit.prompt import spectral_tables
        >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0]])
        >>> unit = FirstEntryPrompt(kernel).optical_unit(spectral_tables(kernel))
        >>> unit.full_spectrum, unit.band
        (True, None)
        """
        full_spectrum = self.reads_full_spectrum(tables)
        band = None if full_spectrum or self.spectral is None else self.spectral.band(tables)
        if band is None:
            return OpticalUnit(full_spectrum=full_spectrum, band=None)
        return OpticalUnit(full_spectrum=full_spectrum, band=PreparedBand(band=band, tables=optical_tables(tables)))

    def fine_tables(self, unit: OpticalUnit) -> CompiledRead | None:
        """The compiled loop of the spectrum ``unit`` and its tables; None for tables without quadratic bounds.

        Example
        -------
        >>> from lighthit.examples.glass_tables import example_glass_kernel
        >>> kernel = example_glass_kernel([[3., 0., 0.]])
        >>> backend = first_entry_backend(kernel)
        >>> read = backend.fine_tables(backend.optical_unit(spectral_tables(kernel)))
        >>> read.loop is full_spectrum_order1, len(read.tables)
        (True, 3)
        """
        if unit.full_spectrum:
            return self.full_spectrum_tables()
        if unit.band is not None:
            return self.band_tables(unit.band)
        return None

    def full_spectrum_tables(self) -> CompiledRead | None:
        """The adaptive atlas for :func:`full_spectrum_order1`: the charge, the coarse and the fine time grid."""
        if not self.adaptive.uses_quadratic_time or not self.adaptive.shares_cells:
            return None
        charge = SpectrumCharge(*self.full_spectrum_lookup().arguments, hit_error=self.adaptive.hit_error,
                                miss_error=self.adaptive.miss_error)
        return CompiledRead(loop=full_spectrum_order1, tables=(
            charge, spectrum_time_grid(self.adaptive.coarse), spectrum_time_grid(self.adaptive.fine)))

    def band_tables(self, prepared: PreparedBand) -> CompiledRead | None:
        """The tables of one stored band for :func:`band_order1`: the charge and the two time grids."""
        bands, geometry = self.spectral, self.geometry
        rules = bands._quadratic_rules(geometry)
        if rules is None:
            return None
        rows = bands.band_rows(prepared.band)
        optics = bands.band_optics(prepared.band, prepared.tables)
        charge = BandCharge(
            R=bands.radius_m, g=bands.g, log_radii=rows['log_radii'], mu=optics.mu_t_per_m, mus=optics.mu_s_per_m,
            speed=optics.speed_m_per_ns, s0=optics.s0, s2=optics.s2, hit_charge=rows['hit_charge'],
            miss_charge=rows['miss_charge'], hit_error=rows['hit_error'], miss_error=rows['miss_error'])
        maximum = bands.metadata['time_u_max']
        coarse = primitive_weights(bands.config.time_nodes, maximum)
        fine = primitive_weights(geometry.config.path_grid_nodes, maximum)
        time = BandTime(
            maximum=maximum, hit_cdf=rows['hit_cdf'], miss_cdf=rows['miss_cdf'],
            geometry_indices=bands.geometry_indices, raw_hit=geometry.hit_cdf, raw_miss=geometry.miss_cdf,
            raw_radii=geometry.radii_unit, raw_excess=geometry.max_excess_unit, coarse_sinh=coarse.sinh,
            coarse_linear=coarse.linear, fine_sinh=fine.sinh, fine_linear=fine.linear, **_panel_arguments(rules))
        return CompiledRead(loop=band_order1, tables=(charge, time))

    def evaluate(self, pencils: dict, receiver: np.ndarray, look: np.ndarray, origin: float, polynomial: np.ndarray,
                 config: PromptConfig, tables: dict, edges: np.ndarray, *, coarse: bool = False,
                 absolute_time_budget: float = 0., unit: OpticalUnit | None = None) -> OMResponse:
        r"""Order 1 of one OM: its groups, then the tables of the optics.

        Parameters
        ----------
        pencils : dict
            Compressed pencils; ``_covariance_tolerance`` (if present)
            replaces :func:`covariance_tolerance` of the smoothing factor.
        receiver, look : (3,) arrays
            OM centre (m) and unit look.
        origin : float
            Clock origin, ns.
        polynomial : (<=4,) array
            Acceptance :math:`p_0 \dots p_3` (module docstring, Notation).
        config : lighthit.prompt.PromptConfig
            Grouping settings.
        tables : dict
            Water optics on the wavelength nodes of the source (module
            docstring, Notation).
        edges : (E,) array
            Time edges, ns; empty for the charge only.
        coarse : bool
            The screening grouping of step 1, radial pencil rules only.
        absolute_time_budget : float
            :math:`\delta_{abs}` of a band, per unit area
            (:func:`band_time_budget`).
        unit : OpticalUnit, optional
            :meth:`optical_unit` of ``tables``, found once by the caller.

        Returns
        -------
        OMResponse

        Example
        -------
        ``tests/test_receiver_prompt.py`` compares it with the screening;
        :meth:`optical_unit` shows the choice of tables.
        """
        grouping_config = (replace(config, merge_tau_ns=CHARGE_ONLY_CLOCK_STEP_NS,
                                   merge_theta_ratio=SCREEN_THETA_RATIO) if coarse else config)
        unit = self.optical_unit(tables) if unit is None else unit
        timings = {}

        # 1. the groups of the pencils seen from the OM
        with timed(timings, 'group_seconds'):
            grouping = self.reference_atlas.pencil_groups(
                pencils=pencils, receiver=receiver, look=look, polynomial=polynomial, config=grouping_config,
                origin_ns=origin, covariance_tolerance=pencils.get(
                    '_covariance_tolerance', covariance_tolerance(config.smoothing_factor)),
                radial_only=coarse, radius_range=self.radius_range,
                window_end_ns=float(edges[-1]) if len(edges) else np.inf)
        metadata = grouping.metadata
        metadata['group_seconds'] = timings['group_seconds']

        # 2. the groups read from the tables of the optics
        with timed(timings, 'lookup_seconds'):
            response = self.read_tables(grouping.groups, edges=edges, tables=tables, unit=unit,
                                        absolute_time_budget=absolute_time_budget, metadata=metadata)
        metadata['lookup_seconds'] = timings['lookup_seconds']
        return OMResponse(charge=response.charge, bins=response.bins, metadata=metadata)

    def read_tables(self, groups: PencilGroups, *, edges: np.ndarray, tables: dict, unit: OpticalUnit,
                    absolute_time_budget: float, metadata: dict):
        """Step 2 of :meth:`evaluate`: the charge and bins of ``groups`` from the tables ``unit`` names.

        The full spectrum reads the adaptive atlas with
        :data:`COMMON_RELATIVE_TOLERANCE`, a stored band the band tables with the
        absolute budget ``absolute_time_budget``, any other spectrum the glass
        geometry. The numerics of the lookup are added to ``metadata``
        (``full_spectrum``, ``partial_spectrum``, ``prepared_band``,
        ``absolute_tail_bound``).

        Returns
        -------
        The response of the tables: ``charge``, ``bins`` (per unit area).
        """
        lookup = dict(radii=groups.radii, angles=groups.angles, clocks=groups.clocks, spreads=groups.spreads,
                      moments=groups.moments, time_edges_ns=edges)
        if unit.full_spectrum:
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
        return response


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
    The second call returns the object of the first:

    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0]])
    >>> first_entry_backend(kernel) is first_entry_backend(kernel)
    True
    """
    backend = getattr(kernel, 'first_entry_prompt', None)
    if backend is None:
        backend = FirstEntryPrompt(kernel)
        kernel.first_entry_prompt = backend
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


def fine_pencils(elements: SpectralLightElements, segments: Segments, config: PromptConfig) -> dict:
    """The compressed pencils of the fine pass (step 3), with the grouping options as private keys.

    With ``fine_parent_pixel_face`` a divisor of ``pixel_face`` and smaller
    than it, the pencils carry a coarser parent hierarchy
    (``_hierarchy_smoothing``, ``_hierarchy_time_spread_ns``); a
    ``fine_covariance_tolerance`` is passed as ``_covariance_tolerance``.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
    segments : lighthit.prompt.Segments
        Their segments (the cone cosine).
    config : lighthit.prompt.PromptConfig

    Returns
    -------
    dict
        :func:`lighthit.prompt_pencils.compress`.
    """
    parent_pixel_face = int(config.fine_parent_pixel_face)
    uses_parent_hierarchy = (parent_pixel_face > 0 and int(config.pixel_face) % parent_pixel_face == 0
                             and parent_pixel_face < int(config.pixel_face))
    if uses_parent_hierarchy:
        pencils = compress(elements, cone_cosine=segments.cone_cosine, config=config,
                           parent_pixel_face=parent_pixel_face)
        pencils['_hierarchy_smoothing'] = float(config.fine_parent_smoothing)
        pencils['_hierarchy_time_spread_ns'] = float(config.fine_parent_time_spread_ns)
    else:
        pencils = compress(elements, cone_cosine=segments.cone_cosine, config=config)
    if config.fine_covariance_tolerance is not None:
        pencils['_covariance_tolerance'] = float(config.fine_covariance_tolerance)
    return pencils


def add_lookup_geometry(pencils: dict, *, share: bool = False) -> dict:
    """Add to ``pencils`` what the groups read: the shape and, with ``share``, the geometry of equal positions."""
    if '_first_entry_shape' not in pencils:
        pencils['_first_entry_shape'] = pencil_shape(pencils['direction'], pencils['major'], pencils['pos_cov'])
    if share:
        share_pencil_geometry(pencils)
    return pencils


@dataclass
class OrderOneRows:
    """Order 1 of the target OMs before it is put in its rows of the detector.

    Attributes
    ----------
    charge_pe : (T,) array
        Charge, pe.
    bins_pe : (T, E - 1) array
        Time bins, pe.
    numerics : list of dict
        Counts of groups, bounds and budgets of every target.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    numerics: list[dict]


def screened_order1(kernel: TransportKernel, unit: LightUnit, oms: OMGeometry, targets: np.ndarray) -> Order1Result:
    r"""The coarse charge :math:`\tilde q_1` of a unit at the OMs ``targets`` (step 1); the bins stay zero.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Kernel with a glass bundle.
    unit : lighthit.order1_unit.LightUnit
    oms : lighthit.order1_unit.OMGeometry
    targets : (T,) int array
        The OMs.

    Returns
    -------
    lighthit.receiver_segment.Order1Result

    Example
    -------
    :func:`lighthit.prompt_units.screen_units` adds the units and selects
    the OMs of the fine pass.
    """
    backend = first_entry_backend(kernel)
    timings = {}
    # 1. the coarse pencils of the unit
    with timed(timings, 'order1_screen_compress_seconds'):
        pencils = add_lookup_geometry(compress_screen(unit.elements, unit.segments, unit.config))

    # 2. their charge at every OM, in one compiled loop where the tables allow it
    with timed(timings, 'order1_screen_eval_seconds'):
        screened = backend.screen(pencils=pencils, positions=oms.positions_m, looks=oms.looks,
                                  origins=oms.origins_ns, targets=targets, polynomial=oms.polynomial,
                                  config=unit.config, tables=unit.tables)
        if screened is None:
            rows = read_one_by_one(backend, pencils, unit, oms, targets, coarse=True)
            charge_pe, group_count = rows.charge_pe, sum(numerics['groups'] for numerics in rows.numerics)
        else:
            charge_pe, group_count = screened.charge * oms.areas_m2[targets], int(screened.groups.sum())

    charge = np.zeros(len(oms))
    charge[targets] = charge_pe
    return Order1Result(charge=charge, bins=np.zeros((len(oms), len(oms.edges_ns) - 1)),
                        metadata=dict(timings=timings, order1_groups_total=group_count))


def grouped_order1(kernel: TransportKernel, unit: LightUnit, oms: OMGeometry, targets: np.ndarray, *,
                   full_spectrum_charge_pe: np.ndarray, reuse_geometry: bool = False) -> Order1Result:
    r"""Order 1 of a unit of light at the OMs ``targets``, with time bins (step 3).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Kernel with a glass bundle.
    unit : lighthit.order1_unit.LightUnit
        Elements with one frozen cone and their wavelength nodes.
    oms : lighthit.order1_unit.OMGeometry
        The OMs, their clocks and bins.
    targets : (T,) int array
        OMs to compute.
    full_spectrum_charge_pe : (N,) array
        :math:`Q`, pe, for the time budget of a band. A unit of the full
        spectrum writes its charge here for the bands that follow; the
        caller starts a source with zeros.
    reuse_geometry : bool
        Share the geometry of pencils with equal positions.

    Returns
    -------
    lighthit.receiver_segment.Order1Result

    Example
    -------
    A shower of 400 elements with its cone frozen at the reference index and
    one OM 3 m from it. The bins cover a finite time window, so their sum is
    at most the charge:

    >>> import lighthit as lh
    >>> from lighthit import prompt
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0], [0.0, 25.0, -10.0]])
    >>> shower = lh.SyntheticShower.gaussian(lh.SourcePose([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0),
    ...                                      charged_track_length_m=5.0, elements=400, seed=5)
    >>> settings = prompt.PromptConfig()
    >>> tables = prompt.spectral_tables(kernel)
    >>> receivers = prompt.PromptOMs.of(kernel)
    >>> prepared = prompt.prepare_source(kernel, shower, settings, tables=tables, positions_m=receivers.positions_m)
    >>> polynomial = prompt.acceptance_polynomial(kernel.acceptance()["alpha"])
    >>> unit = LightUnit(elements=prepared.elements, segments=prepared.segments, tables=tables, config=settings)
    >>> full_charge = np.zeros(2)
    >>> result = grouped_order1(kernel, unit, receivers.geometry(prepared.origins_ns, polynomial), np.array([0]),
    ...                         full_spectrum_charge_pe=full_charge)
    >>> result.charge.round(4), bool(0 < result.bins[0].sum() <= result.charge[0])
    (array([0.7678, 0.    ]), True)
    >>> bool(full_charge[0] == result.charge[0])
    True
    """
    backend = first_entry_backend(kernel)
    spectrum = backend.optical_unit(unit.tables)
    timings = {}
    # 1. the pencils of the elements
    with timed(timings, 'order1_compress_seconds'):
        pencils = add_lookup_geometry(fine_pencils(unit.elements, unit.segments, unit.config), share=reuse_geometry)

    # 2. the time budget that a band gets from the full spectrum
    absolute_budget = np.zeros(len(targets))
    if not spectrum.full_spectrum:
        absolute_budget = band_time_budget(full_spectrum_charge_pe[targets],
                                           len(kernel.wavelength.wavelength_nm), oms.areas_m2[targets])

    # 3. charge and bins, OM by OM: groups, their charge, their time grids, their bins
    read = dict(unit=unit, oms=oms, targets=targets, spectrum=spectrum, absolute_budget=absolute_budget)
    with timed(timings, 'order1_eval_seconds'):
        compiled = backend.fine_tables(spectrum) if len(oms.edges_ns) else None
        if compiled is None:
            rows = read_one_by_one(backend, pencils, **read)
        else:
            rows = read_compiled(backend, pencils, compiled=compiled, **read)

    # 4. the OMs in their rows of the detector; Q for the bands that follow
    charge, bins = np.zeros(len(oms)), np.zeros((len(oms), len(oms.edges_ns) - 1))
    charge[targets] = rows.charge_pe
    bins[targets] = rows.bins_pe
    if spectrum.full_spectrum:
        full_spectrum_charge_pe[targets] = rows.charge_pe
    return Order1Result(charge=charge, bins=bins, metadata=order1_metadata(targets, rows.numerics, timings))


def read_compiled(backend: FirstEntryPrompt, pencils: dict, *, unit: LightUnit, oms: OMGeometry, targets: np.ndarray,
                  spectrum: OpticalUnit, absolute_budget: np.ndarray, compiled: CompiledRead) -> OrderOneRows:
    """Order 1 of the OMs ``targets`` by the compiled loop of the spectrum (step 3).

    :mod:`lighthit._receiver_prompt_numba` holds the four steps of one OM.
    Where the error budget ends between two groups of equal error, their
    order decides which one gets the finer grid; such an OM is read again
    by the tables themselves, whose order is fixed.
    """
    check_receivers(oms.positions_m[targets], oms.looks[targets], oms.origins_ns[targets], oms.polynomial)
    tolerance = pencils.get('_covariance_tolerance', covariance_tolerance(unit.config.smoothing_factor))
    source = backend.reference_atlas.group_arguments(
        pencils, oms.polynomial, unit.config, covariance_tolerance=tolerance, radius_range=backend.radius_range,
        window_end_ns=float(oms.edges_ns[-1]))
    relative = COMMON_RELATIVE_TOLERANCE if spectrum.full_spectrum else BAND_RELATIVE_TOLERANCE
    batch = empty_batch(len(targets), len(oms.edges_ns) - 1)
    compiled.loop(OMs(oms.positions_m, oms.looks, oms.origins_ns, oms.areas_m2), targets,
                  checked_edges(oms.edges_ns), source, *compiled.tables, Budget(relative, absolute_budget), batch)

    details = compiled_details(backend, pencils, spectrum)
    rows = OrderOneRows(charge_pe=batch.charge, bins_pe=batch.bins,
                        numerics=[dict(details, **counts) for counts in batch_numerics(batch, oms.areas_m2[targets])])
    for j in np.flatnonzero(batch.split_tie):
        again = read_one_by_one(backend, pencils, unit=unit, oms=oms, targets=targets[j:j + 1], spectrum=spectrum,
                                absolute_budget=absolute_budget[j:j + 1])
        rows.charge_pe[j], rows.bins_pe[j], rows.numerics[j] = again.charge_pe[0], again.bins_pe[0], again.numerics[0]
    return rows


def compiled_details(backend: FirstEntryPrompt, pencils: dict, spectrum: OpticalUnit) -> dict:
    """The numerics that every OM of a compiled loop shares: the pencils and the tables."""
    details = dict(source_pencils=len(pencils['w0']), covariance_order=3, quadratic_time=True,
                   cached_emission_geometries=len(pencils.get('_first_entry_geometry_representatives', ())),
                   covariance_rule='positive tangent cubature', receiver_reference='first-entry')
    if spectrum.full_spectrum:
        return dict(details, full_spectrum=True, reference_time_nodes=backend.adaptive.fine.config.time_nodes,
                    coarse_time_nodes=backend.adaptive.coarse.config.time_nodes)
    return dict(details, partial_spectrum=True, prepared_band=True,
                reference_path_nodes=backend.geometry.config.path_grid_nodes,
                coarse_time_nodes=backend.spectral.config.time_nodes)


def batch_numerics(batch: OMBatch, areas_m2: np.ndarray) -> Iterator[dict]:
    """The numerics of every OM of a compiled batch: group counts, the bound and the budget of its bins.

    Example
    -------
    >>> batch = empty_batch(1, 3)
    >>> batch.counts[0] = [9, 27, 0, 1, 4, 2, 0]
    >>> batch.bounds[0] = [0.5, 1.0]
    >>> numerics = next(batch_numerics(batch, np.array([0.1])))
    >>> numerics["groups"], numerics["coarse_groups"], numerics["exact_groups"], numerics["bin_l1_bound_pe"]
    (9, 5, 2, 0.05)
    """
    for area_m2, counts, (bound, budget) in zip(areas_m2.tolist(), batch.counts.tolist(), batch.bounds.tolist()):
        groups, samples, inside, outside, fine, exact, guards = counts
        yield dict(groups=groups, covariance_samples=samples, pencils_inside_glass=inside,
                   pencils_outside_atlas=outside, fine_groups=fine, coarse_groups=groups - fine, exact_groups=exact,
                   guard_refinements=guards, bin_l1_bound=bound, bin_l1_budget=budget,
                   bin_l1_bound_pe=bound * area_m2, bin_l1_budget_pe=budget * area_m2)


def read_one_by_one(backend: FirstEntryPrompt, pencils: dict, unit: LightUnit, oms: OMGeometry, targets: np.ndarray, *,
                    spectrum: OpticalUnit | None = None, absolute_budget: np.ndarray | None = None,
                    coarse: bool = False) -> OrderOneRows:
    """Order 1 of the OMs ``targets`` by the table classes, one OM after another on the threads of the pool.

    For tables without stored time bounds, a radial rule that needs
    cubature and OMs whose budget splits a tie. With ``coarse`` the charge
    of the screening, without bins.
    """
    edges_ns = np.empty(0) if coarse else oms.edges_ns

    def one(j: int) -> OMResponse:
        om = targets[j]
        return backend.evaluate(
            pencils=pencils, receiver=oms.positions_m[om], look=oms.looks[om], origin=float(oms.origins_ns[om]),
            polynomial=oms.polynomial, config=unit.config, tables=unit.tables, edges=edges_ns, coarse=coarse,
            absolute_time_budget=0. if absolute_budget is None else float(absolute_budget[j]), unit=spectrum)

    rows = range(len(targets))
    on_threads = min(len(targets), thread_count()) > 1
    responses = list(prompt_pool(thread_count()).map(one, rows) if on_threads else map(one, rows))
    areas_m2 = oms.areas_m2[targets]
    for response, area_m2 in zip(responses, areas_m2):
        numerics = response.metadata
        if 'bin_l1_bound' in numerics:
            numerics['bin_l1_bound_pe'] = numerics['bin_l1_bound'] * area_m2
            numerics['bin_l1_budget_pe'] = numerics.get('bin_l1_budget', 0.) * area_m2
    charge_pe = np.array([response.charge for response in responses]) * areas_m2
    bins_pe = np.zeros((len(targets), max(0, len(edges_ns) - 1)))
    for j, response in enumerate(responses):
        bins_pe[j] = response.bins * areas_m2[j]
    return OrderOneRows(charge_pe=charge_pe, bins_pe=bins_pe, numerics=[r.metadata for r in responses])


def order1_metadata(targets: np.ndarray, numerics: list[dict], timings: dict) -> dict:
    """The metadata of :func:`grouped_order1`: the numerics of every OM by its index, and what they add up to.

    ``order1_receiver_reference`` and ``order1_backward_profile`` name the
    table and the profile it reads: the first entry into the glass, a
    finite-sphere CDF with the full arrival moments.

    Example
    -------
    >>> numerics = [dict(groups=9, pencils_inside_glass=0), dict(groups=4, pencils_inside_glass=2)]
    >>> metadata = order1_metadata(np.array([3, 7]), numerics, {})
    >>> metadata["order1_groups_total"], metadata["order1_oms_with_sources_inside_glass"]
    (13, [7])
    """
    by_om = dict(zip(targets.tolist(), numerics))
    return dict(timings=timings, order1_groups_total=sum(entry['groups'] for entry in numerics),
                order1_receiver_reference='first-entry',
                order1_surface_numerics={str(om): entry for om, entry in by_om.items()},
                order1_oms_with_sources_inside_glass=sorted(
                    om for om, entry in by_om.items() if entry.get('pencils_inside_glass', 0)),
                order1_backward_profile='finite sphere CDF with full arrival moments')
