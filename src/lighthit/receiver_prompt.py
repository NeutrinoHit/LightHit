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
:func:`grouped_order1`, for the OMs ``work``:

1. **Screening** (:meth:`FirstEntryPrompt.screen`): coarse pencils
   (:func:`lighthit.prompt_pencils.compress_screen`) grouped in angle cells
   of ratio :data:`SCREEN_THETA_RATIO` and in two emission-time cells
   (:data:`CHARGE_ONLY_CLOCK_STEP_NS`), charge only, in one compiled loop
   over the OMs (:func:`lighthit._receiver_screening.screen_batch`).
2. **Selection**: the fine pass runs where
   :math:`q_0 + q_e + m\max(\tilde q_1, 0) \ge T`.
3. **Fine pass** (:meth:`GroupedOrder1.fine`): the fine pencils,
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

State between calls
-------------------
The band budget :math:`\delta_{abs}` uses :math:`Q`, the full-spectrum
charge of each OM kept on the kernel by the last call that computed the
full spectrum (:func:`full_spectrum_charge_memory`). The bins of a band
therefore depend on the events the kernel computed before, and the
budget is 0 for an OM without a full-spectrum charge. Callers that need
the same bins for the same event set the memory to zero first
(``kernel._first_entry_common_charge``).

See ``docs/order1-tables.md`` for the tables and ``docs/prompt.md`` for the
route.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Callable

import numpy as np

from ._portable import same_values
from ._prompt_numba import pencil_shape
from ._receiver_band_first import charge_only
from ._receiver_emission_geometry import share_pencil_geometry
from ._receiver_first_batch import FineBatch, fine_batch
from ._receiver_first_lookup import charge_groups
from ._receiver_screening import (GAUSS_ETA, GAUSS_WEIGHTS, ScreenCharges, inverse_angle_rule,
                                  screen_batch)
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
from .receiver_segment import FULL_LEVEL, Order1Result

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
#: the Poisson error of every OM with fewer photoelectrons. The size
#: :math:`N` is chosen by hand, not measured: the origin of this number is
#: open (a requirement from the largest OM charge of the reference events
#: is not recorded).
COMMON_RELATIVE_TOLERANCE = .002

#: Share of the full-spectrum charge :math:`Q` added to the budget of every
#: band, divided among the :math:`B` bands: the bands together get at most
#: :math:`10^{-3} Q` more, half of :data:`COMMON_RELATIVE_TOLERANCE`.
#: Chosen by hand. :math:`Q` is the last full-spectrum charge of the OM on
#: this kernel (:func:`full_spectrum_charge_memory`): the budget of a band
#: depends on what the kernel computed before, and is 0 when it computed no
#: full spectrum for that OM. The value is chosen by hand; its origin is
#: open. "Common" in the names of this module is the full spectrum, common
#: to all bands; other modules read these names, so they stay.
COMMON_CHARGE_BUDGET = .001

#: Largest ``| |look| - 1 |`` of the unit looks of the OMs that the screening
#: accepts. A look is a unit vector in float64 (an error of a few
#: :math:`10^{-16}`); :math:`10^{-12}` is a margin of about
#: :math:`5\cdot10^{3}` epsilons, chosen by hand.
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


def band_time_budget(full_spectrum_charge_pe: float, wavelength_count: int, area_m2: float) -> float:
    r"""The absolute time budget of a band, per unit area (step 3).

    .. math::
        \delta_{abs} = \frac{10^{-3}\,|Q|}{B\,A},

    with :data:`COMMON_CHARGE_BUDGET` for :math:`10^{-3}`. It is 0 for
    :math:`A = 0` (an OM without area has no charge to bin) and for
    :math:`Q = 0` (no full-spectrum charge of the OM on the kernel yet).

    Parameters
    ----------
    full_spectrum_charge_pe : float
        :math:`Q`, pe.
    wavelength_count : int
        :math:`B`.
    area_m2 : float
        :math:`A`, m\ :sup:`2`.

    Returns
    -------
    float
        :math:`\delta_{abs}`, pe/m\ :sup:`2`.

    Example
    -------
    :math:`Q = 100` pe over :math:`B = 32` bands and :math:`A = 0.5` m\ :sup:`2`:
    :math:`10^{-3}\cdot 100/(32 \cdot 0.5) = 0.00625`:

    >>> band_time_budget(100.0, 32, 0.5)
    0.00625
    >>> band_time_budget(100.0, 32, 0.0), band_time_budget(0.0, 32, 0.5)
    (0.0, 0.0)
    """
    if not area_m2 > 0:
        return 0.
    return COMMON_CHARGE_BUDGET * abs(full_spectrum_charge_pe) / wavelength_count / area_m2


def full_spectrum_charge_memory(kernel: TransportKernel, om_count: int) -> np.ndarray:
    r"""The charge :math:`Q` of the last full-spectrum order 1 of every OM, kept on the kernel.

    The array lives in ``kernel._first_entry_common_charge`` (set by
    :func:`lighthit.prompt.transport_prompt`, the muon secondary route and
    the benchmark scripts); it is created, zero, when the kernel has none
    or one of another length.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    om_count : int
        The number of OMs, N.

    Returns
    -------
    (N,) array
        :math:`Q`, pe; it is updated in place by :func:`grouped_order1`.

    Example
    -------
    >>> from types import SimpleNamespace
    >>> kernel = SimpleNamespace()
    >>> memory = full_spectrum_charge_memory(kernel, 3)
    >>> memory[1] = 5.0
    >>> float(full_spectrum_charge_memory(kernel, 3)[1]), len(full_spectrum_charge_memory(kernel, 4))
    (5.0, 4)
    """
    memory = getattr(kernel, '_first_entry_common_charge', None)
    if memory is None or len(memory) != om_count:
        memory = np.zeros(om_count)
        kernel._first_entry_common_charge = memory
    return memory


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
    evaluate : callable
        ``charge_groups`` (full spectrum) or ``charge_only`` (one band).
    arguments : tuple
        Table arguments of ``evaluate``; the order is in the docstring of
        :meth:`FirstEntryPrompt.full_spectrum_lookup` and
        :meth:`FirstEntryPrompt.band_lookup`.
    """
    evaluate: Callable
    arguments: tuple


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
        Numerics of the groups and the lookup: ``groups``,
        ``covariance_samples`` (screening) or the counts of the fine
        grouping, ``group_seconds`` and ``lookup_seconds`` (s), and for the
        spectra the bound ``bin_l1_bound_pe`` of the bin error and its
        budget ``bin_l1_budget_pe``, pe.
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
            self.radius_range[0], self.radius_range[1])

    def full_spectrum_lookup(self) -> ChargeLookup:
        """The charge-only kernel and its table arguments for the full spectrum (the coarse adaptive atlas).

        Returns
        -------
        ChargeLookup
            ``charge_groups`` and its arguments: ``log_radii_m``, ``radius_m``
            (of the glass), ``g``, ``mu_t``, ``mu_s``, ``s0w``, ``s2w``,
            the largest ``speed``, ``hit_charge``, ``miss_charge``.
        """
        atlas = self.adaptive.coarse
        optics = atlas.tables
        arguments = (np.log(atlas.radii_m), atlas.radius_m, atlas.g, optics['mut'], optics['mus'], optics['s0w'],
                     optics['s2w'], float(np.max(optics['speed'])), atlas.hit_charge, atlas.miss_charge)
        return ChargeLookup(evaluate=charge_groups, arguments=arguments)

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
            ``charge_only`` and its arguments: ``radius_m`` (of the glass),
            ``g``, ``log_radii_m``, ``mu_t``, ``mu_s``, ``speed`` of the band,
            ``s0w``, ``s2w``, ``hit_charge``, ``miss_charge`` of the band.
        """
        bands = self.spectral
        optics = optical_tables(tables)
        arguments = (bands.radius_m, bands.g, np.log(bands.radii_m), float(bands.tables['mut'][band]),
                     float(bands.tables['mus'][band]), float(bands.tables['speed'][band]),
                     float(optics['s0w'][0]), float(optics['s2w'][0]), bands.hit_charge[band],
                     bands.miss_charge[band])
        return ChargeLookup(evaluate=charge_only, arguments=arguments)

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
            return screen_batch(positions=positions, looks=looks, origins=origins, targets=ids,
                                source_arguments=source_arguments, evaluate=lookup.evaluate,
                                lookup_arguments=lookup.arguments)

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

    def fine_tables(self, unit: OpticalUnit) -> tuple | None:
        """Prepare the charge and time kernels for one spectrum with quadratic bounds.

        Each grid uses radii in m and speeds in m/ns. The last two
        entries are the panel coefficients and the maximum variations
        of the two grids. Spectra without stored bounds use scalar reads.

        >>> from lighthit.examples.glass_tables import example_glass_kernel
        >>> kernel = example_glass_kernel([[3., 0., 0.]])
        >>> backend = first_entry_backend(kernel)
        >>> unit = backend.optical_unit(spectral_tables(kernel))
        >>> unit.full_spectrum
        True
        """
        if unit.full_spectrum:
            if not self.adaptive.uses_quadratic_time or not self.adaptive.shares_cells:
                return None
            coarse, fine = self.adaptive.coarse, self.adaptive.fine
            common = self.full_spectrum_lookup().arguments
            lookup = common + (self.adaptive.hit_error, self.adaptive.miss_error)
            grids = []
            panels = ()
            for atlas in (coarse, fine):
                layout = atlas.time_rows(np.ones((2, len(atlas.radii_m)), bool))
                hit, miss = (atlas.hit_cdf, atlas.miss_cdf) if layout is None else layout
                grids.append(common[:8] + (atlas.metadata['time_u_max'], atlas.hit_charge, hit,
                                           atlas.hit_integral, atlas.miss_charge, miss, atlas.miss_integral,
                                           layout is not None))
                rule = atlas._time_panels(True)
                panels += (rule.sinh_u, rule.linear, rule.quadratic, rule.total_variation)
            return lookup, grids[0], grids[1], panels, (panels[3].max(), panels[7].max())

        if unit.band is None:
            return None
        bands, geometry = self.spectral, self.geometry
        rules = bands._quadratic_rules(geometry)
        if rules is None:
            return None
        band = unit.band.band
        rows = bands.band_rows(band)
        optics = bands.band_optics(band, unit.band.tables)
        scale = (bands.radius_m, bands.g, rows['log_radii'], optics.mu_t_per_m, optics.mu_s_per_m,
                 optics.speed_m_per_ns, optics.s0, optics.s2)
        lookup = scale + (rows['hit_charge'], rows['miss_charge'], rows['hit_error'], rows['miss_error'])
        maximum = bands.metadata['time_u_max']
        coarse = primitive_weights(bands.config.time_nodes, maximum)
        fine = primitive_weights(geometry.config.path_grid_nodes, maximum)
        grid = scale + (maximum, rows['hit_cdf'], rows['miss_cdf'], bands.geometry_indices,
                        geometry.hit_cdf, geometry.miss_cdf, geometry.radii_unit, geometry.max_excess_unit,
                        coarse.sinh, coarse.linear, fine.sinh, fine.linear)
        panels = tuple(_panel_arguments(rules).values())
        return lookup, grid, (), panels, (panels[6].max(), panels[7].max())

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
                radial_only=coarse, radius_range=self.radius_range)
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


@dataclass(frozen=True)
class OMGeometry:
    r"""The OMs and the optics of one call of :func:`grouped_order1`.

    Attributes
    ----------
    positions_m, looks : (N, 3) arrays
        OM centres (m) and unit looks.
    areas_m2 : (N,) array
        Collection areas, m\\ :sup:`2`.
    origins_ns : (N,) array
        Clock origins, ns.
    edges_ns : (E,) array
        Time edges, ns.
    polynomial : (<=4,) array
        Acceptance :math:`p_0 \dots p_3` (module docstring, Notation).
    tables : dict
        Water optics on the wavelength nodes of the source (module
        docstring, Notation).
    config : lighthit.prompt.PromptConfig
        Grouping and screening settings.
    """
    positions_m: np.ndarray
    looks: np.ndarray
    areas_m2: np.ndarray
    origins_ns: np.ndarray
    edges_ns: np.ndarray
    polynomial: np.ndarray
    tables: dict
    config: PromptConfig


@dataclass
class GroupedTotals:
    """Order 1 of the OMs gathered over the steps of :func:`grouped_order1`.

    Attributes
    ----------
    charge_pe : (N,) array
        :math:`\\tilde q_1` of the OMs at the screening, :math:`q_1` of the fine ones, pe.
    bins_pe : (N, E - 1) array
        Bins of the fine OMs, pe.
    level : (N,) int8 array
        ``order1_level``.
    statistics : dict
        The numerics of each fine OM, by the index as text.
    timings : dict
        Run time of each part, s.
    groups_total : int
        The groups of all OMs and passes.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    level: np.ndarray
    statistics: dict
    timings: dict
    groups_total: int

    @classmethod
    def empty(cls, om_count: int, bin_count: int) -> GroupedTotals:
        """Totals of zero for ``om_count`` OMs and ``bin_count`` time bins.

        Example
        -------
        >>> totals = GroupedTotals.empty(3, 4)
        >>> totals.charge_pe.shape, totals.bins_pe.shape, totals.groups_total
        ((3,), (3, 4), 0)
        """
        return cls(charge_pe=np.zeros(om_count), bins_pe=np.zeros((om_count, bin_count)),
                   level=np.zeros(om_count, np.int8), statistics={}, timings={}, groups_total=0)

    def store_screen(self, orders: list[OMOrder1]) -> None:
        """Step 1: store the screened OMs, at the screening level, and add their group times."""
        for om in orders:
            self.charge_pe[om.index] = om.charge
            self.level[om.index] = SCREEN_LEVEL
            self.groups_total += om.metadata['groups']
            for key, seconds in (('order1_screen_group_seconds', om.metadata['group_seconds']),
                                 ('order1_screen_lookup_seconds', om.metadata['lookup_seconds'])):
                self.timings[key] = self.timings.get(key, 0.) + seconds

    def store_fine(self, orders: list[OMOrder1]) -> None:
        """Steps 3 and 4: store the fine OMs with their bins, at the fine level."""
        for om in orders:
            self.charge_pe[om.index] = om.charge
            self.bins_pe[om.index] = om.bins
            self.level[om.index] = FULL_LEVEL
            self.statistics[str(om.index)] = om.metadata
            self.groups_total += om.metadata['groups']


class GroupedOrder1:
    """The OMs ``work`` of one call of :func:`grouped_order1`: the order 1 of a set of pencils at chosen OMs.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Kernel with a glass bundle.
    oms : OMGeometry
        The OMs and the optics.
    reuse_geometry : bool
        Share the geometry of pencils with equal positions in the fine pass.
    coarse_only : bool
        Only the screening: no optics unit is prepared.
    """

    def __init__(self, kernel: TransportKernel, oms: OMGeometry, *, reuse_geometry: bool, coarse_only: bool) -> None:
        self.kernel = kernel
        self.oms = oms
        self.reuse_geometry = reuse_geometry
        self.backend = first_entry_backend(kernel)
        self.optical_unit = None if coarse_only else self.backend.optical_unit(oms.tables)
        self.full_spectrum_charge_pe = full_spectrum_charge_memory(kernel, len(oms.positions_m))

    def prepare(self, pencils: dict, *, coarse: bool) -> None:
        """Add to ``pencils`` what the lookups read: the shape, and the shared geometry of the fine pass."""
        if '_first_entry_shape' not in pencils:
            pencils['_first_entry_shape'] = pencil_shape(pencils['direction'], pencils['major'], pencils['pos_cov'])
        if self.reuse_geometry and not coarse:
            share_pencil_geometry(pencils)

    def screen(self, pencils: dict, targets: np.ndarray, timings: dict) -> list[OMOrder1]:
        """Step 1: the screened charge of the OMs ``targets``, times the area.

        The batched screening of :meth:`FirstEntryPrompt.screen`; where it does not
        apply, the OMs are screened one by one (:meth:`evaluate_oms` with ``coarse``).
        """
        self.prepare(pencils, coarse=True)
        oms = self.oms
        batch_timing = {}
        with timed(batch_timing, 'seconds'):
            screened = self.backend.screen(pencils=pencils, positions=oms.positions_m, looks=oms.looks,
                                           origins=oms.origins_ns, targets=targets, polynomial=oms.polynomial,
                                           config=oms.config, tables=oms.tables)
        if screened is None:
            return self.evaluate_oms(pencils, targets, coarse=True)
        timings['order1_screen_group_lookup_seconds'] = batch_timing['seconds']
        return [OMOrder1(index=int(index), charge=screened.charge[j] * oms.areas_m2[index], bins=np.empty(0),
                         metadata=dict(groups=int(screened.groups[j]), covariance_samples=int(screened.samples[j]),
                                       group_seconds=0., lookup_seconds=0., batched_screen=True))
                for j, index in enumerate(targets)]

    def screen_step(self, elements: SpectralLightElements, segments: Segments, targets: np.ndarray,
                    totals: GroupedTotals) -> None:
        """Step 1: compress the coarse pencils, screen the OMs ``targets`` and store them in ``totals``."""
        with timed(totals.timings, 'order1_screen_compress_seconds'):
            pencils = compress_screen(elements, segments, self.oms.config)
        with timed(totals.timings, 'order1_screen_eval_seconds'):
            totals.store_screen(self.screen(pencils, targets, totals.timings))

    def fine_step(self, elements: SpectralLightElements, segments: Segments, targets: np.ndarray,
                  totals: GroupedTotals) -> dict:
        """Step 3: compress the fine pencils, compute the OMs ``targets`` with bins and store them in ``totals``.

        Returns the fine pencils, which step 4 reuses for the OMs it adds.
        """
        with timed(totals.timings, 'order1_compress_seconds'):
            pencils = fine_pencils(elements, segments, self.oms.config)
        with timed(totals.timings, 'order1_eval_seconds'):
            self.fine(pencils, targets, totals)
        return pencils

    def fine(self, pencils: dict, targets: np.ndarray, totals: GroupedTotals) -> None:
        """Store the sum of each target's groups times its area in square metres.

        The absolute allowance is the common charge share per band and
        unit area. The full spectrum sets this charge for subsequent bands.
        See :func:`grouped_order1` for a complete example.
        """
        self.prepare(pencils, coarse=False)
        oms = self.oms
        tables = self.backend.fine_tables(self.optical_unit)
        if tables is None or not len(oms.edges_ns):
            totals.store_fine(self.evaluate_oms(pencils, targets, coarse=False))
            return
        check_receivers(oms.positions_m[targets], oms.looks[targets], oms.origins_ns[targets], oms.polynomial)
        tolerance = pencils.get('_covariance_tolerance', covariance_tolerance(oms.config.smoothing_factor))
        source = self.backend.reference_atlas.group_arguments(
            pencils, oms.polynomial, oms.config, covariance_tolerance=tolerance, radius_range=self.backend.radius_range)
        absolute = np.zeros(len(targets))
        common = self.optical_unit.full_spectrum
        if not common:
            areas = oms.areas_m2[targets]
            share = COMMON_CHARGE_BUDGET * abs(self.full_spectrum_charge_pe[targets])
            np.divide(share / len(self.kernel.wavelength.wavelength_nm), areas, out=absolute, where=areas > 0)
        batch = fine_batch(oms.positions_m, oms.looks, oms.origins_ns, oms.areas_m2, targets,
                           checked_edges(oms.edges_ns), source,
                           COMMON_RELATIVE_TOLERANCE if common else BAND_RELATIVE_TOLERANCE, absolute, *tables)
        self.store_batch(batch, targets, pencils, totals)

    def store_batch(self, batch: FineBatch, targets: np.ndarray, pencils: dict, totals: GroupedTotals) -> None:
        """Store charges and bins in pe with the group counts of each OM.

        Only a budget boundary between equal errors requires the scalar
        sort order. See :func:`grouped_order1` for the recorded levels.
        """
        oms = self.oms
        common = self.optical_unit.full_spectrum
        if common:
            self.full_spectrum_charge_pe[targets] = batch.charge
        totals.charge_pe[targets] = batch.charge
        totals.bins_pe[targets] = batch.bins
        totals.level[targets] = FULL_LEVEL
        totals.groups_total += int(batch.counts[:, 0].sum())
        details = dict(source_pencils=len(pencils['w0']), covariance_order=3, quadratic_time=True,
                       cached_emission_geometries=len(pencils.get('_first_entry_geometry_representatives', ())),
                       covariance_rule='positive tangent cubature', receiver_reference='first-entry')
        if common:
            details.update(full_spectrum=True, reference_time_nodes=self.backend.adaptive.fine.config.time_nodes,
                           coarse_time_nodes=self.backend.adaptive.coarse.config.time_nodes)
        else:
            details.update(partial_spectrum=True, prepared_band=True,
                           reference_path_nodes=self.backend.geometry.config.path_grid_nodes,
                           coarse_time_nodes=self.backend.spectral.config.time_nodes)
        for om, counts, (bound, budget) in zip(targets.tolist(), batch.counts.tolist(), batch.bounds.tolist()):
            n, samples, inside, outside, refined, exact, guards = counts
            area = oms.areas_m2[om]
            totals.statistics[str(om)] = dict(
                details, groups=n, covariance_samples=samples, pencils_inside_glass=inside,
                pencils_outside_atlas=outside, fine_groups=refined, coarse_groups=n - refined,
                exact_groups=exact, guard_refinements=guards, bin_l1_bound=bound, bin_l1_budget=budget,
                bin_l1_bound_pe=bound * area, bin_l1_budget_pe=budget * area)

        for j in np.flatnonzero(batch.split_tie):
            totals.groups_total -= int(batch.counts[j, 0])
            totals.store_fine([self.evaluate_om(pencils, targets[j], coarse=False)])

    def check_pass(self, totals: GroupedTotals, pencils: dict, targets: np.ndarray) -> np.ndarray:
        """Step 4: the fine pass of the OMs ``targets`` that the check adds; returns their :math:`q_1`, pe."""
        pass_timing = {}
        with timed(pass_timing, 'seconds'):
            self.fine(pencils, targets, totals)
        totals.timings['order1_eval_seconds'] += pass_timing['seconds']
        return totals.charge_pe[targets]

    def evaluate_oms(self, pencils: dict, targets: np.ndarray, *, coarse: bool) -> list[OMOrder1]:
        """Order 1 of the OMs ``targets`` one by one, on threads when there are several.

        Read by tables without stored time bounds, by charges without time
        bins and by a radial rule that needs cubature.
        """
        def one(index: int) -> OMOrder1:
            return self.evaluate_om(pencils, index, coarse=coarse)

        if min(len(targets), thread_count()) > 1:
            return list(prompt_pool(thread_count()).map(one, targets))
        return [one(index) for index in targets]

    def evaluate_om(self, pencils: dict, index: int, *, coarse: bool) -> OMOrder1:
        """Order 1 of one OM, with the time budget of step 3, times the area.

        A full-spectrum fine charge is kept as :math:`Q` of the OM
        (:func:`full_spectrum_charge_memory`).
        """
        oms = self.oms
        area_m2 = oms.areas_m2[index]
        budget = 0. if coarse else band_time_budget(self.full_spectrum_charge_pe[index],
                                                    len(self.kernel.wavelength.wavelength_nm), area_m2)
        response = self.backend.evaluate(pencils=pencils, receiver=oms.positions_m[index], look=oms.looks[index],
                                         origin=float(oms.origins_ns[index]), polynomial=oms.polynomial,
                                         config=oms.config, tables=oms.tables,
                                         edges=np.empty(0) if coarse else oms.edges_ns, coarse=coarse,
                                         absolute_time_budget=budget, unit=self.optical_unit)
        metadata = response.metadata
        if not coarse and metadata.get('full_spectrum'):
            self.full_spectrum_charge_pe[index] = response.charge * area_m2
        if 'bin_l1_bound' in metadata:
            metadata['bin_l1_bound_pe'] = metadata['bin_l1_bound'] * area_m2
            metadata['bin_l1_budget_pe'] = metadata.get('bin_l1_budget', 0.) * area_m2
        return OMOrder1(index=int(index), charge=response.charge * area_m2,
                        bins=response.bins * area_m2, metadata=metadata)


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


def order1_metadata(totals: GroupedTotals, *, screen: bool, check: ScreenCheck | None = None) -> dict:
    """The metadata of :class:`lighthit.receiver_segment.Order1Result` of :func:`grouped_order1`.

    ``order1_batch_omission`` is zero: this route skips no batch of pencils.
    ``order1_receiver_reference`` and ``order1_backward_profile`` name the
    table and the profile it reads: the first entry into the glass, a
    finite-sphere CDF with the full arrival moments.

    Parameters
    ----------
    totals : GroupedTotals
    screen : bool
        Whether the screening ran.
    check : ScreenCheck, optional
        The check of step 4, if it ran. ``order1_screen`` then carries the
        smallest ratio :math:`\\xi` (``smallest_ratio``, ``inf`` when no fine OM
        has light) and the OMs the check added (``widened``, a list of
        indices; empty when :math:`\\xi m \\ge 1`).

    Returns
    -------
    dict

    Example
    -------
    >>> totals = GroupedTotals.empty(2, 3)
    >>> totals.level[:] = [2, 1]
    >>> metadata = order1_metadata(totals, screen=True)
    >>> metadata['order1_screen'], metadata['order1_groups_total']
    ({'enabled': True, 'fine_modules': 1, 'coarse_only_modules': 1}, 0)
    >>> checked = order1_metadata(totals, screen=True, check=ScreenCheck(smallest_ratio=0.5, widened=None))
    >>> checked['order1_screen']['smallest_ratio'], checked['order1_screen']['widened']
    (0.5, [])
    """
    screen_record = dict(enabled=screen, fine_modules=int(np.sum(totals.level == FULL_LEVEL)),
                         coarse_only_modules=int(np.sum(totals.level == SCREEN_LEVEL)))
    if check is not None:
        screen_record['smallest_ratio'] = check.smallest_ratio
        screen_record['widened'] = [] if check.widened is None else [int(index) for index in check.widened]
    with_sources_inside_glass = sorted(int(key) for key, numerics in totals.statistics.items()
                                       if numerics.get('pencils_inside_glass', 0))
    return dict(timings=totals.timings, order1_level=totals.level,
                order1_batch_omission=np.zeros((len(totals.level), 2)), order1_groups_total=totals.groups_total,
                order1_receiver_reference='first-entry', order1_surface_numerics=totals.statistics,
                order1_oms_with_sources_inside_glass=with_sources_inside_glass,
                order1_screen=screen_record,
                order1_backward_profile='finite sphere CDF with full arrival moments')


def selected_oms(*, work: np.ndarray, base_pe: np.ndarray, coarse_pe: np.ndarray, margin: float,
                 threshold_pe: float) -> np.ndarray:
    r"""The OMs of ``work`` that get the fine pass (step 2).

    .. math::
        q_0 + q_e + m\max(\tilde q_1, 0) \ge T,

    with ``base_pe`` for :math:`q_0 + q_e`.

    Parameters
    ----------
    work : (W,) int array
        The computed OMs.
    base_pe : (N,) array
        :math:`q_0 + q_e`, pe.
    coarse_pe : (N,) array
        :math:`\tilde q_1`, pe.
    margin : float
        :math:`m`.
    threshold_pe : float
        :math:`T`, pe.

    Returns
    -------
    (F,) int array
        The OMs at or above the threshold, in the order of ``work``.

    Example
    -------
    OM 1 has :math:`0.25 + 3\cdot 0.25 = 1 \ge T = 1` (the point of equality
    is selected), OM 0 has :math:`0 + 3\cdot 0.125 = 0.375 < 1`, OM 2 a
    negative :math:`\tilde q_1` counted as 0 and so :math:`0.5 < 1`:

    >>> selected_oms(work=np.arange(3), base_pe=np.array([0.0, 0.25, 0.5]),
    ...              coarse_pe=np.array([0.125, 0.25, -4.0]), margin=3.0, threshold_pe=1.0)
    array([1])
    """
    reach_pe = base_pe[work] + margin * np.maximum(coarse_pe[work], 0.)
    return work[reach_pe >= threshold_pe]


def grouped_order1(kernel: TransportKernel, *, elements: SpectralLightElements, segments: Segments,
                   positions: np.ndarray, looks: np.ndarray, areas: np.ndarray, origins: np.ndarray,
                   work: np.ndarray, tables: dict, polynomial: np.ndarray, edges: np.ndarray,
                   config: PromptConfig, order0_charge: np.ndarray, coarse_only: bool = False,
                   selection_extra_charge: np.ndarray | None = None, reuse_geometry: bool = False) -> Order1Result:
    r"""Order 1 of a shower at the OMs ``work``: screening, selection, fine pass and its check (steps 1-4).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Kernel with a glass bundle.
    elements, segments
        Light elements and their segments (:func:`lighthit.prompt_pencils.compress`).
    positions, looks : (N, 3) arrays
        OM centres (m) and unit looks.
    areas : (N,) array
        Collection areas, m\ :sup:`2`.
    origins : (N,) array
        Clock origins, ns.
    work : (W,) int array
        OMs to compute.
    tables : dict
        Water optics on the wavelength nodes of the source (module
        docstring, Notation).
    polynomial : (<=4,) array
        Acceptance :math:`p_0 \dots p_3` (module docstring, Notation).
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

    Notes
    -----
    The time budget of a band reads and updates the full-spectrum charges
    :math:`Q` kept on the kernel (:func:`full_spectrum_charge_memory`).

    Example
    -------
    A shower of 400 elements, one OM 3 m from it and one 27 m away, the
    threshold of the OMs :math:`T = 0.01` pe and the margin :math:`m = 3`.
    The OM at 3 m passes the selection and gets bins, whose sum is at most
    its charge (the bins cover a finite time window; level 2); the far OM
    has :math:`3\tilde q_1 < T` and stays at the screening (level 1, no
    bins):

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
    >>> result = grouped_order1(kernel, elements=prepared.elements, segments=prepared.segments,
    ...                         positions=oms.positions_m, looks=oms.looks, areas=oms.areas_m2,
    ...                         origins=prepared.origins_ns, work=np.arange(2), tables=tables,
    ...                         polynomial=polynomial, edges=oms.edges_ns, config=settings,
    ...                         order0_charge=np.zeros(2))
    >>> result.metadata["order1_level"], result.charge.round(4)
    (array([2, 1], dtype=int8), array([0.7566, 0.0027]))
    >>> bool(0 < result.bins[0].sum() <= result.charge[0]), float(result.bins[1].sum())
    (True, 0.0)
    """
    oms = OMGeometry(positions_m=positions, looks=looks, areas_m2=areas, origins_ns=origins,
                     edges_ns=edges, polynomial=polynomial, tables=tables, config=config)
    run = GroupedOrder1(kernel, oms, reuse_geometry=reuse_geometry, coarse_only=coarse_only)
    totals = GroupedTotals.empty(len(positions), len(edges) - 1)

    base_pe = order0_charge + (0. if selection_extra_charge is None else np.asarray(selection_extra_charge, float))
    threshold_pe = kernel.config.threshold_pe
    screen = coarse_only or (config.screen and threshold_pe > 0 and len(work) > 0)
    fine = work
    check = None

    # 1. screening
    if screen:
        run.screen_step(elements, segments, work, totals)

        # 2. selection: q_0 + q_e + m max(q~_1, 0) >= T
        if not coarse_only:
            fine = selected_oms(work=work, base_pe=base_pe, coarse_pe=totals.charge_pe,
                                margin=config.screen_margin, threshold_pe=threshold_pe)
    coarse_pe = totals.charge_pe.copy()

    # 3. fine pass
    if not coarse_only and len(fine):
        pencils = run.fine_step(elements, segments, fine, totals)

        # 4. check of the screening
        if screen:
            check = check_screen(coarse_pe=coarse_pe, fine_pe=totals.charge_pe, fine=fine, work=work,
                                 level=totals.level, base_pe=base_pe, tolerance_pe=0.0,
                                 margin=config.screen_margin, threshold_pe=threshold_pe,
                                 fine_pass=partial(run.check_pass, totals, pencils))
    return Order1Result(charge=totals.charge_pe, bins=totals.bins_pe,
                        metadata=order1_metadata(totals, screen=screen, check=check))
