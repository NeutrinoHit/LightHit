r"""Direct and scattered light of one muon event.

Why
---
The charge and the time bins that a muon event leaves on an optical module
(OM) are a sum of five parts: the direct light of the charged steps (order 0),
the light that the primary track scatters once (order 1) and more than once
(orders :math:`\ge 2`), and the same two orders for every secondary family
(shower, hadronic, late, soft). The primary track has finite-track atlases.
Secondary families have their own axes and clocks, so each one is solved
separately and the results are added on the clock of each OM. Joint calls
share the interpolation of the RTE kernels and the matrix products across
packets while keeping each packet's frame, clock and receiver pairs. Only the
OMs selected by an independent preview are evaluated in detail; the others
carry directional scattered-charge estimates.

Notation
--------
================================  ==========================  ==============================================
symbol                            code                        meaning, unit
================================  ==========================  ==============================================
:math:`d`                         OM index                    optical module
:math:`p`                         packet index                secondary packet (ancestry partition)
:math:`b`                         wavelength node             band of the spectral quadrature
:math:`j`                         column of ``charge_pe``     scattering order: 0, 1 or >=2
:math:`Q_{j,d}`                   ``charge_pe``               all-time charge of scattering order :math:`j`, pe
:math:`\omega`                    ``omega_per_ns``            angular frequency of the RTE grid, rad/ns
:math:`S_d(\omega)`               ``spectrum_pe`` (F, D)      absolute-time spectrum of orders :math:`\ge 2`, pe
:math:`t_d`                       ``time_origin_ns``          per-OM time origin, ns
:math:`W_{bd}`                    ``scale`` (W, D)            quadrature weight, spectral efficiency, area
:math:`n`                         ``phase_index``             phase index of the medium
:math:`Q_{\mathrm{extra},d}`      ``selection_extra_charge``  charge of other event sources, pe
threshold                         ``threshold_pe``            charge that switches an OM on, pe
:math:`A_{b,k,l}`                 ``joint.angular``           angular coefficients of a point source
:math:`r_{lo}, r_{hi}`            ``window``                  radial window of the receiver boundary, m
:math:`\widehat Q_{pd}`           ``predicted``               centroid prediction of secondary charge, pe
cost                              ``cost``                    points of a packet source
:math:`\epsilon`                  ``ge2_skip_epsilon``        omitted fraction of the predicted charge
:math:`s`                         ``ge2_skip_safety``         safety factor of the prediction
:math:`f`                         ``ge2_skip_near_factor``    nearness factor of the centroid approximation
================================  ==========================  ==============================================

The all-time charge of orders :math:`\ge 2` is the spectrum at zero frequency,
:math:`Q_{\ge 2,d} = S_d(\omega = 0)`; this needs ``omega_per_ns[0] = 0``,
which the frequency grids of the RTE tables satisfy. The route refuses
another grid (:func:`_require_zero_frequency`).

Method
------
1. **Direct light.** The direct ring of the original steps gives order 0
   (charge and bins) of every OM on the event clock. The independent preview
   gets this exact charge, and its adaptive OM selection proposes batches of
   OMs. Steps 2 to 5 run on each batch, with the same clock for the primary
   and the secondaries.
2. **Primary light.** The finite-track atlases (or their direct fallbacks)
   give orders 1 and :math:`\ge 2` of the primary. Order 0 is not repeated.
3. **Secondary order 1.** In packet mode, each ancestry packet has one
   grouped physical-time solve with the spectral bands fused when enabled.
   In axial mode, eligible shower and general packets keep their own solve
   and the other steps share solves in axial pieces.
4. **Secondary orders >=2.** With the joint backend, compile angular point
   sources per packet. A centroid prediction at zero frequency chooses distant
   packet-OM pairs to omit. At each OM, visit the candidate pairs in
   decreasing order of point count per predicted charge and omit each one
   whose :math:`s|\widehat Q_{pd}|` still fits in the remaining budget:
   :math:`s\sum_{p\,\mathrm{omitted}} |\widehat Q_{pd}|
   \le \epsilon |\sum_p\widehat Q_{pd}|`. This bounds the sum of the omitted
   centroid estimates (pe). Pairs near the source or crossing a radial
   boundary stay in the calculation. Full-band packets share one queue.
   Elements represented by the prepared band fold share another. Each queue
   is flushed when its point count reaches the batch target, and both are
   drained after the last packet.
5. **OM clock and sum.** (5a) For the secondaries of orders :math:`\ge 2`,
   invert :math:`S_d(\omega)e^{-i\omega t_d}` on the relative bin edges.
   (5b) Add primary and secondary charge and bins by scattering order.
6. **Unselected OMs.** They carry the directional scattered-charge estimates
   of the preview. The active mask applies the threshold to the event sum of
   the OMs evaluated in detail,
   :math:`\mathrm{active}_d = \mathrm{evaluated}_d \wedge
   (\sum_j Q_{j,d} + Q_{\mathrm{extra},d} \ge \mathrm{threshold})`. A
   preview-only OM is never active: its charge is an estimate, and the
   estimate is not allowed to switch an OM on.

The source binning and finite RTE pack set the resolution of the scattered
light. See docs/muon-route.md and docs/muon-secondaries.md.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import copy
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from time import perf_counter, process_time
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from .._jit import njit
from numpy.typing import ArrayLike

from ..constants import C_VACUUM_M_PER_NS
from .muon_packets import PacketConfig

if TYPE_CHECKING:
    from ..axial_source import AxisFrame
    from ..band_fold import BandFold
    from ..ge2_kernel_store import Ge2KernelStore
    from ..prompt import PromptConfig
    from ..g4_source import LightElements
    from ..sources import SpectralLightElements
    from ..transport import HybridTransportResponse, TransportKernel
    from .adaptive_screen import AdaptiveScreenConfig
    from .joint_source import JointSource
    from .muon_packets import SourcePacket
    from .preview import Preview
    from .secondary_first import SecondaryFirst
    from .track_first_atlas import TrackFirstAtlasStore
    from .track_ge2_atlas import DiskTrackGe2Atlas


AXIAL_BASIS_TIME_STEP_NS = .1
"""Time grid of the axial fallback response (``basis`` backend), ns.

The cubic deposit turns a frequency :math:`\\omega` into itself within
:math:`\\tfrac{3}{128}(\\omega h)^4`: 4.9e-6 at the highest frequency of the
tables, 1.2 rad/ns. The route's own time cell is ``JointMuonConfig.ge2_tau_step_ns`` = 0.5 ns.
"""

CENTROID_PAIR_BLOCK = 128
"""Packet-OM pairs per stationary contraction of the centroid prediction.

A performance setting: the block keeps per-packet float64 sums. Blocks of 32 and
512 take the same time for muons of 300 GeV and 1 TeV.
"""

FOLD_OMEGA_ATOL_PER_NS = 1e-12
"""Absolute tolerance of the frequency grid of a prepared fold, rad/ns.

It only absorbs the float64 round-off of values written to and read from the
fold file; a grid that differs by more is another grid.
"""

FOLD_RESIDUAL_RTOL = 1e-9
"""Relative tolerance of the design residual of a prepared fold.

Same purpose as :data:`FOLD_OMEGA_ATOL_PER_NS`: round-off of the stored value.
"""

PREDICTION_DENOMINATOR_FLOOR = 1e-300
"""Positive floor of :math:`s|\\widehat Q_{pd}|` in the omission ratio.

A packet with zero predicted charge gets the largest ratio (omitted first, at
no cost to the budget) instead of a division by zero. The floor is far above
the smallest normal float64 number, :math:`2.2\\times10^{-308}`.
"""

ORDER1_PREVIEW = 1
"""Level of the order 1 charge of an OM that carries the preview estimate."""

ORDER1_DETAILED = 2
"""Level of the order 1 charge of an OM evaluated in detail."""


@dataclass(frozen=True)
class JointMuonConfig:
    """Settings of the muon route.

    Source grid steps, prompt radius, seed fraction and axial piece scale
    follow the convergence checks in docs/muon-secondaries.md (table
    "numbers of the route"). The batch size, point precision and fold
    tolerance are speed settings.
    The skip fractions give the budget relative to computed charge for order 1
    and predicted charge for orders >=2. PacketConfig supplies the ancestry
    partition scales. The event route passes the UID of the incoming muon.

    Secondary Q1: grouped physical-time solver with the spectral bands fused and weak
    packet-OM pairs omitted under a certified bound (``first_*``). Secondary >=2:
    point RTE sources applied in float32 batches, with predicted weak pairs omitted
    (``ge2_*``). ``ge2_backend='basis'`` and ``ge2_operator='scalar'`` select
    alternative implementations outside the default :class:`lighthit.muon.MuonTransport`
    configuration.

    Order 0: charge and bins of every OM from
    :func:`lighthit.direct_ring.direct_ring`, which needs OMs that are spheres
    of one radius and uniform time bins; other kernels are refused.

    Example
    -------
    The defaults are valid; a safety factor below one is refused, because the
    omitted charge would then exceed the predicted one by the factor
    :math:`1/s`.

    >>> JointMuonConfig().ge2_skip_safety
    3.0
    >>> JointMuonConfig(ge2_skip_safety=.5)
    Traceback (most recent call last):
    ...
    ValueError: ge2_skip_safety must be finite and >= 1
    """

    ge2_z_step_m: float = .25
    """Cell of the point source along the packet axis, m. Fixed by the
    convergence check of the cell steps: ``python scripts/shower_basis/probe_joint_ge2.py
    --energy 1000 --kinds shower --resolutions .25,.5,.1,inf .5,.5,.1,inf .25,.25,.1,inf
    --output <folder>`` (docs/muon-secondaries.md)."""

    ge2_tau_step_ns: float = .5
    """Cell of the retarded time :math:`\\tau = t - t_{ref} - \\xi_z/c`, ns. Same
    measurement as ``ge2_z_step_m``."""

    ge2_transverse_step_m: float = .1
    """Cell of the transverse coordinates of the point source, m. Same
    measurement as ``ge2_z_step_m``."""

    ge2_backend: str = 'joint'
    """Orders >=2 of the secondaries: ``'joint'`` (point sources of the
    packets) or ``'basis'`` (axial basis response)."""

    ge2_operator: str = 'blas'
    """Operator that applies the point sources: ``'blas'`` or ``'scalar'``."""

    prompt_radius_m: float = 400.
    """Radius around a packet inside which order 1 is solved, m. Fixed by
    ``python S --vary radius_m --values 50 100 200 400`` with
    ``S = scripts/muon_secondaries_settings.py`` (docs/muon-secondaries.md)."""

    primary_uid: int = 0
    """UID of the incoming muon, the primary of the event."""

    first_skip_epsilon: float = 1e-3
    """Fraction of the computed order 1 charge that weak packet-OM pairs may
    omit, under a certified bound: 1e-3 of a charge is below its Poisson error up
    to a million pe."""

    first_skip_seed_fraction: float = .5
    """Fraction of the summed bounds that the first pass must cover. Fixed by
    ``python S --vary skip_seed_fraction --values 0.1 0.3 0.5 0.7 0.9``
    (the certificate holds for any value; the time changes)."""

    first_fuse_bands: bool = True
    """Fuse the spectral bands in the grouped order 1 solve."""

    ge2_batch_points: int = 2000
    """Point count at which a queue of packet sources is applied in one call.
    ``0`` applies every packet alone. 500 and 8000 take the same time for muons of
    300 GeV and 1 TeV."""

    ge2_blas_precision: str = 'float32'
    """Precision of the BLAS apply, ``'float32'`` or ``'float64'``."""

    ge2_skip_epsilon: float = 1e-3
    """:math:`\\epsilon`, fraction of the predicted charge that the omitted
    packet-OM pairs of orders >=2 may carry. ``0`` omits nothing: it
    changes the bins of muons of 300 GeV and 1 TeV by 7.9e-5 of their Poisson error."""

    ge2_skip_safety: float = 3.
    """:math:`s \\ge 1`, factor applied to every omitted prediction. 1 and 6
    move the same bins by 1.1e-4 and 5.5e-5 of their Poisson error."""

    ge2_skip_near_factor: float = 3.
    """:math:`f \\ge 1`. A pair is a candidate only if the OM is at least
    :math:`f` packet radii from the centroid. 1 and 2 give the same light, 6 moves a bin by
    6.2e-5 of its Poisson error."""

    first_prompt: PromptConfig | None = None
    """Replaces the grouped solver settings of the secondary order 1."""

    first_source: str = 'packets'
    """Secondary order 1 per packet (``'packets'``: one grouped call per packet,
    weak packet-OM pairs omitted under ``first_skip_epsilon``) or ``'axial'``:
    shower and general packets whose family root reaches
    ``first_axial_family_GeV`` keep their own grouped call, all other
    secondary steps are cut along the muon into pieces of ``first_axial_m``,
    one grouped call per piece; no packet omission."""

    first_axial_m: float = 100.
    """Length of an axial piece in ``first_source='axial'``, m. Fixed by
    ``python S --vary first_axial_m --values 25 50 100 200``."""

    first_axial_family_GeV: float = 1.
    """Root energy from which a family keeps its own call in axial mode, GeV.
    Fixed by ``python S --vary first_axial_family_GeV --values 0.3 1 3 10``; the
    pencil memory of the 10 TeV muon is measured by
    ``scripts/route_speed/muon_split.py``."""

    first_halo_GeV: float = 0.
    """The soft packets and the showers with a root below this energy, GeV, shine
    in order 1 as one line along the muon, uniform in azimuth, with the light of
    their steps along it (:mod:`lighthit.muon.halo_line`);
    ``0`` computes every step. Only with ``first_source='axial'`` and not above
    ``first_axial_family_GeV``. Measured in docs/muon-secondaries.md, "The halo
    as a line"."""

    primary_cone_line: bool = False
    """Order 1 of the muon's own light outside its atlas from a luminous line
    (:mod:`lighthit.muon.cone_line`) for the pieces that
    :func:`lighthit.muon.cone_line.on_line` accepts; False integrates them ray by ray.
    Measured in docs/muon-primary-transport.md, "The cone as a line"."""

    ge2_fold: bool = False
    """Orders >=2 of elements whose :math:`\\beta` the prepared band fold
    represents within ``ge2_fold_tolerance`` are compiled in the fold's node
    bands and applied with the folded kernels (the shower route's fold)
    instead of every node."""

    ge2_fold_tolerance: float = 1e-2
    """Relative column residual of the band fold (``BandFold.residual``) up
    to which an element uses the fold. It exceeds this value only below
    :math:`\\beta = 0.76`."""

    packet_config: PacketConfig = field(default_factory=PacketConfig)
    """Scales of the ancestry partition."""

    def __post_init__(self) -> None:
        """Reject grids, budgets and combinations that the route does not support."""
        grid_lengths = [self.ge2_z_step_m, self.ge2_tau_step_ns,
                        self.ge2_transverse_step_m, self.prompt_radius_m]
        if not np.isfinite(grid_lengths).all() or min(grid_lengths) <= 0:
            raise ValueError('joint source grid lengths must be positive and finite')
        if self.ge2_backend not in ('joint', 'basis'):
            raise ValueError('ge2_backend must be joint or basis')
        if self.ge2_operator not in ('scalar', 'blas'):
            raise ValueError('ge2_operator must be scalar or blas')
        if not (np.isfinite(self.first_skip_epsilon) and 0 <= self.first_skip_epsilon < 1):
            raise ValueError('first_skip_epsilon must be finite and in [0, 1)')
        if not (np.isfinite(self.first_skip_seed_fraction) and 0 < self.first_skip_seed_fraction <= 1):
            raise ValueError('first_skip_seed_fraction must be in (0, 1]')
        if not (np.isfinite(self.ge2_skip_epsilon) and 0 <= self.ge2_skip_epsilon < 1):
            raise ValueError('ge2_skip_epsilon must be finite and in [0, 1)')
        if self.first_source not in ('packets', 'axial'):
            raise ValueError("first_source must be 'packets' or 'axial'")
        if not (np.isfinite(self.first_axial_m) and self.first_axial_m > 0):
            raise ValueError('first_axial_m must be finite and positive')
        if not self.first_axial_family_GeV > 0:
            raise ValueError('first_axial_family_GeV must be positive (inf: no shower packets)')
        if not 0 <= self.first_halo_GeV <= self.first_axial_family_GeV:
            raise ValueError('first_halo_GeV must lie between 0 and first_axial_family_GeV')
        if self.first_halo_GeV and self.first_source != 'axial':
            raise ValueError("first_halo_GeV requires first_source='axial'")
        batch_points_is_integer = (isinstance(self.ge2_batch_points, (int, np.integer))
                                   and not isinstance(self.ge2_batch_points, bool))
        if not batch_points_is_integer or self.ge2_batch_points < 0:
            raise ValueError('ge2_batch_points must be a nonnegative integer')
        if self.ge2_blas_precision not in ('float64', 'float32'):
            raise ValueError("ge2_blas_precision must be 'float64' or 'float32'")
        uses_blas_settings = bool(self.ge2_batch_points) or self.ge2_blas_precision != 'float64'
        if uses_blas_settings and (self.ge2_backend != 'joint' or self.ge2_operator != 'blas'):
            raise ValueError('ge2 batching/precision require ge2_backend=joint and ge2_operator=blas')
        if self.ge2_skip_epsilon and self.ge2_backend != 'joint':
            raise ValueError('ge2_skip_epsilon requires ge2_backend=joint')
        if not (np.isfinite(self.ge2_skip_safety) and self.ge2_skip_safety >= 1):
            raise ValueError('ge2_skip_safety must be finite and >= 1')
        if not (np.isfinite(self.ge2_skip_near_factor) and self.ge2_skip_near_factor >= 1):
            raise ValueError('ge2_skip_near_factor must be finite and >= 1')
        if not (np.isfinite(self.ge2_fold_tolerance) and self.ge2_fold_tolerance > 0):
            raise ValueError('ge2_fold_tolerance must be finite and positive')


# ----------------------------------------------------------------------------
# Plumbing shared by the physics steps: CPU timers of the packet rows.
# Conditions of the physics follow: the Cherenkov threshold and omega = 0.


@contextmanager
def _cpu_timer(row: dict, key: str) -> Iterator[None]:
    """Add the CPU seconds spent in the ``with`` block to ``row[key]``."""
    started = process_time()
    try:
        yield
    finally:
        row[key] += process_time() - started


def _above_cherenkov_threshold(beta: np.ndarray, phase_index: np.ndarray | float) -> np.ndarray:
    r"""Which elements radiate: :math:`\beta n > 1`.

    Example
    -------
    A step at :math:`\beta = 0.8` radiates in water (:math:`n = 1.35`,
    :math:`\beta n = 1.08`) and not at :math:`n = 1.2` (:math:`\beta n = 0.96`).

    >>> _above_cherenkov_threshold(np.array([.8]), 1.35)
    array([ True])
    >>> _above_cherenkov_threshold(np.array([.8]), 1.2)
    array([False])
    """
    return np.asarray(beta) * np.asarray(phase_index) > 1


def _require_zero_frequency(kernel: TransportKernel) -> None:
    r"""Refuse a frequency grid whose first node is not zero.

    The all-time charge of orders :math:`\ge 2` is read as
    :math:`Q_{\ge 2,d} = S_d(\omega = 0)`, the first row of the spectrum.

    Example
    -------
    >>> from types import SimpleNamespace
    >>> grid = SimpleNamespace(config=SimpleNamespace(omega_per_ns=np.array([0., .1])))
    >>> _require_zero_frequency(grid)
    >>> _require_zero_frequency(SimpleNamespace(config=SimpleNamespace(omega_per_ns=np.array([.1, .2]))))
    Traceback (most recent call last):
    ...
    ValueError: omega_per_ns[0] must be 0: Q_{>=2} = S(omega = 0)
    """
    if kernel.config.omega_per_ns[0] != 0:
        raise ValueError('omega_per_ns[0] must be 0: Q_{>=2} = S(omega = 0)')


# ----------------------------------------------------------------------------
# The prepared band fold of the secondary point kernels.


@dataclass(frozen=True)
class SecondaryFold:
    """Prepared folded bundle and its band fold, or the reason it cannot be used.

    Attributes
    ----------
    bundle : dict or None
        Folded kernel bundle; ``None`` when the fold cannot be used.
    fold : BandFold or None
        The band fold; ``None`` exactly when ``bundle`` is ``None``.
    reason : str or None
        Why the fold cannot be used; ``None`` when it can.
    """

    bundle: dict | None = None
    fold: BandFold | None = None
    reason: str | None = None


_FOLD_CACHE: dict = {}
"""The last fold check: ``{(directory, id(kernel)): (kernel, SecondaryFold)}``.

The entry keeps ``kernel`` alive, so ``id(kernel)`` cannot be reused by
another kernel while the entry exists.
"""


def _check_prepared_fold(kernel: TransportKernel, prepared: dict, bundle: dict) -> SecondaryFold:
    """Compare a loaded fold with the receiver boundary, grids and medium."""
    from ..band_fold import BandFold

    bands = [int(b) for b in prepared['band_fold']['bands']]
    if not kernel.bundle_matches(prepared):
        return SecondaryFold(reason='folded for another receiver boundary')
    if (prepared['omega'].shape != bundle['omega'].shape
            or not np.allclose(prepared['omega'], bundle['omega'], rtol=0, atol=FOLD_OMEGA_ATOL_PER_NS)
            or int(prepared['degree']) != int(bundle['degree'])
            or int(prepared.get('subdivide', 1)) != 1):
        return SecondaryFold(reason='folded for other frequencies, degree or subdivision')
    if max(bands) >= len(kernel.wavelength.wavelength_nm):
        return SecondaryFold(reason='folded for other wavelength nodes')
    fold = BandFold.of(kernel, rank=len(bands), bands=bands)
    if not np.isclose(fold.metadata()['worst_residual_design'],
                      prepared['band_fold']['worst_residual_design'], rtol=FOLD_RESIDUAL_RTOL, atol=0):
        return SecondaryFold(reason='folded for another medium or detector')
    return SecondaryFold(bundle=prepared, fold=fold)


def secondary_fold(kernel: TransportKernel, directory: str | Path | None, bundle: dict) -> SecondaryFold:
    """Find a prepared fold matching the secondary point kernels.

    The fold is accepted when it was prepared for this receiver boundary, the
    frequencies, angular degree and subdivision of ``bundle``, the wavelength
    nodes of the kernel, and a medium and detector with the same design
    residual. The result of the last check is cached.

    Parameters
    ----------
    kernel : TransportKernel
        Receiver boundary, medium, detector and wavelength nodes.
    directory : str or Path or None
        Prepared band fold, when available.
    bundle : dict
        Full-band kernels defining frequency, angular degree and subdivision.

    Returns
    -------
    SecondaryFold
        Folded kernel bundle and BandFold, or a missing bundle and reason.

    Example
    -------
    Without a prepared directory there is no fold, and the reason says so.

    >>> result = secondary_fold(None, None, {})
    >>> result.bundle is None and result.fold is None
    True
    >>> result.reason
    'no prepared band fold'
    """
    from ..band_fold import load_folded

    if directory is None:
        return SecondaryFold(reason='no prepared band fold')
    key = (str(directory), id(kernel))
    if key in _FOLD_CACHE:
        return _FOLD_CACHE[key][1]
    result = _check_prepared_fold(kernel, load_folded(directory), bundle)
    _FOLD_CACHE.clear()
    _FOLD_CACHE[key] = (kernel, result)
    return result


@dataclass(frozen=True)
class SecondaryLight:
    """Secondary charges (pe), relative time bins (pe) and absolute spectrum (pe).

    Attributes
    ----------
    first_charge_pe : (D,) array
        Order 1 charge of the D selected OMs.
    first_bins_pe : (D, B) array
        Order 1 charge in the B relative time bins.
    ge2_charge_pe : (D,) array
        Order :math:`\\ge 2` charge, :math:`S_d(\\omega = 0)`.
    ge2_bins_pe : (D, B) array
        Order :math:`\\ge 2` charge in the relative time bins.
    metadata : dict
        Timers, packet rows and omission records.
    spectrum_ge2_pe : (F, D) array
        Absolute-time spectrum of orders :math:`\\ge 2`.
    """

    first_charge_pe: np.ndarray
    first_bins_pe: np.ndarray
    ge2_charge_pe: np.ndarray
    ge2_bins_pe: np.ndarray
    metadata: dict
    spectrum_ge2_pe: np.ndarray


@dataclass(frozen=True)
class _SecondaryOptics:
    """Optical inputs and the selected OM geometry for all secondary packets.

    Attributes
    ----------
    ids : (D,) int array
        Detector indices of the selected OMs.
    origins_ns : (D,) array
        Time origin :math:`t_d` of each OM, ns.
    positions_m, looks : (D, 3) arrays
        OM positions, m, and directions from which the OM accepts light.
    alpha : array
        Coefficients of the angular acceptance of the OM.
    wavelength_nm, phase_index : (W,) arrays
        Wavelength nodes and the phase index :math:`n` there.
    scale : (W, D) array
        :math:`W_{bd}`: quadrature weight times spectral efficiency times area.
    bundle : dict
        Full-band point kernels (frequencies, angular degree, coefficients).
    """

    ids: np.ndarray
    origins_ns: np.ndarray
    positions_m: np.ndarray
    looks: np.ndarray
    alpha: np.ndarray
    wavelength_nm: np.ndarray
    phase_index: np.ndarray
    scale: np.ndarray
    bundle: dict


class _PointItem(NamedTuple):
    """One packet's compiled point source and the OMs it is applied to.

    The order of the fields is the order that ``apply_point_spectral_blas_multi``
    reads its ``items`` in.

    Attributes
    ----------
    frame : AxisFrame
        Axis frame of the packet.
    points_m : (P, 3) array
        Cell centroids, m.
    angular : array
        Angular coefficients of the cells, shape (B, P, L).
    times_ns : (P,) array
        Emission times of the cells, ns.
    receivers : (R,) int array
        Indices (into the selected OMs) of the OMs that receive this packet.
    """

    frame: AxisFrame
    points_m: np.ndarray
    angular: np.ndarray
    times_ns: np.ndarray
    receivers: np.ndarray


@dataclass
class _PointBatch:
    """A queue of packet sources that share a spectral operator.

    Attributes
    ----------
    bundle : dict
        Point kernels of the operator (full band or folded).
    scale : array
        :math:`W_{bd}` of the bands of the operator.
    bands : str
        ``'full'`` or ``'folded'``; recorded in progress messages.
    progress : callable or None
        Receives stage names and work counts.
    items : list of _PointItem
        Queued sources, applied together at the next flush.
    packets : list of int
        Packet numbers of the queued sources (kept only with ``progress``).
    points : int
        Points in the queue.
    applied_points : int
        Points applied since the start.
    apply_cpu_s : float
        CPU seconds spent in the flushes.
    """

    bundle: dict
    scale: np.ndarray
    bands: str
    progress: Callable | None = None
    items: list[_PointItem] = field(default_factory=list)
    packets: list[int] = field(default_factory=list)
    points: int = 0
    applied_points: int = 0
    apply_cpu_s: float = 0.


@dataclass(frozen=True)
class _FoldedBatch:
    """The queue of the folded node bands, or the reason there is none.

    Attributes
    ----------
    batch : _PointBatch or None
        Queue of the folded sources; ``None`` without a usable fold.
    fold : BandFold or None
        The prepared band fold.
    reason : str or None
        Why the fold is not used.
    """

    batch: _PointBatch | None = None
    fold: BandFold | None = None
    reason: str | None = None


@dataclass(frozen=True)
class _SkipPlan:
    """Which packet-OM pairs of orders >=2 stay in the calculation.

    Attributes
    ----------
    keep : dict of int to (D,) bool array
        For each predicted packet number, ``True`` for the OMs kept. A packet
        that is not listed is kept at every OM.
    metadata : dict or None
        Budget record; ``None`` when nothing is omitted.
    """

    keep: dict[int, np.ndarray] = field(default_factory=dict)
    metadata: dict | None = None


@dataclass
class _MultipleScattering:
    """Orders >=2 of all secondary packets.

    Attributes
    ----------
    spectrum_pe : (F, D) complex array
        Absolute-time spectrum :math:`S_d(\\omega)`.
    packets : list of dict
        One metadata row per secondary packet.
    batch : _PointBatch
        The full-band queue, with its CPU timer.
    """

    spectrum_pe: np.ndarray
    packets: list[dict]
    batch: _PointBatch


# ----------------------------------------------------------------------------
# Secondary light on the selected OMs (steps 3 to 5).


def secondary_joint_transport(
    kernel: TransportKernel, source: SpectralLightElements, ancestry: dict,
    receiver_indices: ArrayLike, *, time_origin_ns: ArrayLike, ge2_store: Ge2KernelStore,
    config: JointMuonConfig | None = None, progress: Callable | None = None,
    ge2_fold_directory: str | Path | None = None,
) -> SecondaryLight:
    r"""Transport every secondary family and read it on the OM clocks.

    Order 1 uses the grouped first-entry solver. With ``first_source='packets'``
    it runs once per packet, with weak packet-OM pairs omitted under the
    certified ``first_skip_epsilon`` bound. In axial mode, shower and general
    packets whose root energy reaches ``first_axial_family_GeV``
    keep their own solve. All other secondary steps are grouped into pieces
    of length ``first_axial_m`` by midpoint along the muon axis, with no
    weak-pair omission. Each group uses its own support sphere for the prompt
    radius cut. Orders :math:`\ge 2` use the original packets in either mode
    and retain the supplied finite angular and frequency grid and radial window.
    The all-time charge of orders :math:`\ge 2` is :math:`Q_{\ge 2,d} =
    S_d(\omega = 0)`, the first row of the spectrum.

    Parameters
    ----------
    kernel : TransportKernel
        Medium, detector and readout.
    source : SpectralLightElements
        All event steps, including the primary that defines the axial frame.
    ancestry : dict
        Family roots and per-element family identifiers.
    receiver_indices, time_origin_ns : (D,) arrays
        Selected detector indices and their time zeros, ns. The caller
        selects the OMs independently and labels any uncomputed OMs.
    ge2_store : Ge2KernelStore
        Point response for orders :math:`\ge 2`.
    config : JointMuonConfig, optional
        Defaults to per-packet order 1 and joint harmonic sources.
    progress : callable, optional
        Receives stage names and work counts.
    ge2_fold_directory : str or Path, optional
        Directory of the prepared band fold.

    Returns
    -------
    SecondaryLight
        Order 1 and :math:`\ge 2` charge (D,), bins (D, B), metadata and the
        absolute-time :math:`\ge 2` spectrum (F, D).

    Example
    -------
    A primary-only event has zero secondary charge, even on selected OMs.

    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> from types import SimpleNamespace
    >>> event, ancestry = example_muon_event()
    >>> primary = event.uid == 1
    >>> ancestry = dict(ancestry, element_family=ancestry['element_family'][primary])
    >>> kernel = example_kernel([[3., 0., 0.]])
    >>> kernel.config = replace(kernel.config, omega_per_ns=np.array([0., .1]))
    >>> store = SimpleNamespace(bundle=lambda kernel, indices: {})
    >>> result = secondary_joint_transport(
    ...     kernel=kernel, source=event.subset(primary), ancestry=ancestry,
    ...     receiver_indices=[0], time_origin_ns=[0.], ge2_store=store,
    ...     config=JointMuonConfig(primary_uid=1, ge2_skip_epsilon=0.))
    >>> result.ge2_charge_pe.tolist()
    [0.0]
    """
    from .muon_packets import partition_muon

    config = config or JointMuonConfig()
    _require_zero_frequency(kernel)
    optics = _secondary_optics(kernel, receiver_indices, time_origin_ns, ge2_store=ge2_store)
    folded = _folded_batch(kernel, optics, config, directory=ge2_fold_directory, progress=progress)
    packets = partition_muon(source, ancestry, primary_uid=config.primary_uid, config=config.packet_config)
    cpu, wall = process_time(), perf_counter()

    # 3. Order 1 in physical time on the selected OM clocks.
    first = _secondary_order1(kernel, source, packets, optics=optics, config=config, progress=progress)

    # 4. Orders >=2 from the ancestry packets, with a budget on predicted charge.
    skip = _ge2_skip_plan(kernel, source, packets, optics=optics, ge2_store=ge2_store, config=config)
    multiple = _secondary_ge2(kernel, source, packets, optics=optics, folded=folded, skip=skip,
                              first_metadata=first.metadata, config=config, progress=progress)

    # 5a. OM clock: read the bins on the same clocks as order 1; Q_{>=2} = S(omega = 0).
    bins_pe = _ge2_bins(kernel, multiple.spectrum_pe, optics.origins_ns)
    metadata = _secondary_metadata(first.metadata, multiple, folded, skip=skip,
                                   config=config, cpu=cpu, wall=wall)
    return SecondaryLight(first_charge_pe=first.charge_pe, first_bins_pe=first.bins_pe,
                          ge2_charge_pe=multiple.spectrum_pe[0].real, ge2_bins_pe=bins_pe,
                          metadata=metadata, spectrum_ge2_pe=multiple.spectrum_pe)


def _secondary_optics(kernel: TransportKernel, receiver_indices: ArrayLike, time_origin_ns: ArrayLike,
                      *, ge2_store: Ge2KernelStore) -> _SecondaryOptics:
    """Select OM positions, directions and spectral collection weights."""
    ids = np.asarray(receiver_indices, np.int64)
    origins_ns = np.asarray(time_origin_ns, float)
    if ids.ndim != 1 or origins_ns.shape != ids.shape or not np.isfinite(origins_ns).all():
        raise ValueError('one finite local time origin per selected receiver required')
    positions_m = np.ascontiguousarray(kernel.detector.positions_m[ids])
    # The OM accepts light that travels against its orientation, so the
    # direction it looks along is the negated orientation.
    looks = np.ascontiguousarray(-kernel.detector.orientations[ids])
    area_m2 = np.asarray(kernel.detector.effective_area_m2)[ids]
    # alpha: coefficients of the angular acceptance of the OM (receiver.py).
    alpha = np.ascontiguousarray(kernel.acceptance()['alpha'], float)
    wave = kernel.wavelength
    sample = kernel.medium.sample(wave.wavelength_nm)
    bundle = ge2_store.bundle(kernel, np.arange(len(kernel.config.omega_per_ns)))
    # W_{bd} = quadrature weight times spectral efficiency times area.
    scale = (wave.weight_nm[:, None]
             * np.asarray(kernel.detector.spectral_weight(wave.wavelength_nm))[:, None] * area_m2[None, :])
    return _SecondaryOptics(ids=ids, origins_ns=origins_ns, positions_m=positions_m, looks=looks,
                            alpha=alpha, wavelength_nm=wave.wavelength_nm,
                            phase_index=sample['phase_index'], scale=scale, bundle=bundle)


def _folded_batch(kernel: TransportKernel, optics: _SecondaryOptics, config: JointMuonConfig,
                  *, directory: str | Path | None, progress: Callable | None) -> _FoldedBatch:
    """Prepare the separate queue of node-band sources if the fold fits."""
    if not (config.ge2_fold and config.ge2_backend == 'joint' and config.ge2_batch_points):
        return _FoldedBatch()
    prepared = secondary_fold(kernel, directory, optics.bundle)
    if prepared.bundle is None:
        return _FoldedBatch(reason=prepared.reason)
    coefficients = np.asarray(prepared.bundle['coefficients'])
    if config.ge2_blas_precision == 'float32' and coefficients.dtype != np.complex64:
        return _FoldedBatch(reason='folded coefficients are not complex64')
    scale = np.ascontiguousarray(optics.scale[list(prepared.fold.bands)])
    batch = _PointBatch(bundle=prepared.bundle, scale=scale, bands='folded', progress=progress)
    return _FoldedBatch(batch=batch, fold=prepared.fold)


def _secondary_order1(kernel: TransportKernel, source: SpectralLightElements, packets: list[SourcePacket],
                      *, optics: _SecondaryOptics, config: JointMuonConfig, progress: Callable | None) -> SecondaryFirst:
    """Solve order 1 on the ancestry packets or axial groups (step 3)."""
    from .halo_line import halo_steps
    from .muon_packets import axial_packets
    from .secondary_first import evaluate_secondary_first

    axial = config.first_source == 'axial'
    if axial:
        halo = halo_steps(packets, config.first_halo_GeV)
        packets = axial_packets(source, packets, primary_uid=config.primary_uid, length_m=config.first_axial_m,
                                family_GeV=config.first_axial_family_GeV, left_out=halo)
    first = evaluate_secondary_first(
        kernel=kernel, full_source=source, packets=packets, receiver_indices=optics.ids,
        time_origin_ns=optics.origins_ns, radius_m=config.prompt_radius_m, progress=progress,
        skip_epsilon=0. if axial else config.first_skip_epsilon,
        skip_seed_fraction=config.first_skip_seed_fraction, fuse_bands=config.first_fuse_bands,
        config=config.first_prompt)
    if axial and len(halo):
        first = _add_halo_line(first, kernel, source, halo, optics=optics, config=config)
    first.metadata['first_source'] = config.first_source
    return first


def _add_halo_line(first: SecondaryFirst, kernel: TransportKernel, source: SpectralLightElements, halo: np.ndarray,
                   *, optics: _SecondaryOptics, config: JointMuonConfig) -> SecondaryFirst:
    """Add order 1 of the soft electromagnetic families, taken as one line along the muon."""
    from .halo_line import compile_halo_line, line_order1
    from .line_light import LineOptics
    from .secondary_first import secondary_receivers

    cpu, wall = process_time(), perf_counter()
    line_optics = LineOptics.of(kernel)
    line = compile_halo_line(source, halo, primary_uid=config.primary_uid, tables=line_optics.tables)
    if line is None:
        return first
    light = line_order1(line, secondary_receivers(kernel, optics.ids, optics.origins_ns), line_optics,
                        reach_m=config.prompt_radius_m)
    first.metadata['halo_line'] = dict(
        energy_GeV=config.first_halo_GeV, elements=len(halo), charge_pe=float(light.charge_pe.sum()),
        cpu_s=process_time() - cpu, wall_s=perf_counter() - wall)
    return first._replace(charge_pe=first.charge_pe + light.charge_pe, bins_pe=first.bins_pe + light.bins_pe)


def _secondary_ge2(kernel: TransportKernel, source: SpectralLightElements, packets: list[SourcePacket],
                   *, optics: _SecondaryOptics, folded: _FoldedBatch, skip: _SkipPlan,
                   first_metadata: dict, config: JointMuonConfig,
                   progress: Callable | None) -> _MultipleScattering:
    """Sum the secondary point responses in packet and queue-flush order (step 4)."""
    from .muon_packets import support_sphere

    spectrum_pe = np.zeros((len(kernel.config.omega_per_ns), len(optics.ids)), complex)
    full = _PointBatch(bundle=optics.bundle, scale=optics.scale, bands='full', progress=progress)
    residual = _fold_residual(folded.fold)
    first_rows = ({row['packet']: row for row in first_metadata['packets']}
                  if config.first_source == 'packets' else {})
    rows = []
    for number, packet in enumerate(packets):
        if packet.kind == 'primary':
            continue
        part = packet.source(source)
        distance_m = support_sphere(part).distance_m(optics.positions_m)
        row = _packet_metadata(number, packet, part, distance_m=distance_m,
                               first=first_rows.get(number), config=config)
        target = _packet_receivers(kernel, distance_m, skip.keep.get(number), row=row)
        if len(target):
            part = _queue_folded_elements(kernel, part, target, optics=optics, folded=folded,
                                    residual=residual, spectrum_pe=spectrum_pe, row=row, config=config)
            _full_band_points(kernel, part, target, optics=optics, batch=full, spectrum_pe=spectrum_pe,
                              row=row, config=config)
        rows.append(row)
        if progress:
            progress('secondary packet', row)

    # The final full-band sum precedes the final folded sum.
    _flush_points(full, spectrum_pe, optics, kernel=kernel, config=config)
    if folded.batch is not None:
        _flush_points(folded.batch, spectrum_pe, optics, kernel=kernel, config=config)
    return _MultipleScattering(spectrum_pe, rows, full)


def _packet_metadata(number: int, packet: SourcePacket, part: SpectralLightElements, *,
                     distance_m: np.ndarray, first: dict | None, config: JointMuonConfig) -> dict:
    """Start the metadata row of a packet: counts, and CPU timers filled later."""
    row = dict(packet=number, kind=packet.kind, family_uid=packet.family_uid, elements=len(part),
               prompt_receivers=len(np.flatnonzero(distance_m <= config.prompt_radius_m)),
               first_compile_cpu_s=0., first_apply_cpu_s=0., ge2_compile_cpu_s=0., ge2_apply_cpu_s=0.,
               first_clock_rows=0, ge2_rows=0)
    if first is not None:
        for key in ('first_compile_cpu_s', 'first_apply_cpu_s'):
            row[key] = first[key]
    return row


def _packet_receivers(kernel: TransportKernel, distance_m: np.ndarray, keep: np.ndarray | None,
                      *, row: dict) -> np.ndarray:
    """OMs within the outer radial window and kept by the skip plan."""
    target = np.flatnonzero(distance_m <= kernel.config.radial_range_m[1])
    if keep is not None:
        row['ge2_skipped_receivers'] = int(np.count_nonzero(~keep[target]))
        target = target[keep[target]]
    return target


@dataclass(frozen=True)
class _FoldResidual:
    """Residual of the band fold as a function of velocity.

    Attributes
    ----------
    beta : (K,) array
        Velocities, ascending.
    residual : (K,) array
        Relative column residual of the fold at those velocities.
    """

    beta: np.ndarray
    residual: np.ndarray


def _fold_residual(fold: BandFold | None) -> _FoldResidual | None:
    """Residual of the prepared band fold ordered by velocity for interpolation."""
    if fold is None:
        return None
    order = np.argsort(fold.residual_beta)
    return _FoldResidual(fold.residual_beta[order], fold.residual[order])


def _queue_folded_elements(kernel: TransportKernel, part: SpectralLightElements, target: np.ndarray,
                     *, optics: _SecondaryOptics, folded: _FoldedBatch, residual: _FoldResidual | None,
                     spectrum_pe: np.ndarray, row: dict,
                     config: JointMuonConfig) -> SpectralLightElements | None:
    """Queue the elements that the band fold represents; return those that need every band.

    Three cases: no element can use the fold (no fold prepared, no radiating
    element, none within ``ge2_fold_tolerance``, or the payload limit) and the
    whole packet is returned; every element is folded and ``None`` is returned;
    part of the packet is folded and the rest is returned.
    """
    n_max = optics.phase_index.max()
    if residual is None or not np.any(_above_cherenkov_threshold(part.beta, n_max)):
        return part
    fold_fits = np.interp(part.beta, residual.beta, residual.residual) <= config.ge2_fold_tolerance
    if not np.any(fold_fits):
        return part
    with _cpu_timer(row, 'ge2_compile_cpu_s'):
        frame = _packet_frame(part, optics)
        foldable_part = part if fold_fits.all() else part.subset(fold_fits)
        joint = _packet_points(kernel, foldable_part, optics, frame=frame, config=config, bands=list(folded.fold.bands))
    if joint is None:
        return part
    row['ge2_folded_elements'] = int(fold_fits.sum())
    _queue_points(folded.batch, frame, joint, packet=row['packet'], target=target, spectrum_pe=spectrum_pe,
                  optics=optics, kernel=kernel, config=config)
    return None if fold_fits.all() else part.subset(~fold_fits)


def _packet_frame(part: SpectralLightElements, optics: _SecondaryOptics) -> AxisFrame:
    """Packet axis evaluated from its light at the highest phase index."""
    from ..axial_source import AxisFrame

    return AxisFrame.of(part.field(0, phase_index=float(optics.phase_index.max())))


def _packet_points(kernel: TransportKernel, part: SpectralLightElements, optics: _SecondaryOptics,
                   *, frame: AxisFrame, config: JointMuonConfig,
                   bands: list[int] | None = None) -> JointSource | None:
    """Compile the joint point source of a packet; return None above ``max_payload_bytes``.

    The caller then uses the axial basis for that packet (:func:`_full_band_points`)
    or keeps its pairs unpredicted (:func:`_centroid_sources`).

    ``mu_step = inf`` makes one direction cell: the angular distribution of the
    source is carried by its harmonic coefficients up to ``degree``.
    """
    from .joint_source import compile_joint_source

    wavelength_nm, phase_index = optics.wavelength_nm, optics.phase_index
    if bands is not None:
        wavelength_nm = np.asarray(wavelength_nm)[bands]
        phase_index = np.asarray(phase_index)[bands]
    try:
        return compile_joint_source(
            source=part, wavelength_nm=wavelength_nm, phase_index=phase_index, z_step_m=config.ge2_z_step_m,
            mu_step=np.inf, tau_step_ns=config.ge2_tau_step_ns, transverse_step_m=config.ge2_transverse_step_m,
            degree=int(optics.bundle['degree']), azimuthal_degree=kernel.config.azimuthal_degree, frame=frame)
    except ValueError as error:
        if 'max_payload_bytes' not in str(error):
            raise
        return None


def _queue_points(batch: _PointBatch, frame: AxisFrame, joint: JointSource, *, packet: int,
                  target: np.ndarray, spectrum_pe: np.ndarray, optics: _SecondaryOptics,
                  kernel: TransportKernel, config: JointMuonConfig) -> None:
    """Keep each packet's frame and receiver pairs in the shared apply call."""
    batch.items.append(_PointItem(
        frame=frame, points_m=joint.points_m, angular=joint.angular, times_ns=joint.times_ns,
        receivers=target))
    if batch.progress is not None:
        batch.packets.append(packet)
    batch.points += len(joint.times_ns)
    if batch.points >= config.ge2_batch_points:
        _flush_points(batch, spectrum_pe, optics, kernel=kernel, config=config)


def _flush_points(batch: _PointBatch, spectrum_pe: np.ndarray, optics: _SecondaryOptics,
                  *, kernel: TransportKernel, config: JointMuonConfig) -> None:
    """Add one queue's point responses to the absolute-time spectrum."""
    from .point_ge2_blas import apply_point_spectral_blas_multi

    if not batch.items:
        return
    started = process_time()
    spectrum_pe[:] += apply_point_spectral_blas_multi(
        bundle=batch.bundle, items=batch.items, receivers_m=optics.positions_m, looks=optics.looks,
        alpha=optics.alpha, out_scale=batch.scale, azimuthal_degree=kernel.config.azimuthal_degree,
        radial_window_m=kernel.config.radial_range_m, precision=config.ge2_blas_precision)
    batch.apply_cpu_s += process_time() - started
    batch.applied_points += batch.points
    if batch.progress is not None:
        batch.progress('secondary multiple-scattering batch',
                       dict(bands=batch.bands, packets=tuple(batch.packets), points=batch.points))
    batch.items.clear()
    batch.packets.clear()
    batch.points = 0


def _full_band_points(kernel: TransportKernel, part: SpectralLightElements | None, target: np.ndarray,
                      *, optics: _SecondaryOptics, batch: _PointBatch, spectrum_pe: np.ndarray,
                      row: dict, config: JointMuonConfig) -> None:
    """Add the full-band point response or use the axial basis fallback."""
    if part is None or not np.any(_above_cherenkov_threshold(part.beta, optics.phase_index.max())):
        return
    joint = None
    with _cpu_timer(row, 'ge2_compile_cpu_s'):
        frame = _packet_frame(part, optics)
        if config.ge2_backend != 'basis':
            joint = _packet_points(kernel, part, optics, frame=frame, config=config)
            if joint is None:
                row['ge2_fallback'] = 'axial basis: the point source exceeds max_payload_bytes'
    if joint is None:
        _axial_band_response(kernel, part, target, optics=optics, frame=frame, spectrum_pe=spectrum_pe,
                             row=row, config=config)
        return
    row['ge2_rows'] = len(joint.times_ns)
    if config.ge2_batch_points:
        _queue_points(batch, frame, joint, packet=row['packet'], target=target, spectrum_pe=spectrum_pe,
                      optics=optics, kernel=kernel, config=config)
    else:
        _apply_packet_points(kernel, joint, target, optics=optics, frame=frame, spectrum_pe=spectrum_pe,
                             row=row, config=config)


def _apply_packet_points(kernel: TransportKernel, joint: JointSource, target: np.ndarray,
                         *, optics: _SecondaryOptics, frame: AxisFrame, spectrum_pe: np.ndarray,
                         row: dict, config: JointMuonConfig) -> None:
    """Apply a single full-band point response to the requested OMs."""
    from .point_ge2 import apply_point_spectral

    with _cpu_timer(row, 'ge2_apply_cpu_s'):
        spectrum_pe[:, target] += apply_point_spectral(
            bundle=optics.bundle, frame=frame, points_m=joint.points_m, angular=joint.angular,
            times_ns=joint.times_ns, receivers_m=optics.positions_m[target], looks=optics.looks[target],
            alpha=optics.alpha, out_scale=optics.scale[:, target],
            azimuthal_degree=kernel.config.azimuthal_degree, radial_window_m=kernel.config.radial_range_m,
            backend=config.ge2_operator, blas_precision=config.ge2_blas_precision)


def _band_photon_field(part: SpectralLightElements, n_phase: float,
                       wavelength_nm: float) -> LightElements:
    r"""Photons per nm of the radiating elements of one band, as one field.

    Frank-Tamm gives :math:`d^2N/(dx\,d\lambda) \propto (1 - 1/(\beta^2 n^2))/\lambda^2`.
    An element stores it as :math:`c_0 + c_2/n^2` with :math:`c_0 \ge 0` and
    :math:`c_2 = -c_0\langle\beta^{-2}\rangle \le 0` (``coefficient0``,
    ``coefficient2``). Field 0 holds :math:`c_0` photons and field 2 holds
    :math:`-c_2`, so the photons of the band are

    .. math:: N = (c_0 - (-c_2)/n^2)/\lambda^2,

    in the cone geometry of field 0 at the phase index :math:`n` of the band.
    Elements with :math:`\beta n \le 1` do not radiate and are dropped.

    Limits: at :math:`\beta = 1` the photons are
    :math:`c_0(1 - 1/n^2)/\lambda^2`; as :math:`\beta n \to 1` from above,
    :math:`-c_2 = c_0/\beta^2 \to c_0 n^2` and :math:`N \to 0`.

    Example
    -------
    The first step of the example event has :math:`\beta = 1`. At
    :math:`n = 1.35` and :math:`\lambda = 400` nm its photons are
    :math:`c_0 (1 - 1/1.35^2)/400^2`.

    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> event, _ = example_muon_event()
    >>> field = _band_photon_field(event.subset(np.arange(len(event)) == 0), 1.35, 400.)
    >>> expected = event.coefficient0[0] * (1 - 1 / 1.35**2) / 400.**2
    >>> bool(np.isclose(field.photons[0], expected, rtol=1e-12))
    True
    """
    radiates = _above_cherenkov_threshold(part.beta, n_phase)
    subset = part if radiates.all() else part.subset(radiates)
    field_c0 = subset.field(0, phase_index=float(n_phase))
    field_minus_c2 = subset.field(2, phase_index=float(n_phase))
    photons = (field_c0.photons - field_minus_c2.photons / n_phase**2) / wavelength_nm**2
    return replace(field_c0, photons=np.ascontiguousarray(photons))


def _axial_band_response(kernel: TransportKernel, part: SpectralLightElements, target: np.ndarray,
                         *, optics: _SecondaryOptics, frame: AxisFrame, spectrum_pe: np.ndarray,
                         row: dict, config: JointMuonConfig) -> None:
    r"""Sum the axial basis band by band, with :math:`N_b = (c_0 - (-c_2)/n_b^2)/\lambda_b^2` photons.

    For every wavelength node :math:`b` the radiating elements give one field of
    photons (:func:`_band_photon_field`: Frank-Tamm per band). The field is
    compiled into axial slices and applied with the response of that band
    alone, weighted by :math:`W_{bd}`. The second field of the response call
    carries weight 0: the :math:`-c_2` term is already inside the photons of
    the first.

    Adds to ``spectrum_pe[:, target]``.
    """
    from ..axial_slices import compile_axial_slices
    from ..basis_response import response_two_fields

    geometry = part.field(0, phase_index=float(optics.phase_index.max()))
    bundle = optics.bundle
    for b, (wavelength_nm, n_phase) in enumerate(zip(optics.wavelength_nm, optics.phase_index)):
        if not _above_cherenkov_threshold(part.beta, n_phase).any():
            continue
        band_field = _band_photon_field(part, n_phase, wavelength_nm)
        with _cpu_timer(row, 'ge2_compile_cpu_s'):
            compiled = compile_axial_slices(
                fields=band_field, degree=int(bundle['degree']), omega_per_ns=kernel.config.omega_per_ns,
                azimuthal_degree=kernel.config.azimuthal_degree, cell_m=config.ge2_z_step_m,
                time_step_ns=AXIAL_BASIS_TIME_STEP_NS, time_deposit='cubic', frame=frame,
                geometry_reference=geometry, stencil_center='centroid', stencil_threshold_m=0.0,
                axial_clock_ns_per_m=1 / C_VACUUM_M_PER_NS)
        with _cpu_timer(row, 'ge2_apply_cpu_s'):
            band = dict(bundle, coefficients=bundle['coefficients'][b:b + 1],
                        absorption=bundle['absorption'][b:b + 1], speed=bundle['speed'][b:b + 1])
            spectrum_pe[:, target] += response_two_fields(
                bundle=band, first_source=compiled, second_source=compiled,
                receivers_m=optics.positions_m[target], look_directions=optics.looks[target],
                alpha=optics.alpha, first_scale=np.ones(1), second_scale=np.zeros(1),
                out_scale=optics.scale[b:b + 1, target], radial_window_m=kernel.config.radial_range_m)


def _ge2_bins(kernel: TransportKernel, spectrum_pe: np.ndarray, origins_ns: np.ndarray) -> np.ndarray:
    r"""Invert the spectrum shifted by :math:`e^{-i\omega t_d}` into relative bins.

    The shifted spectrum :math:`S_d(\omega)e^{-i\omega t_d}` is the spectrum on
    the clock of OM :math:`d`. When the readout frequencies differ from the
    frequencies of the RTE tables, it is resampled onto them by a cubic spline
    in :math:`\omega`; then ``readout.inverse_bins`` returns the charge in the
    relative time bins.
    """
    from scipy.interpolate import CubicSpline

    from ..readout import inverse_bins

    edges_ns = np.asarray(kernel.config.relative_time_edges_ns)
    omega_per_ns = kernel.config.omega_per_ns
    readout = kernel.config.readout_omega_per_ns
    readout_omega_per_ns = omega_per_ns if readout is None else np.asarray(readout)
    relative = spectrum_pe * np.exp(-1j * omega_per_ns[:, None] * origins_ns[None, :])
    if not np.array_equal(readout_omega_per_ns, omega_per_ns):
        relative = CubicSpline(omega_per_ns, relative, axis=0)(readout_omega_per_ns)
    return inverse_bins(readout_omega_per_ns, relative, edges_ns)


def _fold_record(folded: _FoldedBatch, tolerance: float) -> dict:
    """Metadata of the fold: its bands and applied points, or why it was unused."""
    if folded.fold is None:
        return dict(unused=folded.reason)
    return dict(bands=list(folded.fold.bands), points=int(folded.batch.applied_points),
                tolerance=tolerance)


def _secondary_metadata(first: dict, multiple: _MultipleScattering, folded: _FoldedBatch,
                        *, skip: _SkipPlan, config: JointMuonConfig, cpu: float, wall: float) -> dict:
    """Timers, packet rows and settings of the secondary transport."""
    apply_cpu_s = multiple.batch.apply_cpu_s
    if folded.fold is not None:
        apply_cpu_s += folded.batch.apply_cpu_s
    return dict(cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, packets=multiple.packets,
                orders=[1, '>=2'], scope='all secondary families on supplied receivers',
                waveform_scope=('orders >=2 are sampled on the frequency grid of the RTE tables and inverted on the '
                                'readout bins; order 1 is computed directly in physical time'),
                prompt_radius_m=config.prompt_radius_m, first_metadata=first,
                ge2_batched_apply_cpu_s=apply_cpu_s, ge2_batch_points=config.ge2_batch_points,
                ge2_blas_precision=config.ge2_blas_precision,
                ge2_fold=_fold_record(folded, config.ge2_fold_tolerance),
                **({'ge2_skip': skip.metadata} if skip.metadata is not None else {}))


# ----------------------------------------------------------------------------
# Omission of weak packet-OM pairs of orders >=2 (step 4).


@dataclass(frozen=True)
class _CentroidSource:
    """One packet collapsed to its centroid for the charge prediction.

    Attributes
    ----------
    number : int
        Packet number.
    item : _PointItem
        The centroid point with the angular coefficients summed over the cells.
    candidate : (D,) bool array
        OMs at which the pair may be omitted.
    cost : float
        Points of the full packet source: the work saved by omitting it.
    """

    number: int
    item: _PointItem
    candidate: np.ndarray
    cost: float


def _ge2_skip_plan(kernel: TransportKernel, source: SpectralLightElements, packets: list[SourcePacket],
                   *, optics: _SecondaryOptics, ge2_store: Ge2KernelStore,
                   config: JointMuonConfig) -> _SkipPlan:
    r"""Budget predicted omitted charge per OM at zero frequency.

    The centroid estimate supplies :math:`\widehat Q_{pd}`. At each OM, visit
    the pairs that are far and stay on one side of each radial boundary in
    decreasing order of point count per predicted charge,
    :math:`\mathrm{cost}_p/(s|\widehat Q_{pd}|)`, and omit each pair whose
    :math:`s|\widehat Q_{pd}|` still fits in what remains of the budget, so that

    .. math:: s\sum_{p\;\mathrm{omitted}} |\widehat Q_{pd}|
              \le \epsilon\,\Bigl|\sum_p\widehat Q_{pd}\Bigr|.

    A pair that does not fit is passed over and the next one is tried. A
    packet that exceeds the source payload limit stays in the detailed
    calculation. See docs/muon-secondaries.md.

    Returns
    -------
    _SkipPlan
        ``keep[p][d]`` is ``False`` for an omitted pair; ``metadata`` records
        the budget, the omitted and the total predicted charge per OM. With
        ``ge2_skip_epsilon = 0`` nothing is omitted and the plan is empty.
    """
    if config.ge2_skip_epsilon <= 0:
        return _SkipPlan()
    started = process_time()
    zero_frequency = dict(ge2_store.bundle(kernel, np.array([0])))
    window = tuple(map(float, kernel.config.radial_range_m))

    # Collapse each packet and evaluate all centroids in one stationary apply.
    centroids = _centroid_sources(kernel, source, packets, optics=optics, window=window, config=config)
    predicted = _centroid_charge(kernel, centroids, optics, zero_frequency=zero_frequency, window=window)

    # Spend the predicted omission budget independently on each OM.
    receivers = len(optics.positions_m)
    candidate = np.array([row.candidate for row in centroids], bool).reshape(len(centroids), receivers)
    cost = np.array([row.cost for row in centroids], float)
    total = predicted.sum(0) if centroids else np.zeros(receivers)
    skip, omitted = _greedy_skip(predicted=predicted, candidate=candidate, cost=cost,
                                 budget=config.ge2_skip_epsilon * abs(total),
                                 safety=float(config.ge2_skip_safety))
    keep = {row.number: ~skip[p] for p, row in enumerate(centroids)}
    metadata = dict(epsilon=config.ge2_skip_epsilon, safety=config.ge2_skip_safety,
                    near_factor=config.ge2_skip_near_factor, predict_cpu_s=process_time() - started,
                    predicted_packets=len(centroids), skipped_pairs=int(skip.sum()),
                    predicted_omitted_charge_pe=omitted.tolist(), predicted_total_charge_pe=total.tolist(),
                    statement=('prediction-based omission, not a certificate: one centroid point per packet '
                               'with summed angular coefficients at omega=0'))
    return _SkipPlan(keep, metadata)


def _centroid_sources(kernel: TransportKernel, source: SpectralLightElements, packets: list[SourcePacket],
                      *, optics: _SecondaryOptics, window: tuple[float, float],
                      config: JointMuonConfig) -> list[_CentroidSource]:
    """Collapse emitting secondary packets within reach of the OM array."""
    from .muon_packets import support_sphere

    centroids = []
    n_max = float(optics.phase_index.max())
    for number, packet in enumerate(packets):
        if packet.kind == 'primary':
            continue
        part = packet.source(source)
        if not np.any(_above_cherenkov_threshold(part.beta, n_max)):
            continue
        target = np.flatnonzero(support_sphere(part).distance_m(optics.positions_m) <= window[1])
        if not len(target):
            continue
        frame = _packet_frame(part, optics)
        joint = _packet_points(kernel, part, optics, frame=frame, config=config)
        if joint is None:
            continue
        centroid = _packet_centroid(number, joint, target, frame=frame, positions_m=optics.positions_m,
                                    window=window, near_factor=config.ge2_skip_near_factor)
        if centroid is not None:
            centroids.append(centroid)
    return centroids


def _packet_centroid(number: int, joint: JointSource, target: np.ndarray, *, frame: AxisFrame,
                     positions_m: np.ndarray, window: tuple[float, float],
                     near_factor: float) -> _CentroidSource | None:
    r"""Weight each point by :math:`w_k = \sum_b|A_{b,k,0}|`, collapse to the centroid, sum the angular coefficients.

    The centroid is :math:`\mathbf{x}_c = \sum_k w_k\mathbf{x}_k/\sum_k w_k`
    and its angular coefficients are the sums over the points
    :math:`k`. Returns ``None`` when the weights vanish.
    """
    weight = np.abs(joint.angular[:, :, 0]).sum(0)
    if not len(weight) or not weight.sum() > 0:
        return None
    point_m = (weight[:, None] * joint.points_m).sum(0) / weight.sum()
    candidate = _omission_candidates(positions_m, target, joint.points_m, centroid_m=point_m,
                                     window=window, near_factor=near_factor)
    item = _PointItem(frame=frame, points_m=point_m[None, :], angular=joint.angular.sum(axis=1, keepdims=True),
                      times_ns=np.zeros(1), receivers=target)
    return _CentroidSource(number=number, item=item, candidate=candidate, cost=float(len(joint.times_ns)))


def _omission_candidates(positions_m: np.ndarray, target: np.ndarray, points_m: np.ndarray, *,
                         centroid_m: np.ndarray, window: tuple[float, float],
                         near_factor: float) -> np.ndarray:
    r"""OMs at which the centroid approximation of a packet holds.

    With :math:`\delta r` the largest distance of a point from the centroid and
    :math:`r` the distance of the OM from the centroid, the pair is a candidate
    when :math:`r \ge f\,\delta r` and the packet lies wholly inside the radial
    window, :math:`r_{lo} \le r - \delta r` and :math:`r + \delta r \le r_{hi}`,
    or wholly beyond it, :math:`r - \delta r > r_{hi}`.

    Example
    -------
    Points spread by :math:`\delta r = 1` m around the origin, window
    0 to 100 m, :math:`f = 3`: the OM at 2 m is too near (:math:`2 < 3`), the OM
    at 10 m is inside, the OM at 200 m is beyond the window.

    >>> positions_m = np.array([[2., 0., 0.], [10., 0., 0.], [200., 0., 0.]])
    >>> points_m = np.array([[-1., 0., 0.], [1., 0., 0.]])
    >>> _omission_candidates(positions_m, np.arange(3), points_m, centroid_m=np.zeros(3),
    ...                      window=(0., 100.), near_factor=3.)
    array([False,  True,  True])
    """
    low_m, high_m = window
    offset_m = float(np.linalg.norm(points_m - centroid_m, axis=1).max())
    distance_m = np.linalg.norm(positions_m[target] - centroid_m, axis=1)
    inside = (distance_m - offset_m >= low_m) & (distance_m + offset_m <= high_m)
    outside = distance_m - offset_m > high_m
    eligible = (inside | outside) & (distance_m >= near_factor * offset_m)
    mask = np.zeros(len(positions_m), bool)
    mask[target[eligible]] = True
    return mask


def _centroid_charge(kernel: TransportKernel, centroids: list[_CentroidSource], optics: _SecondaryOptics,
                     *, zero_frequency: dict, window: tuple[float, float]) -> np.ndarray:
    r"""Apply the stationary operator once and keep each packet's predicted charge.

    Returns :math:`\widehat Q_{pd} = S_{pd}(\omega = 0)`, shape (P, D), pe.
    """
    from .point_ge2_blas import apply_point_spectral_blas_multi

    if not centroids:
        return np.zeros((0, len(optics.positions_m)))
    return apply_point_spectral_blas_multi(
        bundle=zero_frequency, items=[row.item for row in centroids], receivers_m=optics.positions_m,
        looks=optics.looks, alpha=optics.alpha, out_scale=optics.scale,
        azimuthal_degree=kernel.config.azimuthal_degree, radial_window_m=window,
        block_size=CENTROID_PAIR_BLOCK, precision='float64', per_item=True)[:, 0, :].real


@njit(cache=True)
def _greedy_skip(predicted, candidate, cost, budget, safety):
    r"""Omit candidates by decreasing cost per unit predicted charge.

    For each OM :math:`d` the candidates :math:`p` are visited in decreasing
    :math:`\mathrm{cost}_p/\max(s|\widehat Q_{pd}|, \text{floor})` (stable
    order). A candidate is omitted when :math:`u + s|\widehat Q_{pd}| \le
    \mathrm{budget}_d`, with :math:`u` the charge used so far; otherwise it
    is passed over and the next candidate is tried. Returns the boolean mask
    ``skip`` (P, D) and the omitted predicted charge :math:`u/s` (D,). An OM
    with ``budget <= 0`` omits nothing.

    Parameters
    ----------
    predicted : (P, D) array
        :math:`\widehat Q_{pd}`, pe.
    candidate : (P, D) bool array
        Pairs that may be omitted.
    cost : (P,) array
        Work saved by omitting packet :math:`p` (points of its source).
    budget : (D,) array
        :math:`\epsilon|\sum_p\widehat Q_{pd}|`, pe.
    safety : float
        :math:`s`.

    Example
    -------
    Two packets at one OM, :math:`s = 1`, budget 3.5 pe. Packet 0 carries 1 pe
    at cost 10 (ratio 10), packet 1 carries 2 pe at cost 10 (ratio 5). Packet 0
    is visited first and omitted (:math:`u = 1`); packet 1 fits as well
    (:math:`1 + 2 = 3 \le 3.5`), so ``skip = [[True], [True]]`` and the omitted
    charge is 3 pe. With budget 2.5 packet 1 does not fit
    (:math:`3 > 2.5`) and stays: ``skip = [[True], [False]]``, omitted 1 pe.

    >>> predicted = np.array([[1.], [2.]])
    >>> candidate = np.ones((2, 1), np.bool_)
    >>> skip, omitted = _greedy_skip.py_func(predicted, candidate, np.array([10., 10.]),
    ...                                      np.array([2.5]), 1.)
    >>> skip.tolist(), omitted.tolist()
    ([[True], [False]], [1.0])
    """
    packets, receivers = predicted.shape
    skip = np.zeros((packets, receivers), np.bool_)
    omitted = np.zeros(receivers)
    for d in range(receivers):
        if not budget[d] > 0:
            continue
        candidate_packets = np.flatnonzero(candidate[:, d])
        if not len(candidate_packets):
            continue
        ratio = np.empty(len(candidate_packets))
        for k in range(len(candidate_packets)):
            p = candidate_packets[k]
            ratio[k] = cost[p] / max(safety * abs(predicted[p, d]), PREDICTION_DENOMINATOR_FLOOR)
        order = np.argsort(-ratio, kind='mergesort')
        used = 0.
        for k in order:
            p = candidate_packets[k]
            charge = safety * abs(predicted[p, d])
            if used + charge <= budget[d]:
                used += charge
                skip[p, d] = True
        omitted[d] = used / safety
    return skip, omitted


# ----------------------------------------------------------------------------
# The event route: direct light, adaptive selection, sum.


@dataclass(frozen=True)
class _DirectLight:
    """Order 0 of every OM on the event clock (step 1).

    Attributes
    ----------
    charge_pe : (D,) array
        Direct charge of each OM.
    bins_pe : (D, B) array
        Direct charge in the relative time bins.
    metadata : dict
        How the direct light was obtained.
    seconds : float
        Wall time of step 1.
    """

    charge_pe: np.ndarray
    bins_pe: np.ndarray
    metadata: dict
    seconds: float


@dataclass(frozen=True)
class _EventInputs:
    """Everything the detailed evaluation of a batch of OMs reads (steps 2 to 5).

    Attributes
    ----------
    kernel, elements, ancestry : inputs of the event
        Detector, medium and readout; the event steps; the family ancestry.
    origins_ns : (D,) array
        Time origin of every OM of the detector, ns.
    ballistic : _DirectLight
        Order 0 of every OM.
    primary_first_store, primary_ge2_store, ge2_store : stores
        Primary finite-track atlases and the secondary point response.
    primary_options : dict
        Keywords passed to the primary transport.
    config : JointMuonConfig
        Settings of the route.
    ge2_fold_directory : str, Path or None
        Prepared band fold of the secondary point kernels.
    progress : callable or None
        Receives stage names and work counts.
    """

    kernel: TransportKernel
    elements: SpectralLightElements
    ancestry: dict
    origins_ns: np.ndarray
    ballistic: _DirectLight
    primary_first_store: TrackFirstAtlasStore
    primary_ge2_store: DiskTrackGe2Atlas
    ge2_store: Ge2KernelStore
    primary_options: dict
    config: JointMuonConfig
    ge2_fold_directory: str | Path | None
    progress: Callable | None


@dataclass(frozen=True)
class _EventLight:
    """The event sum, filled batch by batch (steps 2 to 5).

    Attributes
    ----------
    bins_pe : (N, B, 3) array
        Charge in the relative time bins of every OM of the detector, by order 0, 1, >=2.
    spectrum_pe : (F, N) complex array
        Absolute-time spectrum of orders >=2.
    batches : list of dict
        Metadata of each evaluated batch.
    """

    bins_pe: np.ndarray
    spectrum_pe: np.ndarray
    batches: list[dict]


@dataclass(frozen=True)
class _AdaptiveSelection:
    """What the adaptive OM selection returns.

    Attributes
    ----------
    charge_pe : (N, 3) array
        Charge by order for every OM; the preview estimate where not evaluated.
    evaluated : (N,) bool array
        OMs evaluated in detail.
    audit : dict
        Record of the selection.
    """

    charge_pe: np.ndarray
    evaluated: np.ndarray
    audit: dict


def transport_joint_muon(
    kernel: TransportKernel, source: object, ancestry: dict, *, preview: Preview,
    primary_first_store: TrackFirstAtlasStore, primary_ge2_store: DiskTrackGe2Atlas,
    ge2_store: Ge2KernelStore, config: JointMuonConfig | None = None, primary_options: dict | None = None,
    screen_config: AdaptiveScreenConfig | None = None, progress: Callable | None = None,
    time_origin_ns: ArrayLike | None = None, selection_extra_charge: ArrayLike | None = None,
    ge2_fold_directory: str | Path | None = None, direct: tuple[ArrayLike, ArrayLike] | None = None,
    direct_metadata: dict | None = None,
) -> HybridTransportResponse:
    """Sum all orders and source families on independently selected OMs.

    The independent preview estimates the scattered charge of every OM. Its
    adaptive selection evaluates the OMs that can reach the threshold in
    detail, and the OMs left unevaluated are labelled estimates. Order 0 is the
    direct ring on the original charged steps. Orders 1 and >=2 are computed
    from the steps binned into source cells (position, time, direction).

    Secondary order 1 runs per packet, or in axial mode per eligible shower
    or general packet and per axial piece of all remaining secondary steps
    (:func:`secondary_joint_transport`). The metadata names this choice.

    Parameters
    ----------
    kernel, source : TransportKernel, object
        Detector, medium and readout, and the event source accepted by the kernel
        (``kernel.source_elements``).
    ancestry : dict
        Family roots and the family identifier of each element.
    preview : Preview
        Independent scattered-charge estimates and OM selection candidates.
    primary_first_store, primary_ge2_store, ge2_store : atlas and pack stores
        Primary finite-track responses and the secondary point response.
    config, primary_options, screen_config, progress, ge2_fold_directory : optional
        Route configuration, primary transport keywords, OM selection settings,
        progress callback and prepared secondary band-fold directory.
    time_origin_ns, selection_extra_charge : (D,) arrays, optional
        Common event clock in ns, replacing the earliest local arrival, and
        charge in pe from other event sources for every threshold decision.
    direct, direct_metadata : optional
        Precomputed charge (D,) and bins (D, B) on the supplied clock.
        A streamed sink or stored steps before family cell compilation can
        supply these arrays. The origin is recorded in the ballistic metadata.
        When omitted, metadata for a supplied direct response defaults to
        the streamed label.

    Returns
    -------
    HybridTransportResponse
        Charges and bins by order on the OM clocks. The active mask refers
        to the event sum, and bins exist for every evaluated OM.

    Example
    -------
    The primary atlas must use the same frequency grid as the point response.

    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> from types import SimpleNamespace
    >>> event, ancestry = example_muon_event()
    >>> transport_joint_muon(example_kernel([[3., 0., 0.]]), event, ancestry,
    ...     preview=None, primary_first_store=None, ge2_store=None,
    ...     primary_ge2_store=SimpleNamespace(omega_per_ns=np.array([])))
    Traceback (most recent call last):
    ...
    ValueError: primary atlas and joint RTE frequency grids differ
    """
    config = config or JointMuonConfig()
    _require_zero_frequency(kernel)
    elements = kernel.source_elements(source)
    _check_event_tables(kernel, primary_ge2_store, preview, screen_config=screen_config)
    origins_ns = _event_clock(kernel, elements, time_origin_ns)
    extra_charge_pe = _extra_charge_pe(kernel, selection_extra_charge)
    began, cpu = perf_counter(), process_time()

    # 1. Direct light on the event clock.
    ballistic = _direct_light(kernel, elements, origins_ns, direct=direct, metadata=direct_metadata,
                              supplied_clock=time_origin_ns is not None)

    # 2-5. Adaptive selection: scattered light of the primary and secondaries
    # on each batch of OMs it proposes (_fine_batch).
    event = _EventInputs(kernel=kernel, elements=elements, ancestry=ancestry, origins_ns=origins_ns,
                         ballistic=ballistic, primary_first_store=primary_first_store,
                         primary_ge2_store=primary_ge2_store, ge2_store=ge2_store, config=config,
                         primary_options={} if primary_options is None else dict(primary_options),
                         ge2_fold_directory=ge2_fold_directory, progress=progress)
    light = _empty_event_light(kernel, ballistic)
    selected = _select_event_oms(event, light, preview, screen_config=screen_config,
                                 extra_charge_pe=None if selection_extra_charge is None else extra_charge_pe)

    # 6. Estimates for the unselected OMs, the event sum and the active mask.
    return _event_response(event, light, selected, preview=preview, extra_charge_pe=extra_charge_pe, began=began, cpu=cpu)


def _check_event_tables(kernel: TransportKernel, primary_ge2_store: DiskTrackGe2Atlas, preview: Preview,
                        *, screen_config: AdaptiveScreenConfig | None) -> None:
    """Refuse a primary atlas on another frequency grid and a preview without direction moments."""
    if not np.array_equal(np.asarray(primary_ge2_store.omega_per_ns), kernel.config.omega_per_ns):
        raise ValueError('primary atlas and joint RTE frequency grids differ')
    if (kernel.config.threshold_pe > 0 and not getattr(screen_config, 'audit_all_rejected', False)):
        _require_direction_moments(preview)


def _require_direction_moments(preview: Preview) -> np.ndarray:
    """The arrival-direction moments of the preview, or an error asking to rebuild it."""
    angular = getattr(preview, 'angular_scattered_pe', None)
    if angular is None:
        raise ValueError('muon preview atlas lacks arrival-direction moments; '
                         'rebuild it with tools/tables/build_positive_fluence.py')
    return angular


def _event_clock(kernel: TransportKernel, elements: SpectralLightElements,
                 time_origin_ns: ArrayLike | None) -> np.ndarray:
    """Local earliest arrival or a supplied time zero for every OM, ns."""
    from ..basis_response import earliest_element_arrival

    sample = kernel.medium.sample(kernel.wavelength.wavelength_nm)
    if time_origin_ns is None:
        return earliest_element_arrival(
            receivers=np.ascontiguousarray(kernel.detector.positions_m), starts=elements.start_m,
            directions=elements.direction, lengths=elements.length_m, start_ns=elements.start_ns,
            group_index=float(sample['group_index'].min()))
    origins_ns = np.asarray(time_origin_ns, float)
    if origins_ns.shape != (len(kernel.detector.positions_m),) or not np.isfinite(origins_ns).all():
        raise ValueError('time_origin_ns must hold one finite origin per OM')
    return origins_ns


def _extra_charge_pe(kernel: TransportKernel, selection_extra_charge: ArrayLike | None) -> np.ndarray:
    """Threshold contribution :math:`Q_{\\mathrm{extra},d}` of the other sources, pe per OM."""
    receivers = len(kernel.detector.positions_m)
    extra_charge_pe = (np.zeros(receivers) if selection_extra_charge is None
                       else np.asarray(selection_extra_charge, float))
    if extra_charge_pe.shape != (receivers,) or not np.isfinite(extra_charge_pe).all():
        raise ValueError('selection_extra_charge must hold one finite value per OM')
    return extra_charge_pe


def _direct_light(kernel: TransportKernel, elements: SpectralLightElements, origins_ns: np.ndarray,
                  *, direct: tuple[ArrayLike, ArrayLike] | None, metadata: dict | None,
                  supplied_clock: bool) -> _DirectLight:
    """Read or calculate direct charge and its bins before screening."""
    from ..direct_ring import direct_ring, require_ring

    started = perf_counter()
    require_ring(kernel)
    edges_ns = kernel.config.relative_time_edges_ns
    if direct is None:
        charge_pe, bins_pe, ring = direct_ring(
            kernel=kernel, source=elements, time_origin_ns=origins_ns, relative_edges_ns=edges_ns)
    else:
        if not supplied_clock:
            raise ValueError('a supplied order 0 needs its clock (time_origin_ns)')
        charge_pe, bins_pe = np.asarray(direct[0], float), np.asarray(direct[1], float)
        receivers = len(kernel.detector.positions_m)
        if charge_pe.shape != (receivers,) or bins_pe.shape != (receivers, len(edges_ns) - 1):
            raise ValueError('the supplied order 0 needs one charge and one bin row per OM')
        ring = (dict(method='direct ring filled while the steps were made (streamed)')
                if metadata is None else dict(metadata))
    return _DirectLight(charge_pe=charge_pe, bins_pe=bins_pe, metadata=dict(ring),
                        seconds=perf_counter() - started)


def _empty_event_light(kernel: TransportKernel, ballistic: _DirectLight) -> _EventLight:
    """The event sum with order 0 filled and orders 1 and >=2 empty."""
    receivers = len(kernel.detector.positions_m)
    bins_pe = np.zeros((receivers, len(kernel.config.relative_time_edges_ns) - 1, 3))
    bins_pe[:, :, 0] = ballistic.bins_pe
    spectrum_pe = np.zeros((len(kernel.config.omega_per_ns), receivers), complex)
    return _EventLight(bins_pe, spectrum_pe, [])


def _select_event_oms(event: _EventInputs, light: _EventLight, preview: Preview, *,
                      screen_config: AdaptiveScreenConfig | None,
                      extra_charge_pe: np.ndarray | None) -> _AdaptiveSelection:
    """Include exact direct charge in every preview threshold decision.

    The preview estimates all orders; its order 0 is replaced by the exact
    direct charge of step 1 and the OMs it proposes are evaluated by
    :func:`_fine_batch`.
    """
    from .adaptive_screen import adaptive_candidates

    coarse = copy(preview)
    coarse.charge_components_pe = np.asarray(preview.charge_components_pe).copy()
    coarse.charge_components_pe[:, 0] = event.ballistic.charge_pe
    coarse.charge_pe = coarse.charge_components_pe.sum(1)
    selected = adaptive_candidates(preview=coarse, detector=event.kernel.detector,
                                   threshold=event.kernel.config.threshold_pe,
                                   evaluate=partial(_fine_batch, event=event, light=light),
                                   config=screen_config, extra_charge=extra_charge_pe)
    return _AdaptiveSelection(charge_pe=selected.charge_pe, evaluated=selected.evaluated,
                              audit=selected.audit)


def _primary_light(event: _EventInputs, receiver_indices: np.ndarray,
                   origins_ns: np.ndarray) -> HybridTransportResponse:
    """Finite-track primary response on a batch of OM clocks (step 2)."""
    from .universal_primary import subset_kernel, transport_universal_primary

    local = subset_kernel(event.kernel, receiver_indices)
    local.config = replace(event.kernel.config, threshold_pe=0.)
    primary = transport_universal_primary(
        kernel=local, source=event.elements, first_store=event.primary_first_store,
        ge2_store=event.primary_ge2_store,
        primary_uid=event.config.primary_uid, time_origin_ns=origins_ns,
        skip_ballistic=True, cone_line=event.config.primary_cone_line, **event.primary_options)
    if event.progress:
        event.progress('primary complete', dict(receivers=len(receiver_indices),
                                                cpu_seconds=primary.metadata['cpu_seconds'],
                                                elapsed_seconds=primary.metadata['elapsed_seconds']))
    return primary


def _add_orders(light: _EventLight, event: _EventInputs, receiver_indices: np.ndarray, *,
                primary: HybridTransportResponse, secondary: SecondaryLight) -> np.ndarray:
    """Sum primary and secondary light by order into the event sum; return the charge (D, 3).

    Order 0 is the direct charge of step 1, order 1 is primary plus secondary
    order 1, order >=2 is primary plus secondary orders >=2.
    """
    light.bins_pe[receiver_indices, :, 1] = primary.bins_orders_pe[:, :, 1] + secondary.first_bins_pe
    light.bins_pe[receiver_indices, :, 2] = primary.bins_orders_pe[:, :, 2] + secondary.ge2_bins_pe
    light.spectrum_pe[:, receiver_indices] = primary.spectrum_ge2_pe + secondary.spectrum_ge2_pe
    return np.column_stack((
        event.ballistic.charge_pe[receiver_indices],
        primary.charge_orders_pe[:, 1] + secondary.first_charge_pe,
        primary.charge_orders_pe[:, 2] + secondary.ge2_charge_pe))


def _fine_batch(receiver_indices: np.ndarray, *, event: _EventInputs, light: _EventLight) -> np.ndarray:
    """Add the primary and secondary scattered light on a batch of OM clocks.

    Called by the adaptive selection for each batch of OMs it proposes. It
    performs steps 2 to 5 of the module docstring and returns the charge by
    order, shape (D, 3), of the batch.
    """
    if event.progress:
        event.progress('fine batch started', dict(receivers=len(receiver_indices)))
    origins_ns = event.origins_ns[receiver_indices]

    # 2. Finite-track primary response.
    primary = _primary_light(event, receiver_indices, origins_ns)

    # 3-5a. Joint packet responses on those same OMs, read on their clocks.
    secondary = secondary_joint_transport(
        kernel=event.kernel, source=event.elements, ancestry=event.ancestry, receiver_indices=receiver_indices,
        time_origin_ns=origins_ns,
        ge2_store=event.ge2_store, config=event.config, progress=event.progress,
        ge2_fold_directory=event.ge2_fold_directory)

    # 5b. Sum by order: primary plus secondary in charge, bins and spectrum
    # (5a, the OM clock of the secondaries, ran inside secondary_joint_transport).
    charge_pe = _add_orders(light, event, receiver_indices, primary=primary, secondary=secondary)
    light.batches.append(dict(receivers=len(receiver_indices), primary=primary.metadata,
                              secondary=secondary.metadata))
    return charge_pe


def _event_response(event: _EventInputs, light: _EventLight, selected: _AdaptiveSelection, *,
                    preview: Preview, extra_charge_pe: np.ndarray, began: float,
                    cpu: float) -> HybridTransportResponse:
    """Use directional estimates for OMs outside the detailed calculation (step 6).

    For an unevaluated OM the charge of orders 1 and >=2 is the preview's
    arrival-direction estimate, and its spectrum carries the order >=2 charge at
    zero frequency, :math:`S_d(\\omega = 0) = Q_{\\ge 2,d}`.

    The active mask is
    :math:`\\mathrm{active}_d = \\mathrm{evaluated}_d \\wedge (\\sum_j Q_{j,d} +
    Q_{\\mathrm{extra},d} \\ge \\mathrm{threshold})`. A preview-only OM is never
    active: its charge is an estimate, and an estimate may not switch an OM on.

    For an unevaluated OM only :math:`S_d(0)` is set;
    :math:`S_d(\\omega \\ne 0) = 0` and its time bins hold no scattered light, so
    the spectrum of such an OM carries the charge but no time profile.
    """
    from ..transport import HybridTransportResponse

    kernel = event.kernel
    evaluated = selected.evaluated
    charge_pe = np.asarray(selected.charge_pe, float).copy()
    if np.any(~evaluated):
        charge_pe[~evaluated, 1:] = _directional_estimate(preview, len(charge_pe))[~evaluated]
    active = evaluated & (charge_pe.sum(1) + extra_charge_pe >= kernel.config.threshold_pe)
    light.spectrum_pe[0, ~evaluated] = charge_pe[~evaluated, 2]
    metadata = _event_metadata(event, light, evaluated, active=active, audit=selected.audit,
                               began=began, cpu=cpu)
    return HybridTransportResponse(
        detector=kernel.detector, omega_per_ns=kernel.config.omega_per_ns,
        relative_time_edges_ns=kernel.config.relative_time_edges_ns,
        spectrum_ge2_pe=light.spectrum_pe, components_pe=light.bins_pe, charge_components_pe=charge_pe,
        time_origin_ns=event.origins_ns, active=active, method='joint-muon', metadata=metadata)


def _directional_estimate(preview: Preview, receivers: int) -> np.ndarray:
    """Preview's scattered charge (N, 2) of orders 1 and >=2 from the arrival-direction moments."""
    angular = np.asarray(_require_direction_moments(preview), float)
    if angular.shape != (receivers, 2) or not np.isfinite(angular).all() or np.any(angular < 0):
        raise ValueError('invalid angular scattered-charge preview')
    return angular


def _source_representation(config: JointMuonConfig) -> str:
    """Words for the source representation of the route, as recorded in the metadata.

    Example
    -------
    >>> _source_representation(JointMuonConfig())
    'grouped secondary Q1 per packet; joint harmonic bins for >=2 per packet'
    >>> _source_representation(JointMuonConfig(ge2_backend='basis', ge2_operator='scalar',
    ...                                        ge2_batch_points=0, ge2_blas_precision='float64',
    ...                                        ge2_skip_epsilon=0.))
    'local point sources built from the steps, with each scattering order recorded separately'
    """
    if config.ge2_backend != 'joint':
        return 'local point sources built from the steps, with each scattering order recorded separately'
    if config.first_source == 'packets':
        order1 = 'grouped secondary Q1 per packet'
    else:
        order1 = ('grouped secondary Q1 per shower or general packet from first_axial_family_GeV '
                  'and per first_axial_m piece of the other secondary steps along the muon')
    return order1 + '; joint harmonic bins for >=2 per packet'


def _event_metadata(event: _EventInputs, light: _EventLight, evaluated: np.ndarray, *,
                    active: np.ndarray, audit: dict, began: float, cpu: float) -> dict:
    """Timers, settings, labels of the estimates and limitations of the event response."""
    config = event.config
    # The response configuration records every field of JointMuonConfig
    # except the packet partition.
    settings = asdict(config)
    settings.pop('packet_config')
    unevaluated = bool((~evaluated).any())
    return dict(
        elapsed_seconds=perf_counter() - began,
        cpu_seconds=process_time() - cpu,
        ballistic_seconds=event.ballistic.seconds,
        config=settings,
        batches=light.batches,
        smart_screen=audit,
        ballistic=event.ballistic.metadata,
        receiver_reference_by_order={'0': 'first-entry', '1': 'first-entry', '>=2': 'first-entry'},
        fine_charge_mask=evaluated.tolist(),
        active_modules=int(active.sum()),
        inactive_order1_charge_may_be_coarse=unevaluated,
        inactive_ge2_charge_may_be_coarse=unevaluated,
        inactive_scattered_estimate='first-entry cone fluence with arrival-direction moments',
        prompt_order1_level=np.where(evaluated, ORDER1_DETAILED, ORDER1_PREVIEW).tolist(),
        computed_orders=[0, 1, '>=2'],
        ge2_backend=config.ge2_backend,
        source_representation=_source_representation(config),
        primary_uid=config.primary_uid,
        limitations=['empirical OM selection, not an inactivity certificate',
                     'finite source bins need response convergence',
                     '>=2 shares existing finite RTE frequency/radial/angular approximations'])
