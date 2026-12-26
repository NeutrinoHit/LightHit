r"""Order 1 of a straight track at one OM, tabulated in the source position and the time.

Why
---
A straight piece of the primary muon is fixed by its distance :math:`\rho`
from the OM, the look of the OM, its velocity, its light per metre and its
ends. For one :math:`\rho`, one look and one velocity, order 1 of any piece
is a difference of two values of one cumulative table in the source
position, and its time bins a difference of two time CDFs. This module
builds such a *row* with the direct order-1 integral
(:mod:`lighthit.muon.muon_integral`) once per source cell and queries it for
any piece. The atlas of :mod:`lighthit.muon.track_first_atlas` holds rows
for many :math:`\rho` and the looks of
:func:`lighthit.muon.track_first_atlas.orientation_nodes`.

Notation
--------
=======================================  =====================================  ============
symbol                                   name in the code                       unit
=======================================  =====================================  ============
:math:`\rho`                             distance of the OM centre from the     m
                                         line of the track (``rho_m``)
:math:`\hat n`                           look of the OM, the direction of       1
                                         its photocathode, in the frame
                                         :math:`(\hat e_\rho, \hat e_\perp,
                                         \hat e_z)` of the track
                                         (``orientations``)
:math:`v`                                emission clock speed                   m/ns
                                         (``speed_m_per_ns``)
:math:`\beta`                            velocity of the cone (``beta``)        1
:math:`c_0,\ c_2`                        coefficients of the yield per          photon nm/m,
                                         length, :math:`\propto c_0 + c_2/n^2`  photon nm/m
                                         (``coefficient0``, ``coefficient2``)
:math:`\ell`                             length of a source cell                m
:math:`\epsilon`                         double precision, 2.2e-16              1
:math:`u`                                position of the emitter before the     m
                                         OM along the track: the emitter is
                                         at :math:`(0, 0, -u)`, the OM at
                                         :math:`(\rho, 0, 0)`
:math:`\tau`                             canonical time: the emitter at         ns
                                         :math:`u` emits at :math:`-u/v`
:math:`u_k,\ \tau_m`                     cell and time edges                    m, ns
:math:`q_k`                              order 1 of cell :math:`k` for          pe
                                         :math:`c_0 = 1` photon nm/m
:math:`b_{km}`                           its time bins                          pe
:math:`Q_L(u),\ Q_R(u)`                  charge of the source before and        pe
                                         after :math:`u`
:math:`C_L(u, \tau_m),\ C_R(u, \tau_m)`  cumulative time CDFs of the same       pe
                                         parts
:math:`z,\ L,\ t_0`                      coordinate of the OM from the          m, m, ns
                                         start of a piece, its length, its
                                         start time
=======================================  =====================================  ============

Method
------
1. **Cells** (:func:`build_track_first_rows`, in the substeps 1a-1e below): the source cell
   :math:`[u_k, u_{k+1}]` is one element from :math:`(0, 0, -u_{k+1})`
   along :math:`+\hat z`, of length :math:`\ell = u_{k+1} - u_k`, with
   :math:`c_0 = \ell \cdot (1\ \text{photon nm/m})`, so :math:`q_k` is the charge for
   :math:`c_0 = 1` photon nm/m, :math:`c_2 = -\ell/\beta^2` (the
   Frank-Tamm yield per length :math:`c_0 + c_2/n^2 = \ell(1 - 1/(\beta^2
   n^2))`, see :class:`lighthit.sources.SpectralLightElements`), emitting
   from :math:`-u_{k+1}/v` to :math:`-u_k/v`. Its order 1 at OMs at
   :math:`(\rho, 0, 0)` with the looks :math:`\hat n` is
   :func:`lighthit.muon.muon_integral.order1_integrals` on the spectral rule
   of :func:`lighthit.muon.optics_contract.primary_spectral_quadrature`,
   with the bins :math:`\tau_m` and the clock origin 0: :math:`q_k` and
   :math:`b_{km}`. For :math:`v` above every group speed :math:`c/n_g` no
   photon arrives before :math:`\tau = 0`: the arrival time at the OM centre
   :math:`-u/v + \sqrt{\rho^2 + u^2}\,n_g/c` has the minimum
   :math:`\rho\sqrt{n_g^2/c^2 - 1/v^2} > 0`. The light is counted at the
   glass sphere of radius :math:`R`, where the earliest arrival is lower by
   :math:`R n_g/c`, :math:`\tau_{min} = \rho\sqrt{n_g^2/c^2 - 1/v^2} - R
   n_g/c` (:func:`earliest_glass_arrival_ns`); it is negative when
   :math:`\rho` is close to :math:`R`. The builder refuses
   :math:`\tau_0 > \tau_{min}`: light before :math:`\tau_0` would fall in no
   bin, and the CDF anchored at :math:`\tau_0` would miss it.
   :math:`v` and :math:`\beta` are separate inputs: :math:`\beta` sets the
   cone through :math:`c_2`, :math:`v` sets the clock; :math:`v = \beta c` for
   a physical muon. The substeps of the builder are

   * 1a: check the inputs, the edges, :math:`v > c/n_g` and
     :math:`\tau_0 \le \tau_{min}` (:func:`check_row_parameters`,
     :func:`check_row_grid`, :func:`check_time_window_start`);
   * 1b: the kernel with the OMs at :math:`(\rho, 0, 0)`
     (:func:`kernel_at_row`);
   * 1c: :math:`q_k` and :math:`b_{km}` of every cell (:func:`cell_integrals`);
   * 1d: negative bins are roundoff and are set to 0
     (:func:`clip_negative_roundoff`);
   * 1e: one :class:`TrackFirstPrimitive` per look, whose construction is
     step 2.
2. **Prefixes** (:class:`TrackFirstPrimitive`):

   .. math::
       Q_L(u_k) = \sum_{k' < k} q_{k'}, \qquad
       Q_R(u_k) = \sum_{k' \ge k} q_{k'}, \qquad
       C_L(u_k, \tau_m) = \sum_{k' < k}\sum_{m' < m} b_{k'm'},

   and :math:`C_R` likewise; linear in :math:`u` inside a cell (a uniform
   source in every cell) and in :math:`\tau` between edges.
3. **Query** of the source :math:`[u_1, u_2]` (:meth:`TrackFirstPrimitive.query`):

   .. math::
       q = Q_L(u_2) - Q_L(u_1) = Q_R(u_1) - Q_R(u_2),

   whichever pair is smaller in magnitude (less cancellation), times
   :math:`c_0` per metre; the bins are the differences in :math:`\tau` of
   the same difference of :math:`C`.
4. **A piece** (:meth:`TrackFirstPrimitive.segment`) that starts at
   :math:`t_0` with the OM at :math:`z` along it covers
   :math:`u \in [z - L, z]`, and an absolute time :math:`t` is the canonical

   .. math::
       \tau = t - t_0 - z/v .

The all-time charge does not depend on the stored time window, so the light
outside the window stays measurable as :math:`q - \sum_m b`. A query outside
the cells or the time window raises: the caller has to compute that part
otherwise. Docs: ``docs/muon-primary.md``.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, field, replace
from time import perf_counter, process_time
from typing import TYPE_CHECKING, Any, Callable, NamedTuple

import numpy as np

from ..constants import C_VACUUM_M_PER_NS
from ..sources import SpectralLightElements
from .optics_contract import PRIMARY_SPECTRAL_ORDER

if TYPE_CHECKING:
    from ..prompt import PromptConfig
    from ..transport import TransportKernel

__all__ = ["RowQuery", "TrackFirstPrimitive", "RowParameters", "CellIntegrals", "RoundoffClip", "cell_element",
           "build_track_first_rows", "check_row_parameters", "check_row_grid", "earliest_glass_arrival_ns", "kernel_at_row", "check_workers",
           "prepare_shared_tables", "cell_integrals", "map_cells_timed", "TimedCells", "check_edges", "check_time_window_start",
           "clip_negative_roundoff", "row_metadata", "unit_looks",
           "NEGATIVE_ROUNDOFF_ULPS", "WINDOW_CHARGE_RTOL", "WINDOW_CHARGE_ATOL_PE", "UNIT_LOOK_RTOL",
           "UNIT_LOOK_ATOL"]

#: A negative time bin of a cell is roundoff of the order-1 quadrature while
#: it is above :math:`-N\epsilon q_k` (:math:`\epsilon` the double
#: precision); then it is set to 0, else the build raises. A bin is a sum of
#: signed table differences; the round-off of :math:`N` terms of size
#: :math:`q_k` is at most :math:`N\epsilon q_k`, here :math:`10^{-13} q_k`.
#: The most negative bin in the rows of the bundle atlas at 1, 5, 50 and
#: 200 m is :math:`-0.48\epsilon q_k`
#: (``python scripts/atlas_settings.py first``).
NEGATIVE_ROUNDOFF_ULPS = 512

#: Tolerance of :math:`\sum_m b_{km} \le q_k` (step 2), relative to
#: :math:`q_k`. The window charge of a cell cannot exceed its all-time
#: charge; the roundoff of the sum of :math:`M` nonnegative bins is at most
#: :math:`(M - 1)\epsilon/2` of the sum (:math:`1.1\times 10^{-14}` for
#: :math:`M = 100`). The rows of the bundle atlas exceed the charge by at
#: most 3.2e-14 of it (``python scripts/atlas_settings.py first``). The limit
#: is far above both and far below the error of the atlas.
WINDOW_CHARGE_RTOL = 1e-8

#: Absolute part of the same tolerance, pe: a cell with :math:`q_k = 0` may
#: keep bins of this size from the roundoff of the quadrature. The dark cells
#: of the bundle atlas hold exactly 0
#: (``python scripts/atlas_settings.py first``); a charge that matters to a
#: route is 15 orders of magnitude larger.
WINDOW_CHARGE_ATOL_PE = 1e-25

#: Tolerance of a look of unit length, :math:`|\,|\hat n| - 1| \le`
#: ``UNIT_LOOK_ATOL + UNIT_LOOK_RTOL`` (the defaults of ``numpy.isclose``).
#: A look normalised in single precision (error about :math:`6\times10^{-8}`)
#: passes; the monomials of :math:`\hat n` used by the atlas of
#: :mod:`lighthit.muon.track_first_atlas` are of degree 3 at most, so a length error
#: :math:`\eta` changes them by at most :math:`3\eta`, below
#: :math:`3\times10^{-5}` relative for an accepted look, far below the
#: accuracy of the atlas
#: (:mod:`lighthit.muon.track_first_atlas`, Why).
UNIT_LOOK_RTOL = 1e-5
UNIT_LOOK_ATOL = 1e-8


def unit_looks(looks: np.ndarray) -> np.ndarray:
    r"""Whether every look has unit length, :data:`UNIT_LOOK_RTOL` and :data:`UNIT_LOOK_ATOL`.

    Parameters
    ----------
    looks : (3,) or (N, 3) array
        :math:`\hat n`.

    Returns
    -------
    bool or (N,) bool array

    Example
    -------
    >>> unit_looks(np.array([[0.6, 0.0, 0.8], [0.6, 0.0, 0.9]]))
    array([ True, False])
    """
    return np.isclose(np.linalg.norm(looks, axis=-1), 1., rtol=UNIT_LOOK_RTOL, atol=UNIT_LOOK_ATOL)


def check_edges(u_edges_m: np.ndarray, tau_edges_ns: np.ndarray) -> None:
    r"""Raise unless the source edges :math:`u_k` and the time edges :math:`\tau_m` are finite, increasing, at least two.

    Parameters
    ----------
    u_edges_m, tau_edges_ns : (K + 1,), (M + 1,) arrays
        :math:`u_k` (m) and :math:`\tau_m` (ns).

    Example
    -------
    >>> check_edges(np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0]))
    >>> check_edges(np.array([0.0, 0.0]), np.array([0.0, 1.0]))
    Traceback (most recent call last):
    ...
    ValueError: strictly increasing finite source/time edges required
    """
    u_edges_m, tau_edges_ns = np.asarray(u_edges_m, float), np.asarray(tau_edges_ns, float)
    if (u_edges_m.ndim != 1 or tau_edges_ns.ndim != 1 or len(u_edges_m) < 2 or len(tau_edges_ns) < 2
            or not np.isfinite(u_edges_m).all() or not np.isfinite(tau_edges_ns).all()
            or np.any(np.diff(u_edges_m) <= 0) or np.any(np.diff(tau_edges_ns) <= 0)):
        raise ValueError("strictly increasing finite source/time edges required")


def check_cells(charge_cells: np.ndarray, bins_cells: np.ndarray, *, n_cells: int, n_bins: int,
                speed_m_per_ns: float) -> None:
    r"""Raise unless :math:`q_k \ge 0`, :math:`b_{km} \ge 0`, :math:`\sum_m b_{km} \le q_k` and :math:`v > 0`.

    The sum is tested with :data:`WINDOW_CHARGE_RTOL` and :data:`WINDOW_CHARGE_ATOL_PE`.

    Parameters
    ----------
    charge_cells : (K,) array
        :math:`q_k`, pe.
    bins_cells : (K, M) array
        :math:`b_{km}`, pe.
    n_cells, n_bins : int
        :math:`K` and :math:`M` of the edges.
    speed_m_per_ns : float
        :math:`v`, m/ns.

    Example
    -------
    >>> check_cells(np.array([2.0]), np.array([[1.0, 1.0]]), n_cells=1, n_bins=2, speed_m_per_ns=0.3)
    >>> check_cells(np.array([1.0]), np.array([[1.0, 1.0]]), n_cells=1, n_bins=2, speed_m_per_ns=0.3)
    Traceback (most recent call last):
    ...
    ValueError: time window charge exceeds all-time charge
    """
    if (charge_cells.shape != (n_cells,) or bins_cells.shape != (n_cells, n_bins)
            or not np.isfinite(charge_cells).all() or not np.isfinite(bins_cells).all()
            or np.any(charge_cells < 0) or np.any(bins_cells < 0)):
        raise ValueError("nonnegative finite cell charge and time bins required")
    if not np.isfinite(speed_m_per_ns) or speed_m_per_ns <= 0:
        raise ValueError("positive finite emission speed required")
    if np.any(bins_cells.sum(axis=1) > charge_cells * (1 + WINDOW_CHARGE_RTOL) + WINDOW_CHARGE_ATOL_PE):
        raise ValueError("time window charge exceeds all-time charge")


class Prefixes(NamedTuple):
    r"""The four prefix tables of step 2.

    Attributes
    ----------
    charge_left, charge_right : (K + 1,) arrays
        :math:`Q_L(u_k)`, :math:`Q_R(u_k)`, pe.
    cdf_left, cdf_right : (K + 1, M + 1) arrays
        :math:`C_L(u_k, \tau_m)`, :math:`C_R(u_k, \tau_m)`, pe.
    """
    charge_left: np.ndarray
    charge_right: np.ndarray
    cdf_left: np.ndarray
    cdf_right: np.ndarray


def prefix_sums(charge_cells: np.ndarray, bins_cells: np.ndarray) -> Prefixes:
    r"""The prefix sums of step 2.

    .. math::
        Q_L(u_k) = \sum_{k' < k} q_{k'}, \qquad
        Q_R(u_k) = \sum_{k' \ge k} q_{k'}, \qquad
        C_L(u_k, \tau_m) = \sum_{k' < k}\sum_{m' < m} b_{k'm'},

    and :math:`C_R(u_k, \tau_m)` the same with :math:`k' \ge k`.

    Parameters
    ----------
    charge_cells : (K,) array
        :math:`q_k`, pe.
    bins_cells : (K, M) array
        :math:`b_{km}`, pe.

    Returns
    -------
    Prefixes

    Example
    -------
    >>> prefixes = prefix_sums(np.array([2.0, 1.0]), np.array([[2.0, 0.0], [0.5, 0.5]]))
    >>> prefixes.charge_left, prefixes.charge_right
    (array([0., 2., 3.]), array([3., 1., 0.]))
    >>> prefixes.cdf_left[2], prefixes.cdf_right[0]
    (array([0. , 2.5, 3. ]), array([0. , 2.5, 3. ]))
    """
    # the time CDF of every cell, C(u_k, tau_0) = 0
    cdf_cells = np.pad(np.cumsum(bins_cells, axis=1), ((0, 0), (1, 0)))
    return Prefixes(
        charge_left=np.r_[0., np.cumsum(charge_cells)],
        charge_right=np.r_[np.cumsum(charge_cells[::-1])[::-1], 0.],
        cdf_left=np.pad(np.cumsum(cdf_cells, axis=0), ((1, 0), (0, 0))),
        cdf_right=np.pad(np.cumsum(cdf_cells[::-1], axis=0)[::-1], ((0, 1), (0, 0))))


class RowQuery(NamedTuple):
    """Order 1 of one piece from one row (steps 3-4).

    Attributes
    ----------
    charge_pe : float
        All-time charge :math:`q`, pe.
    bins_pe : (M,) array
        Charge in the query bins, pe.
    """
    charge_pe: float
    bins_pe: np.ndarray


@dataclass(frozen=True)
class TrackFirstPrimitive:
    r"""Order 1 of one row: cells in :math:`u`, bins in :math:`\tau` (step 2).

    Attributes
    ----------
    u_edges_m : (K + 1,) array
        :math:`u_k`, increasing, m.
    tau_edges_ns : (M + 1,) array
        :math:`\tau_m`, increasing, ns.
    charge_cells : (K,) array
        :math:`q_k \ge 0`, pe for :math:`c_0 = 1` photon nm/m.
    bins_cells : (K, M) array
        :math:`b_{km} \ge 0`, :math:`\sum_m b_{km} \le q_k`, pe.
    speed_m_per_ns : float
        :math:`v`, m/ns.
    metadata : dict
        How the row was built (:func:`build_track_first_rows`).
    charge_left, charge_right : (K + 1,) arrays
        :math:`Q_L(u_k)`, :math:`Q_R(u_k)`; set on construction.
    cdf_left, cdf_right : (K + 1, M + 1) arrays
        :math:`C_L(u_k, \tau_m)`, :math:`C_R(u_k, \tau_m)`; set on construction.

    Example
    -------
    Two cells of 1 m, all light of the first in its first bin:

    >>> row = TrackFirstPrimitive(u_edges_m=np.array([0.0, 1.0, 2.0]), tau_edges_ns=np.array([0.0, 1.0, 2.0]),
    ...                           charge_cells=np.array([2.0, 1.0]), bins_cells=np.array([[2.0, 0.0], [0.5, 0.5]]),
    ...                           speed_m_per_ns=0.3, metadata={})
    >>> row.charge_left, row.charge_right
    (array([0., 2., 3.]), array([3., 1., 0.]))
    """
    u_edges_m: np.ndarray
    tau_edges_ns: np.ndarray
    charge_cells: np.ndarray
    bins_cells: np.ndarray
    speed_m_per_ns: float
    metadata: dict
    charge_left: np.ndarray = field(init=False, repr=False)
    charge_right: np.ndarray = field(init=False, repr=False)
    cdf_left: np.ndarray = field(init=False, repr=False)
    cdf_right: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        u_edges_m = np.asarray(self.u_edges_m, float)
        tau_edges_ns = np.asarray(self.tau_edges_ns, float)
        charge_cells = np.asarray(self.charge_cells, float)
        bins_cells = np.asarray(self.bins_cells, float)
        check_edges(u_edges_m, tau_edges_ns)
        check_cells(charge_cells, bins_cells, n_cells=len(u_edges_m) - 1, n_bins=len(tau_edges_ns) - 1,
                    speed_m_per_ns=self.speed_m_per_ns)
        prefixes = prefix_sums(charge_cells, bins_cells)
        for name, value in dict(u_edges_m=u_edges_m.copy(), tau_edges_ns=tau_edges_ns.copy(),
                                charge_cells=charge_cells.copy(), bins_cells=bins_cells.copy(),
                                cdf_left=prefixes.cdf_left, cdf_right=prefixes.cdf_right,
                                charge_left=prefixes.charge_left, charge_right=prefixes.charge_right).items():
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    def query(self, u_low_m: float, u_high_m: float, tau_edges_ns: np.ndarray, *,
              coefficient0_per_m: float = 1.) -> RowQuery:
        r"""Order 1 of the source :math:`[u_1, u_2]` in canonical time bins (step 3).

        Parameters
        ----------
        u_low_m, u_high_m : float
            :math:`u_1 \le u_2`, inside the cells, m.
        tau_edges_ns : (M' + 1,) array
            Bin edges in :math:`\tau`, increasing, inside the stored window, ns.
        coefficient0_per_m : float
            :math:`c_0` of the source, photon nm/m.

        Returns
        -------
        RowQuery

        Example
        -------
        >>> row = TrackFirstPrimitive(u_edges_m=np.array([0.0, 1.0, 2.0]), tau_edges_ns=np.array([0.0, 1.0, 2.0]),
        ...                           charge_cells=np.array([2.0, 1.0]), bins_cells=np.array([[2.0, 0.0], [0.5, 0.5]]),
        ...                           speed_m_per_ns=0.3, metadata={})
        >>> row.query(0.5, 1.5, np.array([0.0, 1.0, 2.0]))
        RowQuery(charge_pe=1.5, bins_pe=array([1.25, 0.25]))
        """
        u_1_m, u_2_m = float(u_low_m), float(u_high_m)
        query_tau_ns = np.asarray(tau_edges_ns, float)
        c0_per_m = float(coefficient0_per_m)
        self._check_query(u_1_m=u_1_m, u_2_m=u_2_m, c0_per_m=c0_per_m, query_tau_ns=query_tau_ns)
        # q = Q_L(u_2) - Q_L(u_1) or Q_R(u_1) - Q_R(u_2)
        charge = self._interval(u_1_m=u_1_m, u_2_m=u_2_m, left=self.charge_left, right=self.charge_right)
        # the same difference of C, read at the query edges by linear interpolation in tau
        cdf = self._interval(u_1_m=u_1_m, u_2_m=u_2_m, left=self.cdf_left, right=self.cdf_right)
        bins = np.diff(np.interp(query_tau_ns, self.tau_edges_ns, cdf))
        # only roundoff is clipped: the cells were checked on construction
        return RowQuery(charge_pe=float(max(charge, 0.) * c0_per_m), bins_pe=np.maximum(bins, 0.) * c0_per_m)

    def _check_query(self, *, u_1_m: float, u_2_m: float, c0_per_m: float, query_tau_ns: np.ndarray) -> None:
        """Reject a source interval or time edges outside the row, and an invalid :math:`c_0`."""
        if (not np.isfinite([u_1_m, u_2_m, c0_per_m]).all() or c0_per_m < 0 or u_2_m < u_1_m
                or u_1_m < self.u_edges_m[0] or u_2_m > self.u_edges_m[-1]):
            raise ValueError("source interval outside row or invalid density")
        if (query_tau_ns.ndim != 1 or len(query_tau_ns) < 2 or not np.isfinite(query_tau_ns).all()
                or np.any(np.diff(query_tau_ns) <= 0) or query_tau_ns[0] < self.tau_edges_ns[0]
                or query_tau_ns[-1] > self.tau_edges_ns[-1]):
            raise ValueError("time edges outside row or not strictly increasing")

    def segment(self, z_receiver_from_start_m: float, length_m: float, start_ns: float,
                absolute_edges_ns: np.ndarray, *, coefficient0_per_m: float = 1.) -> RowQuery:
        r"""Order 1 of a piece in absolute time bins (step 4).

        .. math::
            u \in [z - L, z], \qquad \tau = t - t_0 - z/v .

        Parameters
        ----------
        z_receiver_from_start_m : float
            :math:`z`, m.
        length_m : float
            :math:`L \ge 0`, m.
        start_ns : float
            :math:`t_0`, ns.
        absolute_edges_ns : (M' + 1,) array
            Bin edges :math:`t`, ns.
        coefficient0_per_m : float
            :math:`c_0`, photon nm/m.

        Returns
        -------
        RowQuery

        Example
        -------
        >>> row = TrackFirstPrimitive(u_edges_m=np.array([0.0, 1.0, 2.0]), tau_edges_ns=np.array([0.0, 1.0, 2.0]),
        ...                           charge_cells=np.array([2.0, 1.0]), bins_cells=np.array([[2.0, 0.0], [0.5, 0.5]]),
        ...                           speed_m_per_ns=0.25, metadata={})
        >>> row.segment(2.0, 1.0, 10.0, np.array([18.0, 20.0]), coefficient0_per_m=2.0).charge_pe
        2.0
        """
        z, length, t0 = map(float, (z_receiver_from_start_m, length_m, start_ns))
        if not np.isfinite([z, length, t0]).all() or length < 0:
            raise ValueError("finite segment geometry and nonnegative length required")
        tau = np.asarray(absolute_edges_ns, float) - t0 - z / self.speed_m_per_ns
        return self.query(z - length, z, tau, coefficient0_per_m=coefficient0_per_m)

    def _interval(self, *, u_1_m: float, u_2_m: float, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Difference of the left or the right prefixes over [u_1, u_2] (step 3)."""
        def at(u_m: float, prefix: np.ndarray) -> np.ndarray:
            """A prefix table at ``u_m``, linear in u inside a cell."""
            cell = np.searchsorted(self.u_edges_m, u_m, side="right") - 1
            cell = np.clip(cell, 0, len(self.u_edges_m) - 2)
            weight = (u_m - self.u_edges_m[cell]) / (self.u_edges_m[cell + 1] - self.u_edges_m[cell])
            return (1 - weight) * prefix[cell] + weight * prefix[cell + 1]
        # the pair of smaller magnitudes cancels less; no accuracy is
        # certified for very weak intervals
        left_1, left_2 = at(u_1_m, left), at(u_2_m, left)
        right_1, right_2 = at(u_1_m, right), at(u_2_m, right)
        return np.where(abs(left_1) + abs(left_2) <= abs(right_1) + abs(right_2),
                        left_2 - left_1, right_1 - right_2)


def cell_element(u_low_m: float, u_high_m: float, *, beta: float, speed_m_per_ns: float
                 ) -> SpectralLightElements:
    r"""The source cell :math:`[u_k, u_{k+1}]` as one element of :math:`c_0 = \ell` photon nm/m (step 1c).

    From :math:`(0, 0, -u_{k+1})` along :math:`+\hat z`, :math:`c_0 = \ell \cdot (1` photon nm/m :math:`)`,
    :math:`c_2 = -\ell/\beta^2`, emitting from :math:`-u_{k+1}/v` to
    :math:`-u_k/v`.

    Parameters
    ----------
    u_low_m, u_high_m : float
        :math:`u_k < u_{k+1}`, m.
    beta : float
        :math:`\beta`.
    speed_m_per_ns : float
        :math:`v`, m/ns.

    Returns
    -------
    lighthit.sources.SpectralLightElements
        One element, ``cone_model="spectral"``.

    Example
    -------
    >>> cell = cell_element(1.0, 3.0, beta=1.0, speed_m_per_ns=0.25)
    >>> cell.start_m[0], float(cell.length_m[0]), float(cell.start_ns[0]), float(cell.end_ns[0])
    (array([ 0.,  0., -3.]), 2.0, -12.0, -4.0)
    """
    length = u_high_m - u_low_m
    return SpectralLightElements(start_m=np.array([[0., 0., -u_high_m]]), direction=np.array([[0., 0., 1.]]),
                                 length_m=np.array([length]), coefficient0=np.array([length]),
                                 coefficient2=np.array([-length / beta ** 2]), beta=np.array([beta]),
                                 start_ns=np.array([-u_high_m / speed_m_per_ns]),
                                 end_ns=np.array([-u_low_m / speed_m_per_ns]), row_index=np.array([0]),
                                 uid=np.array([0]), cone_model="spectral")


@dataclass(frozen=True)
class RowParameters:
    r"""The checked inputs of one row (step 1a).

    Attributes
    ----------
    rho_m : float
        :math:`\rho > 0`, m.
    beta : float
        :math:`0 < \beta \le 1`.
    speed_m_per_ns : float
        :math:`v > 0`, m/ns.
    orientations : (P, 3) array
        Unit looks :math:`\hat n`.
    """
    rho_m: float
    beta: float
    speed_m_per_ns: float
    orientations: np.ndarray


@dataclass(frozen=True)
class CellIntegrals:
    r"""Order 1 of every source cell at every look, and what the loop cost (step 1c).

    Attributes
    ----------
    charge_pe : (K, P) array
        :math:`q_k` at each look, pe.
    bins_pe : (K, P, M) array
        :math:`b_{km}` at each look, pe; negative only by roundoff, before
        :func:`clip_negative_roundoff`.
    workers : int
        Threads used.
    wall_s, cpu_s : float
        Wall and CPU time of the loop over the cells, s.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    workers: int
    wall_s: float
    cpu_s: float


@dataclass(frozen=True)
class TimedCells:
    """The results of a loop over the source cells and what it cost (step 1c).

    Attributes
    ----------
    results : list
        One result per cell, in the order of the cells.
    workers : int
        Threads used.
    wall_s, cpu_s : float
        Wall and CPU time of the loop, s.
    """
    results: list
    workers: int
    wall_s: float
    cpu_s: float


@dataclass(frozen=True)
class RoundoffClip:
    r"""The bins with their negative roundoff set to zero (step 1d).

    Attributes
    ----------
    bins_pe : (K, P, M) array
        :math:`b_{km} \ge 0`, pe.
    mass_removed_pe : float
        :math:`-\sum \min(b_{km}, 0)`, pe.
    bins_clipped : int
        Number of bins that were negative.
    """
    bins_pe: np.ndarray
    mass_removed_pe: float
    bins_clipped: int


def check_row_parameters(*, rho_m: float, beta: float, speed_m_per_ns: float,
                         orientations: np.ndarray) -> RowParameters:
    r"""Check :math:`\rho > 0`, :math:`0 < \beta \le 1`, :math:`v > 0` and unit looks (step 1a).

    Parameters
    ----------
    rho_m, beta, speed_m_per_ns : float
        :math:`\rho`, :math:`\beta`, :math:`v`.
    orientations : (P, 3) array_like
        Looks :math:`\hat n`.

    Returns
    -------
    RowParameters

    Example
    -------
    >>> check_row_parameters(rho_m=3.0, beta=1.0, speed_m_per_ns=0.3, orientations=[[0.0, 0.0, 1.0]]).rho_m
    3.0
    >>> check_row_parameters(rho_m=3.0, beta=1.5, speed_m_per_ns=0.3, orientations=[[0.0, 0.0, 1.0]])
    Traceback (most recent call last):
    ...
    ValueError: valid rho, beta, speed and unit OM orientation required
    """
    rho, beta, speed = map(float, (rho_m, beta, speed_m_per_ns))
    directions = np.asarray(orientations, float)
    if (not np.isfinite([rho, beta, speed]).all() or rho <= 0 or not 0 < beta <= 1 or speed <= 0
            or directions.ndim != 2 or directions.shape[1] != 3 or not len(directions)
            or not np.isfinite(directions).all()
            or not np.all(unit_looks(directions))):
        raise ValueError("valid rho, beta, speed and unit OM orientation required")
    return RowParameters(rho_m=rho, beta=beta, speed_m_per_ns=speed, orientations=directions)


def check_row_grid(kernel: TransportKernel, *, u_edges_m: np.ndarray, tau_edges_ns: np.ndarray,
                   speed_m_per_ns: float) -> None:
    r"""Check the edges, :math:`\tau_0 \le 0` and :math:`v > c/n_g` before the expensive cells (step 1a).

    No photon arrives before :math:`\tau = 0` only when the emission clock is
    faster than light in the medium, :math:`v > c/n_g` for every group index
    :math:`n_g`; the builder needs that and :math:`\tau_0 \le 0` to anchor
    its CDF.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Its medium gives the group indices.
    u_edges_m, tau_edges_ns : (K + 1,), (M + 1,) arrays
        :math:`u_k` (m) and :math:`\tau_m` (ns).
    speed_m_per_ns : float
        :math:`v`, m/ns.

    Example
    -------
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.2, 0.0, 0.0]])
    >>> check_row_grid(kernel, u_edges_m=np.array([3.0, 3.4]), tau_edges_ns=np.array([0.0, 4.0]),
    ...                speed_m_per_ns=0.1)
    Traceback (most recent call last):
    ...
    ValueError: emission speed must exceed every photon group velocity
    """
    check_edges(u_edges_m, tau_edges_ns)
    if tau_edges_ns[0] > 0:
        raise ValueError("builder needs tau start <=0 to anchor its arrival CDF")
    check_speed_above_group_speeds(kernel, speed_m_per_ns=speed_m_per_ns)


def check_speed_above_group_speeds(kernel: TransportKernel, *, speed_m_per_ns: float) -> None:
    r"""Raise unless :math:`v > c/n_g` for every group index :math:`n_g` of the medium.

    The fastest light has the smallest :math:`n_g`, so it is enough to test
    :math:`v > c/\min n_g`.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Its medium gives the group indices.
    speed_m_per_ns : float
        :math:`v`, m/ns.

    Example
    -------
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.2, 0.0, 0.0]])
    >>> check_speed_above_group_speeds(kernel, speed_m_per_ns=C_VACUUM_M_PER_NS)
    >>> check_speed_above_group_speeds(kernel, speed_m_per_ns=0.1)
    Traceback (most recent call last):
    ...
    ValueError: emission speed must exceed every photon group velocity
    """
    fastest_photon_m_per_ns = C_VACUUM_M_PER_NS / kernel.medium.group_index.min()
    if speed_m_per_ns <= fastest_photon_m_per_ns:
        raise ValueError("emission speed must exceed every photon group velocity")


def check_time_window_start(kernel: TransportKernel, *, rho_m: float, speed_m_per_ns: float,
                            tau_edges_ns: np.ndarray) -> None:
    r"""Raise if :math:`\tau_0 > \tau_{min}`: light before :math:`\tau_0` would fall in no bin (step 1a).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Its medium and receiver contract give :math:`\tau_{min}`.
    rho_m : float
        :math:`\rho`, m.
    speed_m_per_ns : float
        :math:`v`, above every group speed, m/ns.
    tau_edges_ns : (M + 1,) array
        :math:`\tau_m`, ns.

    Example
    -------
    At :math:`\rho = 0.25` m the glass front comes before :math:`\tau = 0`:

    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.2, 0.0, 0.0]])
    >>> check_time_window_start(kernel, rho_m=0.25, speed_m_per_ns=C_VACUUM_M_PER_NS,
    ...                         tau_edges_ns=np.array([-100.0, 4.0]))
    >>> check_time_window_start(kernel, rho_m=0.25, speed_m_per_ns=C_VACUUM_M_PER_NS,
    ...                         tau_edges_ns=np.array([0.0, 4.0]))
    Traceback (most recent call last):
    ...
    ValueError: builder needs tau start at or before the earliest arrival at the glass
    """
    if tau_edges_ns[0] > earliest_glass_arrival_ns(kernel, rho_m=rho_m, speed_m_per_ns=speed_m_per_ns):
        raise ValueError("builder needs tau start at or before the earliest arrival at the glass")


def earliest_glass_arrival_ns(kernel: TransportKernel, *, rho_m: float, speed_m_per_ns: float) -> float:
    r"""A lower bound of the arrival time at the glass of any light of the row, :math:`\tau_{min}`, ns (step 1a).

    The emitter at :math:`u` reaches the glass sphere of radius :math:`R`
    no earlier than :math:`-u/v + (\sqrt{\rho^2 + u^2} - R)\,n_g/c`; its
    minimum over :math:`u` is

    .. math::
        f(n_g) = \rho\sqrt{n_g^2/c^2 - 1/v^2} - R\,n_g/c ,

    for :math:`v > c/n_g`. :math:`f` is concave in :math:`n_g`
    (:math:`d^2\sqrt{n_g^2/c^2 - 1/v^2}/dn_g^2 < 0`), so its smallest
    value over the group indices of the medium is at the smallest or the
    largest one.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Its medium gives the group indices, its receiver contract :math:`R`.
    rho_m : float
        :math:`\rho`, m.
    speed_m_per_ns : float
        :math:`v`, above every group speed, m/ns; otherwise ``ValueError``.

    Returns
    -------
    float
        :math:`\tau_{min}`, ns.

    Example
    -------
    At :math:`\rho = R` the glass front comes before :math:`\tau = 0`:

    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.2, 0.0, 0.0]])
    >>> radius_m = kernel.receiver_contract()["radius_m"]
    >>> bool(earliest_glass_arrival_ns(kernel, rho_m=radius_m, speed_m_per_ns=C_VACUUM_M_PER_NS) < 0)
    True
    """
    group_index = np.asarray(kernel.medium.group_index, float)
    radius_m = float(kernel.receiver_contract()["radius_m"])
    check_speed_above_group_speeds(kernel, speed_m_per_ns=speed_m_per_ns)
    ends = np.array([group_index.min(), group_index.max()])
    fronts = (rho_m * np.sqrt((ends / C_VACUUM_M_PER_NS) ** 2 - 1 / speed_m_per_ns ** 2)
              - radius_m * ends / C_VACUUM_M_PER_NS)
    return float(fronts.min())


def kernel_at_row(kernel: TransportKernel, *, rho_m: float, orientations: np.ndarray, tau_edges_ns: np.ndarray,
                  spectral_order: int) -> TransportKernel:
    r"""A copy of ``kernel`` with the OMs at :math:`(\rho, 0, 0)` looking along ``orientations`` (step 1b).

    The copy counts light in the bins :math:`\tau_m` and uses the spectral
    rule of the primary muon.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Medium, OM response and glass tables.
    rho_m : float
        :math:`\rho`, m.
    orientations : (P, 3) array
        Looks :math:`\hat n`.
    tau_edges_ns : (M + 1,) array
        :math:`\tau_m`, ns.
    spectral_order : int
        :math:`p` of :func:`lighthit.muon.optics_contract.primary_spectral_quadrature`.

    Returns
    -------
    lighthit.transport.TransportKernel
        The original kernel is not changed.

    Example
    -------
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.2, 0.0, 0.0]])
    >>> kernel.detector.spectral_efficiency.wavelength_knots_nm = np.empty(0)
    >>> local = kernel_at_row(kernel, rho_m=5.0, orientations=np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
    ...                       tau_edges_ns=np.array([0.0, 4.0]), spectral_order=PRIMARY_SPECTRAL_ORDER)
    >>> local.detector.positions_m.tolist()
    [[5.0, 0.0, 0.0], [5.0, 0.0, 0.0]]
    """
    from ..receiver import SphereSurface
    from .optics_contract import primary_spectral_quadrature
    count = len(orientations)
    local = copy(kernel)
    detector = kernel.detector
    local.detector = replace(
        detector, positions_m=np.tile([rho_m, 0., 0.], (count, 1)), orientations=orientations,
        effective_area_m2=np.repeat(detector.effective_area_m2[:1], count),
        receiver_surface=SphereSurface(kernel.receiver_contract()["radius_m"]),
        identifiers={key: np.repeat(value[:1], count, axis=0) for key, value in detector.identifiers.items()})
    local.config = replace(kernel.config, relative_time_edges_ns=tau_edges_ns)
    local.wavelength = primary_spectral_quadrature(kernel.medium, detector, order=spectral_order,
                                                   wavelength_range_nm=kernel.config.wavelength_range_nm)
    return local


def check_workers(workers: int) -> int:
    """The worker count as a positive ``int`` (step 1a).

    Parameters
    ----------
    workers : int
        Threads over the cells.

    Returns
    -------
    int

    Example
    -------
    >>> check_workers(np.int64(2))
    2
    >>> check_workers(True)
    Traceback (most recent call last):
    ...
    ValueError: positive integer worker count required
    """
    if isinstance(workers, (bool, np.bool_)) or not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("positive integer worker count required")
    return int(workers)


def prepare_shared_tables(local: TransportKernel) -> None:
    """Compute and cache the acceptance and the glass geometry before the threads start (step 1b).

    The threads over the cells share these tables read-only; building them
    inside a thread would race.

    Parameters
    ----------
    local : lighthit.transport.TransportKernel
        The kernel of the row, from :func:`kernel_at_row`.
    """
    from ..receiver_segment import geometry_for
    local.acceptance()
    geometry_for(local)


def cell_integrals(local: TransportKernel, *, u_edges_m: np.ndarray, beta: float, speed_m_per_ns: float,
                   config: PromptConfig, workers: int,
                   progress: Callable[[int, int], None] | None = None) -> CellIntegrals:
    r"""Order 1 :math:`q_k` and :math:`b_{km}` of every source cell at every look (step 1c).

    Parameters
    ----------
    local : lighthit.transport.TransportKernel
        The kernel of the row, from :func:`kernel_at_row`, with its tables
        prepared by :func:`prepare_shared_tables`.
    u_edges_m : (K + 1,) array
        :math:`u_k`, m.
    beta, speed_m_per_ns : float
        :math:`\beta`, :math:`v`.
    config : lighthit.prompt.PromptConfig
        Settings of order 1.
    workers : int
        Threads; the first cell runs alone first, so the compiled kernels
        are ready before the threads start.
    progress : callable, optional
        Called as ``progress(cells done, cells)``.

    Returns
    -------
    CellIntegrals
    """
    from .muon_integral import Order1Integrals, order1_integrals
    count = len(local.detector.orientations)

    def cell(bounds: tuple[float, float]) -> Order1Integrals:
        """q_k and b_km of one cell at every look."""
        u_k_m, u_k1_m = bounds
        source = cell_element(u_k_m, u_k1_m, beta=beta, speed_m_per_ns=speed_m_per_ns)
        return order1_integrals(local, source, time_origin_ns=np.zeros(count), config=config)

    cells = list(zip(u_edges_m[:-1], u_edges_m[1:]))
    timed = map_cells_timed(cell, cells, workers=workers, progress=progress)
    return CellIntegrals(charge_pe=np.asarray([integrals.charge_pe for integrals in timed.results]),
                         bins_pe=np.asarray([integrals.bins_pe for integrals in timed.results]),
                         workers=timed.workers, wall_s=timed.wall_s, cpu_s=timed.cpu_s)


def map_cells_timed(cell: Callable[[tuple[float, float]], Any], cells: list[tuple[float, float]], *, workers: int,
                    progress: Callable[[int, int], None] | None = None) -> TimedCells:
    """Run ``cell`` over the source cells, in order, on threads, with the wall and CPU time.

    The first cell runs alone, so the compiled kernels are ready before the
    threads start; ``workers`` is capped at the number of cells.

    Parameters
    ----------
    cell : callable
        One source cell ``(u_k, u_k+1)`` to its result.
    cells : list of (float, float)
        The cells, m.
    workers : int
        Threads.
    progress : callable, optional
        Called as ``progress(cells done, cells)``.

    Returns
    -------
    TimedCells

    Example
    -------
    >>> timed = map_cells_timed(lambda bounds: bounds[1] - bounds[0], [(0.0, 1.0), (1.0, 3.0)], workers=2)
    >>> timed.results, timed.workers
    ([1.0, 2.0], 2)
    """
    workers = min(workers, len(cells))
    results = []
    started_s, started_cpu_s = perf_counter(), process_time()

    def collect(batch) -> None:
        """Append the results in the order of the cells and report the progress."""
        for result in batch:
            results.append(result)
            if progress is not None:
                progress(len(results), len(cells))

    if workers == 1:
        collect(map(cell, cells))
    else:
        collect([cell(cells[0])])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            collect(pool.map(cell, cells[1:]))
    return TimedCells(results=results, workers=workers, wall_s=perf_counter() - started_s,
                      cpu_s=process_time() - started_cpu_s)


def clip_negative_roundoff(charge_pe: np.ndarray, bins_pe: np.ndarray) -> RoundoffClip:
    r"""Set a negative bin to 0 while it is roundoff, :math:`b_{km} \ge -N\epsilon q_k`, else raise (step 1d).

    Here :math:`N` is :data:`NEGATIVE_ROUNDOFF_ULPS`; for :math:`q_k = 0` the
    scale is the smallest positive normal double.

    Parameters
    ----------
    charge_pe : (K, P) array
        :math:`q_k`, pe.
    bins_pe : (K, P, M) array
        :math:`b_{km}`, pe.

    Returns
    -------
    RoundoffClip

    Example
    -------
    A bin of :math:`-10^{-17}` in a cell of charge 1 is roundoff (:math:`N\epsilon \approx 10^{-13}`):

    >>> clip = clip_negative_roundoff(np.array([[1.0]]), np.array([[[0.5, -1e-17]]]))
    >>> clip.bins_pe.tolist(), clip.mass_removed_pe, clip.bins_clipped
    ([[[0.5, 0.0]]], 1e-17, 1)
    >>> clip_negative_roundoff(np.array([[1.0]]), np.array([[[0.5, -1e-3]]]))
    Traceback (most recent call last):
    ...
    ValueError: direct first-order quadrature has negative bins beyond roundoff: min=-0.001, total negative=0.001, worst relative=-0.001
    """
    tiny = np.finfo(float).tiny
    tolerance = NEGATIVE_ROUNDOFF_ULPS * np.finfo(float).eps * np.maximum(charge_pe[:, :, None], tiny)
    if np.any(bins_pe < -tolerance):
        raise ValueError("direct first-order quadrature has negative bins beyond roundoff: "
                         f"min={bins_pe.min():.6g}, total negative={-np.minimum(bins_pe, 0).sum():.6g}, "
                         f"worst relative={np.min(bins_pe / np.maximum(charge_pe[:, :, None], tiny)):.6g}")
    return RoundoffClip(bins_pe=np.maximum(bins_pe, 0.), mass_removed_pe=float(-np.minimum(bins_pe, 0).sum()),
                        bins_clipped=int(np.count_nonzero(bins_pe < 0)))


def row_metadata(*, kernel: TransportKernel, local: TransportKernel, parameters: RowParameters,
                 integrals: CellIntegrals, clip: RoundoffClip, u_edges_m: np.ndarray, tau_edges_ns: np.ndarray,
                 spectral_order: int) -> dict:
    """How the row was built: the record stored with every :class:`TrackFirstPrimitive`.

    Parameters
    ----------
    kernel, local : lighthit.transport.TransportKernel
        The kernel given to the builder and the kernel of the row.
    parameters : RowParameters
        The checked inputs.
    integrals : CellIntegrals
        The cells, with their timers and worker count.
    clip : RoundoffClip
        The roundoff that was set to 0.
    u_edges_m, tau_edges_ns : arrays
        Source and time edges.
    spectral_order : int
        Order of the spectral rule.

    Returns
    -------
    dict
    """
    return {
        **dict(rho_m=parameters.rho_m, beta=parameters.beta, batch_orientations=len(parameters.orientations),
               spectral_nodes=len(local.wavelength.wavelength_nm), spectral_order=spectral_order,
               build_wall_s=integrals.wall_s, build_cpu_s=integrals.cpu_s, build_workers=integrals.workers,
               orientation_specific=True, rho_interpolation=False, truncated_source=False,
               source_coverage_m=[float(u_edges_m[0]), float(u_edges_m[-1])],
               time_coverage_ns=[float(tau_edges_ns[0]), float(tau_edges_ns[-1])],
               source_interpolation="piecewise constant; cumulative linear",
               time_interpolation="piecewise linear cumulative", certified_accuracy=False),
        "receiver_contract": kernel.receiver_contract(),
        "negative_roundoff_mass_removed": clip.mass_removed_pe,
        "negative_roundoff_bins": clip.bins_clipped}


def build_track_first_rows(kernel: TransportKernel, *, rho_m: float, orientations: np.ndarray, beta: float,
                           speed_m_per_ns: float, u_edges_m: np.ndarray, tau_edges_ns: np.ndarray,
                           spectral_order: int = PRIMARY_SPECTRAL_ORDER, prompt_config: PromptConfig | None = None,
                           progress: Callable[[int, int], None] | None = None,
                           workers: int = 1) -> list[TrackFirstPrimitive]:
    r"""Rows of one :math:`\rho` for several looks, from the direct order-1 integral (steps 1a-1e).

    One element per source cell, the order-1 integral at OMs at
    :math:`(\rho, 0, 0)`, one row per look.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Medium, OM response (efficiency, acceptance, area of the first OM)
        and glass tables of order 1.
    rho_m : float
        :math:`\rho > 0`, m.
    orientations : (P, 3) array
        Unit looks :math:`\hat n` of the OMs.
    beta : float
        :math:`0 < \beta \le 1`.
    speed_m_per_ns : float
        :math:`v`, above every group speed of the medium, m/ns.
    u_edges_m : (K + 1,) array
        :math:`u_k`, m.
    tau_edges_ns : (M + 1,) array
        :math:`\tau_m` with :math:`\tau_0 \le 0` and :math:`\tau_0` at or
        before the earliest arrival at the glass
        (:func:`earliest_glass_arrival_ns`), ns.
    spectral_order : int
        :math:`p` of :func:`lighthit.muon.optics_contract.primary_spectral_quadrature`.
    prompt_config : lighthit.prompt.PromptConfig, optional
        Settings of order 1; the segment algorithm without screen if omitted.
    progress : callable, optional
        Called as ``progress(cells done, cells)``.
    workers : int
        Threads over the cells; the first cell runs alone first, so the
        compiled kernels are ready before the threads start.

    Returns
    -------
    list of TrackFirstPrimitive
        One row per look; ``metadata`` records the build.

    Notes
    -----
    A negative bin above :math:`-` :data:`NEGATIVE_ROUNDOFF_ULPS`
    :math:`\epsilon q_k` is set to 0 (``metadata["negative_roundoff_mass_removed"]``);
    a larger one raises.

    Example
    -------
    One cell of 0.4 m at 3.2 m from an OM looking back along the track. The
    spectral rule refuses an efficiency without declared breakpoints
    (``wavelength_knots_nm``); an empty list declares that the efficiency of
    the example kernel has none. No light arrives before
    :math:`\tau_\text{min} = \rho\sqrt{n_g^2/c^2 - 1/v^2} - R n_g/c` (with
    the smallest :math:`n_g`), so every bin that ends before it is empty:

    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.2, 0.0, 0.0]])
    >>> kernel.detector.spectral_efficiency.wavelength_knots_nm = np.empty(0)
    >>> (row,) = build_track_first_rows(kernel, rho_m=3.2, orientations=[[0.0, 0.0, -1.0]], beta=1.0,
    ...                                 speed_m_per_ns=C_VACUUM_M_PER_NS, u_edges_m=[3.0, 3.4],
    ...                                 tau_edges_ns=np.arange(0.0, 41.0, 4.0))
    >>> bool(row.charge_cells[0] > 0), bool(row.bins_cells.sum() <= row.charge_cells[0])
    (True, True)
    >>> n_group = kernel.medium.group_index.min()
    >>> radius_m = kernel.receiver_contract()["radius_m"]
    >>> tau_min_ns = 3.2 * np.sqrt(n_group**2 / C_VACUUM_M_PER_NS**2 - 1 / C_VACUUM_M_PER_NS**2) \
    ...     - radius_m * n_group / C_VACUUM_M_PER_NS
    >>> before = row.tau_edges_ns[1:] <= tau_min_ns
    >>> bool(before.any()), bool((row.bins_cells[0][before] == 0).all())
    (True, True)
    """
    from ..prompt import PromptConfig
    # 1a. inputs and the time window
    parameters = check_row_parameters(rho_m=rho_m, beta=beta, speed_m_per_ns=speed_m_per_ns,
                                      orientations=orientations)
    u_edges_m, tau_edges_ns = np.asarray(u_edges_m, float), np.asarray(tau_edges_ns, float)
    check_row_grid(kernel, u_edges_m=u_edges_m, tau_edges_ns=tau_edges_ns, speed_m_per_ns=parameters.speed_m_per_ns)
    check_time_window_start(kernel, rho_m=parameters.rho_m, speed_m_per_ns=parameters.speed_m_per_ns,
                            tau_edges_ns=tau_edges_ns)
    workers = check_workers(workers)
    config = prompt_config or PromptConfig(element_method="segment", screen=False)
    # 1b. OMs at (rho, 0, 0) with the looks, the primary spectral rule, bins tau_m
    local = kernel_at_row(kernel, rho_m=parameters.rho_m, orientations=parameters.orientations,
                          tau_edges_ns=tau_edges_ns, spectral_order=spectral_order)
    prepare_shared_tables(local)
    # 1c. q_k and b_km of every cell at every look
    integrals = cell_integrals(local, u_edges_m=u_edges_m, beta=parameters.beta,
                               speed_m_per_ns=parameters.speed_m_per_ns, config=config, workers=workers,
                               progress=progress)
    # 1d. negative bins: roundoff down to -N eps q_k, else an error
    clip = clip_negative_roundoff(integrals.charge_pe, integrals.bins_pe)
    metadata = row_metadata(kernel=kernel, local=local, parameters=parameters, integrals=integrals, clip=clip,
                            u_edges_m=u_edges_m, tau_edges_ns=tau_edges_ns, spectral_order=spectral_order)
    # 1e. one row per look; the prefixes of step 2 are built by the constructor
    return [TrackFirstPrimitive(u_edges_m=u_edges_m, tau_edges_ns=tau_edges_ns,
                                charge_cells=integrals.charge_pe[:, i], bins_cells=clip.bins_pe[:, i, :],
                                speed_m_per_ns=parameters.speed_m_per_ns,
                                metadata={**metadata, "orientation": parameters.orientations[i].tolist()})
            for i in range(len(parameters.orientations))]
