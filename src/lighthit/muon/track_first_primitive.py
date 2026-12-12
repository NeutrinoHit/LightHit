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
for many :math:`\rho` and ten looks.

Notation
--------
=========================  ===================================  ==========
symbol                     name in the code                     unit
=========================  ===================================  ==========
:math:`\rho`               distance of the OM centre from the   m
                           line of the track (``rho_m``)
:math:`\hat n`             look of the OM in the frame          1
                           :math:`(\hat e_\rho, \hat e_\perp,
                           \hat e_z)` of the track
:math:`v`                  emission clock speed                 m/ns
                           (``speed_m_per_ns``)
:math:`\beta`              velocity of the cone                 1
:math:`u`                  position of the emitter before the   m
                           OM along the track: the emitter is
                           at :math:`(0, 0, -u)`, the OM at
                           :math:`(\rho, 0, 0)`
:math:`\tau`               canonical time: the emitter at       ns
                           :math:`u` emits at :math:`-u/v`
:math:`u_k,\ \tau_m`       cell and time edges                  m, ns
:math:`q_k`                order 1 of cell :math:`k` at one     pe
                           photon-nm of :math:`c_0` per metre
:math:`b_{km}`             its time bins                        pe
:math:`Q_L(u),\ Q_R(u)`    charge of the source before and      pe
                           after :math:`u`
:math:`C_L(u, \tau_m),\    cumulative time CDFs of the same     pe
C_R(u, \tau_m)`            parts
:math:`z,\ L,\ t_0`        coordinate of the OM from the        m, m, ns
                           start of a piece, its length, its
                           start time
=========================  ===================================  ==========

Method
------
1. **Cells** (:func:`build_track_first_rows`): the source cell
   :math:`[u_k, u_{k+1}]` is one element from :math:`(0, 0, -u_{k+1})`
   along :math:`+\hat z`, of length :math:`\ell = u_{k+1} - u_k`, with
   :math:`c_0 = \ell` (one per metre), :math:`c_2 = -\ell/\beta^2`, emitting
   from :math:`-u_{k+1}/v` to :math:`-u_k/v`. Its order 1 at OMs at
   :math:`(\rho, 0, 0)` with the looks :math:`\hat n` is
   :func:`lighthit.muon.muon_integral.order1_integrals` on the spectral rule
   of :func:`lighthit.muon.optics_contract.primary_spectral_quadrature`,
   with the bins :math:`\tau_m` and the clock origin 0: :math:`q_k` and
   :math:`b_{km}`. For :math:`v` above every group speed :math:`c/n_g` no
   photon arrives before :math:`\tau = 0`: the arrival time
   :math:`-u/v + \sqrt{\rho^2 + u^2}\,n_g/c` has the minimum
   :math:`\rho\sqrt{n_g^2/c^2 - 1/v^2} > 0`. So :math:`\tau_0 \le 0` holds
   the whole CDF.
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
from typing import TYPE_CHECKING, Callable, NamedTuple

import numpy as np

from ..constants import C_VACUUM_M_PER_NS
from ..sources import SpectralLightElements
from .optics_contract import PRIMARY_SPECTRAL_ORDER

if TYPE_CHECKING:
    from ..prompt import PromptConfig
    from ..transport import TransportKernel

__all__ = ["RowQuery", "TrackFirstPrimitive", "cell_element", "build_track_first_rows", "unit_looks",
           "NEGATIVE_ROUNDOFF_ULPS", "WINDOW_CHARGE_RTOL", "WINDOW_CHARGE_ATOL_PE", "UNIT_LOOK_RTOL",
           "UNIT_LOOK_ATOL"]

#: A negative time bin of a cell is roundoff of the order-1 quadrature while
#: it is above :math:`-N\epsilon q_k` (:math:`\epsilon` the double
#: precision); then it is set to 0, else the build raises. Not measured: the
#: smallest :math:`N` that accepts every cell of the bundle atlas needs its
#: build (``docs/muon-primary.md``, "Numbers to measure").
NEGATIVE_ROUNDOFF_ULPS = 512

#: Tolerance of :math:`\sum_m b_{km} \le q_k` (step 2), relative to
#: :math:`q_k`. The window charge of a cell cannot exceed its all-time
#: charge; the roundoff of the sum of :math:`M` nonnegative bins is at most
#: :math:`(M - 1)\epsilon/2` of the sum (:math:`1.1\times 10^{-14}` for
#: :math:`M = 100`). The bins and the charge are two results of one
#: order-1 quadrature, whose own difference is not derived; the value is
#: far above the roundoff and is listed in ``docs/muon-primary.md``,
#: "Numbers to measure".
WINDOW_CHARGE_RTOL = 1e-8

#: Absolute part of the same tolerance, pe: a cell with :math:`q_k = 0` may
#: keep bins of this size from the roundoff of the quadrature. Not derived;
#: listed with :data:`WINDOW_CHARGE_RTOL`.
WINDOW_CHARGE_ATOL_PE = 1e-25

#: Tolerance of a look of unit length, :math:`|\,|\hat n| - 1| \le`
#: ``UNIT_LOOK_ATOL + UNIT_LOOK_RTOL`` (the defaults of ``numpy.isclose``).
#: A look normalised in single precision (error about :math:`6\times10^{-8}`)
#: passes; the monomials are of degree 3 at most, so a length error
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
        :math:`q_k \ge 0`, pe at one photon-nm of :math:`c_0` per metre.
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
        u = np.asarray(self.u_edges_m, float)
        t = np.asarray(self.tau_edges_ns, float)
        q = np.asarray(self.charge_cells, float)
        b = np.asarray(self.bins_cells, float)
        if (u.ndim != 1 or t.ndim != 1 or len(u) < 2 or len(t) < 2
                or not np.isfinite(u).all() or not np.isfinite(t).all()
                or np.any(np.diff(u) <= 0) or np.any(np.diff(t) <= 0)):
            raise ValueError("strictly increasing finite source/time edges required")
        if (q.shape != (len(u) - 1,) or b.shape != (len(u) - 1, len(t) - 1)
                or not np.isfinite(q).all() or not np.isfinite(b).all()
                or np.any(q < 0) or np.any(b < 0)):
            raise ValueError("nonnegative finite cell charge and time bins required")
        if not np.isfinite(self.speed_m_per_ns) or self.speed_m_per_ns <= 0:
            raise ValueError("positive finite emission speed required")
        if np.any(b.sum(axis=1) > q * (1 + WINDOW_CHARGE_RTOL) + WINDOW_CHARGE_ATOL_PE):
            raise ValueError("time window charge exceeds all-time charge")
        # C(u_k, tau_m) from the left and from the right, Q_L and Q_R
        cdf = np.pad(np.cumsum(b, axis=1), ((0, 0), (1, 0)))
        left = np.pad(np.cumsum(cdf, axis=0), ((1, 0), (0, 0)))
        right = np.pad(np.cumsum(cdf[::-1], axis=0)[::-1], ((0, 1), (0, 0)))
        charge_left = np.r_[0., np.cumsum(q)]
        charge_right = np.r_[np.cumsum(q[::-1])[::-1], 0.]
        for name, value in dict(u_edges_m=u.copy(), tau_edges_ns=t.copy(), charge_cells=q.copy(),
                                bins_cells=b.copy(), cdf_left=left, cdf_right=right,
                                charge_left=charge_left, charge_right=charge_right).items():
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
            :math:`c_0` per metre of the source, photons nm per m.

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
        low, high = float(u_low_m), float(u_high_m)
        t = np.asarray(tau_edges_ns, float)
        density = float(coefficient0_per_m)
        if (not np.isfinite([low, high, density]).all() or density < 0 or high < low
                or low < self.u_edges_m[0] or high > self.u_edges_m[-1]):
            raise ValueError("source interval outside row or invalid density")
        if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all()
                or np.any(np.diff(t) <= 0) or t[0] < self.tau_edges_ns[0]
                or t[-1] > self.tau_edges_ns[-1]):
            raise ValueError("time edges outside row or not strictly increasing")
        q = self._interval(low=low, high=high, left=self.charge_left, right=self.charge_right)
        cdf = self._interval(low=low, high=high, left=self.cdf_left, right=self.cdf_right)
        bins = np.diff(np.interp(t, self.tau_edges_ns, cdf))
        # only roundoff is clipped: the cells were checked on construction
        return RowQuery(charge_pe=float(max(q, 0.) * density), bins_pe=np.maximum(bins, 0.) * density)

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
            :math:`c_0` per metre, photons nm per m.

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

    def _interval(self, low: float, high: float, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Difference of the left or the right prefixes over [low, high] (step 3)."""
        def at(x: float, prefix: np.ndarray) -> np.ndarray:
            """A prefix table at ``x``, linear in u inside a cell."""
            i = np.searchsorted(self.u_edges_m, x, side="right") - 1
            i = np.clip(i, 0, len(self.u_edges_m) - 2)
            w = (x - self.u_edges_m[i]) / (self.u_edges_m[i + 1] - self.u_edges_m[i])
            return (1 - w) * prefix[i] + w * prefix[i + 1]
        # the pair of smaller magnitudes cancels less; no accuracy is
        # certified for very weak intervals
        l0, l1 = at(low, left), at(high, left)
        r0, r1 = at(low, right), at(high, right)
        return np.where(abs(l0) + abs(l1) <= abs(r0) + abs(r1), l1 - l0, r0 - r1)


def cell_element(u_low_m: float, u_high_m: float, *, beta: float, speed_m_per_ns: float
                 ) -> SpectralLightElements:
    r"""The source cell :math:`[u_k, u_{k+1}]` as one element of one photon-nm per metre (step 1).

    From :math:`(0, 0, -u_{k+1})` along :math:`+\hat z`, :math:`c_0 = \ell`,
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


def build_track_first_rows(kernel: TransportKernel, *, rho_m: float, orientations: np.ndarray, beta: float,
                           speed_m_per_ns: float, u_edges_m: np.ndarray, tau_edges_ns: np.ndarray,
                           spectral_order: int = PRIMARY_SPECTRAL_ORDER, prompt_config: PromptConfig | None = None,
                           progress: Callable[[int, int], None] | None = None,
                           workers: int = 1) -> list[TrackFirstPrimitive]:
    r"""Rows of one :math:`\rho` for several looks, from the direct order-1 integral (step 1).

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
        :math:`\tau_m` with :math:`\tau_0 \le 0`, ns.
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
    One cell of 0.4 m at 3.2 m from an OM looking back along the track:

    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.2, 0.0, 0.0]])
    >>> kernel.detector.spectral_efficiency.wavelength_knots_nm = np.empty(0)
    >>> (row,) = build_track_first_rows(kernel, rho_m=3.2, orientations=[[0.0, 0.0, -1.0]], beta=1.0,
    ...                                 speed_m_per_ns=C_VACUUM_M_PER_NS, u_edges_m=[3.0, 3.4],
    ...                                 tau_edges_ns=np.arange(0.0, 41.0, 4.0))
    >>> bool(row.charge_cells[0] > 0), bool(row.bins_cells.sum() <= row.charge_cells[0])
    (True, True)
    """
    from ..prompt import PromptConfig
    from ..receiver import SphereSurface
    from ..receiver_segment import geometry_for
    from .muon_integral import Order1Integrals, order1_integrals
    from .optics_contract import primary_spectral_quadrature
    u, t = np.asarray(u_edges_m, float), np.asarray(tau_edges_ns, float)
    rho, beta, v = map(float, (rho_m, beta, speed_m_per_ns))
    directions = np.asarray(orientations, float)
    if (not np.isfinite([rho, beta, v]).all() or rho <= 0 or not 0 < beta <= 1 or v <= 0
            or directions.ndim != 2 or directions.shape[1] != 3 or not len(directions)
            or not np.isfinite(directions).all()
            or not np.all(unit_looks(directions))):
        raise ValueError("valid rho, beta, speed and unit OM orientation required")
    # the constructor checks the edges before the expensive cells
    TrackFirstPrimitive(u_edges_m=u, tau_edges_ns=t, charge_cells=np.zeros(len(u) - 1),
                        bins_cells=np.zeros((len(u) - 1, len(t) - 1)), speed_m_per_ns=v, metadata={})
    if t[0] > 0:
        raise ValueError("builder needs tau start <=0 to anchor its arrival CDF")
    # no photon before tau = 0 needs v above every group speed c/n_g
    fastest_photon = C_VACUUM_M_PER_NS / kernel.medium.group_index.min()
    if v <= fastest_photon:
        raise ValueError("emission speed must exceed every photon group velocity")

    # OMs at (rho, 0, 0) with the looks; the spectral rule of the primary; bins tau_m
    count = len(directions)
    local = copy(kernel)
    detector = kernel.detector
    local.detector = replace(
        detector, positions_m=np.tile([rho, 0., 0.], (count, 1)), orientations=directions,
        effective_area_m2=np.repeat(detector.effective_area_m2[:1], count),
        receiver_surface=SphereSurface(kernel._receiver_contract()["radius_m"]),
        identifiers={key: np.repeat(value[:1], count, axis=0) for key, value in detector.identifiers.items()})
    local.config = replace(kernel.config, relative_time_edges_ns=t)
    local.wavelength = primary_spectral_quadrature(kernel.medium, detector, order=spectral_order,
                                                   wavelength_range_nm=kernel.config.wavelength_range_nm)
    config = prompt_config or PromptConfig(element_method="segment", screen=False)
    if isinstance(workers, (bool, np.bool_)) or not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("positive integer worker count required")
    workers = min(int(workers), len(u) - 1)
    # the cells share only the read-only geometry and optics
    local.acceptance()
    geometry_for(local)
    charge, bins = [], []
    started, cpu = perf_counter(), process_time()

    def cell(bounds: tuple[float, float]) -> Order1Integrals:
        """q_k and b_km of one cell at every look."""
        low, high = bounds
        source = cell_element(low, high, beta=beta, speed_m_per_ns=v)
        return order1_integrals(local, source, time_origin_ns=np.zeros(count), config=config)

    def collect(results) -> None:
        """Append the cells in their order and report the progress."""
        for integrals in results:
            charge.append(integrals.charge_pe)
            bins.append(integrals.bins_pe)
            if progress is not None:
                progress(len(charge), len(u) - 1)

    cells = list(zip(u[:-1], u[1:]))
    if workers == 1:
        collect(map(cell, cells))
    else:
        collect([cell(cells[0])])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            collect(pool.map(cell, cells[1:]))
    metadata = dict(
        rho_m=rho, beta=beta, batch_orientations=count, spectral_nodes=len(local.wavelength.wavelength_nm),
        spectral_order=spectral_order, build_wall_s=perf_counter() - started, build_cpu_s=process_time() - cpu,
        build_workers=workers, orientation_specific=True, rho_interpolation=False, truncated_source=False,
        source_coverage_m=[float(u[0]), float(u[-1])], time_coverage_ns=[float(t[0]), float(t[-1])],
        source_interpolation="piecewise constant; cumulative linear",
        time_interpolation="piecewise linear cumulative", certified_accuracy=False)
    metadata["receiver_contract"] = kernel._receiver_contract()

    # negative bins: roundoff down to -N eps q_k, else an error
    charge, bins = np.asarray(charge), np.asarray(bins)
    tolerance = NEGATIVE_ROUNDOFF_ULPS * np.finfo(float).eps * np.maximum(charge[:, :, None], np.finfo(float).tiny)
    if np.any(bins < -tolerance):
        raise ValueError("direct first-order quadrature has negative bins beyond roundoff: "
                         f"min={bins.min():.6g}, total negative={-np.minimum(bins, 0).sum():.6g}, "
                         f"worst relative={np.min(bins / np.maximum(charge[:, :, None], np.finfo(float).tiny)):.6g}")
    metadata["negative_roundoff_mass_removed"] = float(-np.minimum(bins, 0).sum())
    metadata["negative_roundoff_bins"] = int(np.count_nonzero(bins < 0))
    bins = np.maximum(bins, 0.)
    return [TrackFirstPrimitive(u_edges_m=u, tau_edges_ns=t, charge_cells=charge[:, i], bins_cells=bins[:, i, :],
                                speed_m_per_ns=v, metadata={**metadata, "orientation": directions[i].tolist()})
            for i in range(count)]
