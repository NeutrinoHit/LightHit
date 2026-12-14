r"""Order-1 time response of a straight piece with :math:`\beta < 1`: two atlases at :math:`\beta` anchors and a line in :math:`s` between them.

Why
---
The order-1 time bins of a slow piece cannot come from the
:math:`\beta = 1` atlas: the cone, the yield and the emission clock all
change with :math:`\beta`, and the clock moves the light in time. The
charge correction of :mod:`lighthit.muon.first_charge_beta_atlas` has no
time. Two complete order-1 atlases
(:class:`lighthit.muon.track_first_atlas.TrackFirstAtlasStore`) built with
the actual cone and the clock :math:`1/(\beta c)` at the anchors
:math:`\beta = 0.999` and :math:`1` hold the time response; between them it
is a line in :math:`s = 1/\beta^2 - 1`, in which the yield is linear:
the Frank-Tamm factor :math:`1 - 1/(\beta^2 n^2) = 1 - (1 + s)/n^2` is
linear in :math:`s`, so the charge of the anchors is interpolated exactly in
its yield. The cone angle and the clock are not linear in :math:`s`; their
error is the measured one quoted at the end. A piece with :math:`\beta` below
the lowest anchor fails :meth:`FirstTimeBetaAtlas.supports` and goes to the
direct integral.

Notation
--------
As in :mod:`lighthit.muon.track_first_atlas`, and:

=========================  ===================================  ==========
symbol                     name in the code                     unit
=========================  ===================================  ==========
:math:`c_0,\ c_2`          ``coefficient0``, ``coefficient2``:  1/m, 1/m
                           yield per length of the piece
                           :math:`\propto c_0 + c_2/n^2`
:math:`z,\ L`              ``z_m``, ``length_m``: projection    m
                           of the OM on the piece, its length
:math:`\rho`               ``rho_m``: distance of the OM        m
                           from the piece axis
:math:`u_1,\ u_2`          ``u_low_m``, ``u_high_m``:           m
                           :math:`u = z - l` of the ends of
                           the answered part
:math:`x_0,\ x_K`          ``x_edges`` of the anchors:          1
                           range of :math:`u/\rho` they hold
:math:`\beta_k,\ s_k`      anchors (``beta``) and their         1
                           :math:`s`
:math:`w`                  weight :math:`(s - s_k)/(s_{k+1} -   1
                           s_k)`
:math:`T_0`                ``radial_time_origin_ns``: glass     ns
                           radius over the fastest light speed
:math:`\kappa`             clock of the piece,                  ns/m
                           (end - start time)/length
:math:`\kappa_\beta`       :math:`1/(\beta c)`, the clock of    ns/m
                           the anchors
:math:`t_c`                time of the closest point, relative  ns
                           to the time origin of the OM
=========================  ===================================  ==========

Method
------
1. **Anchors** (:class:`FirstTimeBetaAtlas`): ``first-time-beta.json``
   lists the anchor atlases with their SHA-256; each records its
   :math:`\beta` and clock speed :math:`\beta c` (within :data:`CLOCK_ULPS` ulp).
2. **Between anchors** (:meth:`FirstTimeBetaAtlas.query`, the reference;
   :meth:`FirstTimeBetaAtlas.query_many` in the compiled order-1 kernel): for
   :math:`\beta_k \le \beta \le \beta_{k+1}`,

   .. math::
       q = (1 - w)\, q_k + w\, q_{k+1}, \qquad
       \text{bins} = (1 - w)\, \text{bins}_k + w\, \text{bins}_{k+1},

   and exactly the anchor at :math:`w = 0` or :math:`1`. Each anchor
   aligns its time to the glass front with :math:`T_0`
   (:meth:`~lighthit.muon.track_first_atlas.TrackFirstQueries.query`).
3. **Pieces of a source** (:func:`supported_time_part`): a piece is taken
   when it is physical (:math:`-c_2\beta^2 = c_0`: the yield
   :math:`c_0 + c_2/n^2 = c_0(1 - 1/(\beta^2 n^2))` is that of Frank-Tamm for
   one :math:`\beta`), its clock is close to
   :math:`\kappa_\beta` over the piece,

   .. math::
       |\kappa_\beta - \kappa|\,\frac{u_2 - u_1}{2} \le 1\ \text{ps},

   and the anchors support it. The anchors emit with :math:`\kappa_\beta`;
   the time shift :math:`t_c + (\kappa_\beta - \kappa)(u_1 + u_2)/2` makes
   them agree with the piece at its middle, and the residual above is the
   largest time error at its ends. The geometry is
   :math:`z = (\mathbf{p} - \mathbf{s})\cdot\mathbf{a}`,
   :math:`u_1 = \max(z - L, x_0\rho)`, :math:`u_2 = \min(z, x_K\rho)`
   (:func:`piece_frame`), and :math:`t_c = t_\text{start} + \kappa z -
   t_\text{origin}`. The parts of a piece outside :math:`[u_1, u_2]`, and the
   rejected pieces whole, are returned as intervals for the direct integral
   (:func:`leftover_intervals`).

The builder (``experiments/validate_receiver_time_beta.py``) checks
:math:`\beta` between the anchors against direct order-1 integrals: for the
data bundle the largest scaled charge or bin error is 0.726 % against 1 %
(``first-time-beta.json``, ``docs/build-receiver-bundle.md``). Docs:
``docs/muon-ge2.md``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ..constants import C_VACUUM_M_PER_NS
from .primary_polyline import BETA_CONSISTENCY_RTOL
from .track_first_atlas import TrackFirstAtlasStore

__all__ = ["SCHEMA", "CLOCK_ULPS", "RESIDUAL_CLOCK_NS", "PHYSICAL_RTOL", "AnchorBracket", "TimeBetaQuery", "TimePart",
           "FirstTimeBetaAtlas", "radial_time_origin", "supported_time_part"]

#: Schema of ``first-time-beta.json``.
SCHEMA = 'lighthit/first-time-beta/1'

#: Tolerance of the clock speed of an anchor, ulp of :math:`\beta c` (step 1).
#: The builder stores :math:`\beta c` rounded once and the check rounds the
#: same product once: each is within half an ulp of the exact value, so
#: they differ by at most one ulp, and one ulp is at most
#: :math:`\epsilon\,\beta c`. The anchors of the data bundle agree to 0 ulp.
CLOCK_ULPS = 1

#: Largest time error at the ends of a piece from its clock (step 3), ns.
#: Chosen, not derived or measured: 1 ps is 1e-3 of the narrowest bin, 1 ns
#: (``docs/muon-ge2.md``, "Numbers to measure"); a time shift :math:`\delta t`
#: moves at most :math:`\delta t/\Delta t_\text{bin}` of a bin's content to its
#: neighbour.
RESIDUAL_CLOCK_NS = 1e-3

#: Relative tolerance of :math:`-c_2\beta^2 = c_0` (step 3). The step check
#: of ``primary_polyline`` allows four epsilons (``BETA_CONSISTENCY_RTOL``).
#: A fitted chord uses sqrt(-c0/c2), whose division and square root cost
#: at most 1.5 epsilons after squaring, within the same allowance including
#: the check. Cutting once for the base atlas and once for the beta mode
#: scales both coefficients by a common rounded fraction. Each cut adds
#: two independent multiplication errors of half an epsilon each.
PHYSICAL_RTOL = BETA_CONSISTENCY_RTOL + 2 * np.finfo(float).eps


class AnchorBracket(NamedTuple):
    r"""The anchors around :math:`\beta` (step 2).

    Attributes
    ----------
    below : int or int array
        :math:`k`, the anchor at or below :math:`\beta` (the last but one at most).
    weight : float or array
        :math:`w = (s - s_k)/(s_{k+1} - s_k)`, :math:`s = 1/\beta^2 - 1`.
    """
    below: int | np.ndarray
    weight: float | np.ndarray


class TimeBetaQuery(NamedTuple):
    """Charge and bins of N pieces, and which the anchors answered.

    Attributes
    ----------
    charge_pe : (N,) array
    bins_pe : (N, T) array
    ok : (N,) bool array
        Zero charge and bins where False.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    ok: np.ndarray


class TimePart(NamedTuple):
    """The part of a source the anchors answer at one OM (step 3).

    Attributes
    ----------
    charge_pe : float
        Its charge.
    bins_pe : (T,) array
        Its bins.
    leftovers : tuple of three arrays
        (piece, low, high) of the intervals left for the direct integral,
        for :func:`lighthit.muon.universal_primary.split_source`.
    cached : int
        Pieces answered.
    """
    charge_pe: float
    bins_pe: np.ndarray
    leftovers: tuple
    cached: int


def radial_time_origin(store) -> float:
    r""":math:`T_0`, the glass radius over the fastest light speed of the rule, or 0 without a glass contract (step 2).

    Parameters
    ----------
    store : TrackFirstAtlasStore
        Its ``metadata`` may hold ``receiver_contract`` (``radius_m``) and
        ``spectral_tables`` (``speed``).

    Returns
    -------
    float
        :math:`T_0`, ns.

    Example
    -------
    >>> from types import SimpleNamespace
    >>> store = SimpleNamespace(metadata=dict(receiver_contract=dict(radius_m=0.2159),
    ...                                       spectral_tables=dict(speed=[0.2, 0.22])))
    >>> round(radial_time_origin(store), 6)
    0.981364
    """
    metadata = getattr(store, 'metadata', {})
    boundary = metadata.get('receiver_contract')
    return 0. if boundary is None else boundary['radius_m'] / max(metadata['spectral_tables']['speed'])


class FirstTimeBetaAtlas:
    r"""Order-1 atlases at :math:`\beta` anchors and the line in :math:`s` between them (steps 1-2).

    Attributes
    ----------
    beta : (K,) array
        The anchors, increasing.
    stores : list
        One atlas per anchor (:class:`TrackFirstAtlasStore`, or anything with
        ``radii_m``, ``x_edges``, ``query`` and ``query_many``).
    radii_m : (J,) array
        The radius nodes, the same in every atlas.
    manifest : dict
        ``first-time-beta.json``; empty for :meth:`from_stores`.
    """

    def __init__(self, path: str | Path) -> None:
        """Read ``first-time-beta.json`` and open the anchors, checking their SHA-256, :math:`\\beta` and clock.

        Parameters
        ----------
        path : str or Path
            ``first-time-beta.json``, with ``schema``, ``validation_passed`` and
            ``nodes`` (``beta``, ``directory``, ``manifest_sha256``).
        """
        path = Path(path)
        self.manifest = json.loads(path.read_text())
        self.path = path
        if self.manifest.get('schema') != SCHEMA:
            raise ValueError('unsupported beta-time atlas')
        if not self.manifest.get('validation_passed'):
            raise ValueError('beta-time interpolation requires validation')
        nodes = self.manifest['nodes']
        beta = np.array([n['beta'] for n in nodes], float)
        if len(nodes) < 2 or np.any(np.diff(beta) <= 0):
            raise ValueError('ordered beta anchors required')
        stores = []
        for node in nodes:
            root = (path.parent / node['directory']).resolve()
            if hashlib.sha256((root / 'manifest.json').read_bytes()).hexdigest() != node['manifest_sha256']:
                raise ValueError('beta-time anchor changed')
            store = TrackFirstAtlasStore(root)
            if store.metadata['beta'] != node['beta']:
                raise ValueError('beta-time anchor parameter differs')
            if not np.isclose(store.metadata['speed_m_per_ns'], node['beta'] * C_VACUUM_M_PER_NS,
                              rtol=CLOCK_ULPS * np.finfo(float).eps, atol=0):
                raise ValueError('beta-time anchor has another emission clock')
            stores.append(store)
        self._set_anchors(beta, stores)

    @classmethod
    def from_stores(cls, beta: np.ndarray, stores: list) -> FirstTimeBetaAtlas:
        r"""An atlas from anchors in memory, without the checks of the file (for tests and the notebook).

        Parameters
        ----------
        beta : (K,) array
            Increasing anchors.
        stores : list
            One atlas per anchor.

        Returns
        -------
        FirstTimeBetaAtlas

        Example
        -------
        >>> from lighthit.muon.track_first_atlas import example_atlas
        >>> atlas = FirstTimeBetaAtlas.from_stores(np.array([0.999, 1.0]), [example_atlas(), example_atlas()])
        >>> atlas.radii_m.tolist()
        [2.0, 4.0]
        """
        atlas = cls.__new__(cls)
        atlas.manifest = {}
        atlas.path = None
        atlas._set_anchors(np.asarray(beta, float), list(stores))
        return atlas

    def _set_anchors(self, beta: np.ndarray, stores: list) -> None:
        """Keep the anchors; their radius nodes must agree."""
        if len(beta) < 2 or np.any(np.diff(beta) <= 0) or len(stores) != len(beta):
            raise ValueError('ordered beta anchors required')
        self.beta = beta
        self.stores = stores
        self.radii_m = stores[0].radii_m
        if any(not np.array_equal(s.radii_m, self.radii_m) for s in stores):
            raise ValueError('beta-time radial axes differ')

    def validate_kernel(self, kernel) -> None:
        """The optics check of every anchor.

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel
        """
        for store in self.stores:
            store.validate_kernel(kernel)

    def _bracket(self, beta: float | np.ndarray) -> AnchorBracket:
        r"""Anchor :math:`k` below :math:`\beta` and the weight :math:`w = (s - s_k)/(s_{k+1} - s_k)` (step 2)."""
        k = np.clip(np.searchsorted(self.beta, beta, side='right') - 1, 0, len(self.beta) - 2)
        s = 1 / beta**2 - 1
        s_low = 1 / self.beta[k]**2 - 1
        s_high = 1 / self.beta[k + 1]**2 - 1
        return AnchorBracket(below=k, weight=(s - s_low) / (s_high - s_low))

    def supports(self, rho: float, beta: float, lo: float, hi: float) -> bool:
        r"""True when :math:`\beta`, :math:`\rho` and the piece lie inside every anchor (step 2).

        Parameters
        ----------
        rho, beta : float
            :math:`\rho` (m) and :math:`\beta`.
        lo, hi : float
            :math:`u_1 < u_2`, m.

        Returns
        -------
        bool

        Example
        -------
        >>> from lighthit.muon.track_first_atlas import example_atlas
        >>> atlas = FirstTimeBetaAtlas.from_stores(np.array([0.999, 1.0]), [example_atlas(), example_atlas()])
        >>> atlas.supports(rho=3.0, beta=0.9995, lo=-1.0, hi=2.0), atlas.supports(rho=3.0, beta=0.99, lo=-1.0, hi=2.0)
        (True, False)
        """
        return bool(self.beta[0] <= beta <= self.beta[-1] and self.radii_m[0] <= rho <= self.radii_m[-1]
                    and lo < hi and all(lo >= s.x_edges[0] * rho and hi <= s.x_edges[-1] * rho for s in self.stores))

    def query(self, rho: float, orientation: np.ndarray, lo: float, hi: float, edges: np.ndarray, beta: float, *,
              coefficient0_per_m: float = 1.) -> tuple:
        r"""Charge and bins of one piece (step 2); the reference of :meth:`query_many`.

        Parameters
        ----------
        rho : float
            :math:`\rho`, m.
        orientation : (3,) array
            Unit look.
        lo, hi : float
            :math:`u_1 < u_2`, m.
        edges : (T + 1,) array
            Time edges, ns.
        beta : float
            :math:`\beta` between the anchors.
        coefficient0_per_m : float
            :math:`c_0'`.

        Returns
        -------
        tuple
            (charge, bins) as the anchor's ``query``.

        Example
        -------
        Halfway in :math:`s` between two anchors whose charges differ by a factor 2:

        >>> from dataclasses import replace
        >>> from lighthit.muon.track_first_atlas import example_atlas
        >>> fast = example_atlas()
        >>> slow = replace(fast, charge_left=2 * fast.charge_left, charge_right=2 * fast.charge_right)
        >>> atlas = FirstTimeBetaAtlas.from_stores(np.array([0.999, 1.0]), [slow, fast])
        >>> beta = 1 / np.sqrt(1 + (1 / 0.999**2 - 1) / 2)
        >>> look, edges = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0])
        >>> charge, _ = atlas.query(rho=3.0, orientation=look, lo=-1.0, hi=2.0, edges=edges, beta=beta)
        >>> one, _ = fast.query(rho_m=3.0, orientation=look, u_low_m=-1.0, u_high_m=2.0, tau_edges_ns=edges)
        >>> round(float(charge / one), 12)
        1.5
        """
        if not self.supports(rho, beta, lo, hi):
            raise ValueError('piece outside beta-time atlas')
        k, w = self._bracket(beta)
        k = int(k)

        def node(store):
            """The anchor's query with its T_0."""
            options = dict(coefficient0_per_m=coefficient0_per_m)
            if getattr(store, 'metadata', {}).get('receiver_contract') is not None:
                options['radial_time_origin_ns'] = radial_time_origin(store)
            return store.query(rho_m=rho, orientation=orientation, u_low_m=lo, u_high_m=hi, tau_edges_ns=edges,
                               **options)

        if w == 0:
            return node(self.stores[k])
        if w == 1:
            return node(self.stores[k + 1])
        q0, b0 = node(self.stores[k])
        q1, b1 = node(self.stores[k + 1])
        return (1 - w) * q0 + w * q1, (1 - w) * b0 + w * b1

    def supports_many(self, rho: np.ndarray, beta: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """:meth:`supports` of N pieces.

        Parameters
        ----------
        rho, beta, lo, hi : arrays
            As in :meth:`supports`.

        Returns
        -------
        bool array

        Example
        -------
        >>> from lighthit.muon.track_first_atlas import example_atlas
        >>> atlas = FirstTimeBetaAtlas.from_stores(np.array([0.999, 1.0]), [example_atlas(), example_atlas()])
        >>> atlas.supports_many(rho=np.array([3.0, 3.0]), beta=np.array([0.9995, 0.99]), lo=-1.0, hi=2.0).tolist()
        [True, False]
        """
        rho, beta, lo, hi = np.broadcast_arrays(*(np.asarray(v, float) for v in (rho, beta, lo, hi)))
        good = ((self.beta[0] <= beta) & (beta <= self.beta[-1]) & (self.radii_m[0] <= rho)
                & (rho <= self.radii_m[-1]) & (lo < hi))
        for store in self.stores:
            good &= (lo >= store.x_edges[0] * rho) & (hi <= store.x_edges[-1] * rho)
        return good

    def query_many(self, rho: np.ndarray, orientation: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                   edges: np.ndarray, shift: np.ndarray, beta: np.ndarray, *,
                   coefficient0_per_m: float | np.ndarray = 1.) -> TimeBetaQuery:
        r""":meth:`query` of N pieces in the time bins ``edges - shift`` (step 2).

        Parameters
        ----------
        rho : (N,) array
        orientation : (N, 3) array
        lo, hi, shift, beta : (N,) arrays or floats
        edges : (T + 1,) array
        coefficient0_per_m : float or (N,) array

        Returns
        -------
        TimeBetaQuery

        Example
        -------
        >>> from lighthit.muon.track_first_atlas import example_atlas
        >>> atlas = FirstTimeBetaAtlas.from_stores(np.array([0.999, 1.0]), [example_atlas(), example_atlas()])
        >>> result = atlas.query_many(rho=np.array([3.0]), orientation=np.array([[0.0, 0.0, 1.0]]), lo=-1.0, hi=2.0,
        ...                           edges=np.array([0.0, 1.0]), shift=0.0, beta=0.9995)
        >>> result.ok.tolist()
        [True]
        """
        rho = np.asarray(rho, float)
        count = len(rho)
        beta = np.broadcast_to(np.asarray(beta, float), (count,))
        lo = np.broadcast_to(np.asarray(lo, float), (count,))
        hi = np.broadcast_to(np.asarray(hi, float), (count,))
        ok = self.supports_many(rho, beta, lo, hi)
        k, w = self._bracket(beta)
        q = np.zeros(count)
        bins = np.zeros((count, len(edges) - 1))
        for anchor, store in enumerate(self.stores):
            weight = np.where(k == anchor, 1 - w, 0.) + np.where(k + 1 == anchor, w, 0.)
            rows = np.flatnonzero(ok & (weight != 0))
            if not len(rows):
                continue
            density = np.broadcast_to(np.asarray(coefficient0_per_m, float), (count,))[rows]
            value, profile, good = store.query_many(
                rho_m=rho[rows], orientation=np.asarray(orientation, float)[rows], u_low_m=lo[rows], u_high_m=hi[rows],
                edges_ns=edges, shift_ns=np.broadcast_to(np.asarray(shift, float), (count,))[rows],
                coefficient0_per_m=density, radial_time_origin_ns=radial_time_origin(store))
            # weight 1 at w = 0 or 1: one anchor exactly, as in query
            q[rows] += weight[rows] * value
            bins[rows] += weight[rows, None] * profile
            ok[rows] &= good
        q[~ok] = 0
        bins[~ok] = 0
        return TimeBetaQuery(charge_pe=q, bins_pe=bins, ok=ok)


@dataclass(frozen=True)
class PieceFrame:
    r"""Where the OM sits relative to each straight piece, and the :math:`u` range the anchors cover (step 3).

    Attributes
    ----------
    z_m : (N,) array
        :math:`z`, projection of the OM centre on the piece axis from the
        piece start, m.
    radial_m : (N, 3) array
        Vector from the axis to the OM centre, perpendicular to the axis, m.
    rho_m : (N,) array
        :math:`\rho = |\text{radial}|`, distance of the OM from the axis, m.
    u_low_m, u_high_m : (N,) arrays
        :math:`u_1 = \max(z - L, x_0\rho)`, :math:`u_2 = \min(z, x_K\rho)`,
        m; :math:`u = z - l` is the coordinate of the emission point at
        distance :math:`l` from the piece start.
    """
    z_m: np.ndarray
    radial_m: np.ndarray
    rho_m: np.ndarray
    u_low_m: np.ndarray
    u_high_m: np.ndarray


class LeftoverIntervals(NamedTuple):
    """Intervals along the pieces that the anchors did not answer (step 3).

    Attributes
    ----------
    piece : (M,) int array
        Index of the piece in the source.
    low_m, high_m : (M,) arrays
        Interval along the piece, from its start, m.
    """
    piece: np.ndarray
    low_m: np.ndarray
    high_m: np.ndarray


def piece_frame(part, position: np.ndarray, atlas: FirstTimeBetaAtlas) -> PieceFrame:
    r"""The frame of each piece of ``part`` at the OM and the range of :math:`u` the anchors cover (step 3).

    With the piece start :math:`\mathbf{s}`, the unit axis :math:`\mathbf{a}`
    and the OM centre :math:`\mathbf{p}`,

    .. math::
        z = (\mathbf{p} - \mathbf{s})\cdot\mathbf{a}, \qquad
        \boldsymbol{\rho} = (\mathbf{p} - \mathbf{s}) - z\,\mathbf{a}, \qquad
        u_1 = \max(z - L,\ x_0\rho), \quad u_2 = \min(z,\ x_K\rho),

    where :math:`[x_0, x_K]` is the largest range of :math:`u/\rho` that
    every anchor atlas holds (``x_edges`` of the anchors).

    Parameters
    ----------
    part : lighthit.sources.SpectralLightElements
        Straight pieces.
    position : (3,) array
        Centre of the OM, m.
    atlas : FirstTimeBetaAtlas

    Returns
    -------
    PieceFrame

    Example
    -------
    A piece of length 4 m along :math:`z` from the origin; the OM is at
    :math:`(3, 0, 2)`, so :math:`z = 2`, :math:`\rho = 3`, and the cut by
    :math:`x_0\rho` and :math:`x_K\rho` does not act (the example atlas holds a
    wider range): :math:`u_1 = 2 - 4 = -2`, :math:`u_2 = 2`.

    >>> from types import SimpleNamespace
    >>> from lighthit.muon.track_first_atlas import example_atlas
    >>> atlas = FirstTimeBetaAtlas.from_stores(np.array([0.999, 1.0]), [example_atlas(), example_atlas()])
    >>> piece = SimpleNamespace(direction=np.array([[0.0, 0.0, 1.0]]), start_m=np.zeros((1, 3)),
    ...                         length_m=np.array([4.0]))
    >>> frame = piece_frame(piece, np.array([3.0, 0.0, 2.0]), atlas)
    >>> frame.z_m.tolist(), frame.rho_m.tolist()
    ([2.0], [3.0])
    >>> frame.u_low_m.tolist(), frame.u_high_m.tolist()
    ([-2.0], [2.0])
    """
    axis = part.direction
    from_start_m = position[None, :] - part.start_m
    z_m = np.einsum('ij,ij->i', from_start_m, axis)
    radial_m = from_start_m - z_m[:, None] * axis
    rho_m = np.linalg.norm(radial_m, axis=1)
    x_low = max(s.x_edges[0] for s in atlas.stores)
    x_high = min(s.x_edges[-1] for s in atlas.stores)
    return PieceFrame(z_m=z_m, radial_m=radial_m, rho_m=rho_m,
                      u_low_m=np.maximum(z_m - part.length_m, x_low * rho_m),
                      u_high_m=np.minimum(z_m, x_high * rho_m))


def piece_clocks(part) -> tuple[np.ndarray, np.ndarray]:
    r"""The clock :math:`\kappa` of each piece and the clock :math:`\kappa_\beta = 1/(\beta c)` of the anchors (step 3).

    .. math::
        \kappa = \frac{t_\text{end} - t_\text{start}}{L}, \qquad
        \kappa_\beta = \frac{1}{\beta c}.

    Parameters
    ----------
    part : lighthit.sources.SpectralLightElements
        Straight pieces.

    Returns
    -------
    kappa_ns_per_m, kappa_beta_ns_per_m : (N,) arrays
        Both in ns/m.

    Example
    -------
    A piece of 3 m that light at :math:`\beta c` crosses in
    :math:`3/(\beta c)` ns has :math:`\kappa = \kappa_\beta`:

    >>> from types import SimpleNamespace
    >>> beta, length = 0.9, 3.0
    >>> piece = SimpleNamespace(start_ns=np.array([5.0]), end_ns=np.array([5.0 + length / (beta * C_VACUUM_M_PER_NS)]),
    ...                         length_m=np.array([length]), beta=np.array([beta]))
    >>> kappa, kappa_beta = piece_clocks(piece)
    >>> bool(np.isclose(kappa[0], kappa_beta[0], rtol=1e-12))
    True
    """
    kappa_ns_per_m = (part.end_ns - part.start_ns) / part.length_m
    kappa_beta_ns_per_m = 1 / (part.beta * C_VACUUM_M_PER_NS)
    return kappa_ns_per_m, kappa_beta_ns_per_m


def usable_pieces(part, frame: PieceFrame, atlas: FirstTimeBetaAtlas) -> np.ndarray:
    r"""Which pieces the anchors can answer (step 3).

    A piece is taken when :math:`\rho > 0`, it is physical
    (:math:`-c_2\beta^2 = c_0` within :data:`PHYSICAL_RTOL`), its clock is
    close to that of the anchors,

    .. math::
        |\kappa_\beta - \kappa|\,\frac{u_2 - u_1}{2} \le \texttt{RESIDUAL\_CLOCK\_NS},

    and :meth:`FirstTimeBetaAtlas.supports_many` holds.

    Parameters
    ----------
    part : lighthit.sources.SpectralLightElements
        Straight pieces.
    frame : PieceFrame
        From :func:`piece_frame`.
    atlas : FirstTimeBetaAtlas

    Returns
    -------
    (N,) bool array

    Example
    -------
    A piece with the clock :math:`1/(\beta c)` passes; one whose clock is off by
    0.1 ns/m over 4 m (largest time error 0.2 ns) does not:

    >>> from types import SimpleNamespace
    >>> from lighthit.muon.track_first_atlas import example_atlas
    >>> atlas = FirstTimeBetaAtlas.from_stores(np.array([0.999, 1.0]), [example_atlas(), example_atlas()])
    >>> beta, length = 0.9995, 4.0
    >>> kappa_beta = 1 / (beta * C_VACUUM_M_PER_NS)
    >>> piece = SimpleNamespace(
    ...     coefficient0=np.array([length, length]), coefficient2=np.array([-length / beta**2] * 2),
    ...     beta=np.array([beta, beta]), length_m=np.array([length, length]), start_ns=np.zeros(2),
    ...     end_ns=length * np.array([kappa_beta, kappa_beta + 0.1]))
    >>> frame = PieceFrame(z_m=np.full(2, 2.0), radial_m=np.zeros((2, 3)), rho_m=np.full(2, 3.0),
    ...                    u_low_m=np.full(2, -2.0), u_high_m=np.full(2, 2.0))
    >>> usable_pieces(piece, frame, atlas).tolist()
    [True, False]
    """
    beta = part.beta
    kappa_ns_per_m, kappa_beta_ns_per_m = piece_clocks(part)
    physical = np.isclose(-part.coefficient2 * beta**2, part.coefficient0, rtol=PHYSICAL_RTOL, atol=0)
    clock_error_ns = (abs(kappa_beta_ns_per_m - kappa_ns_per_m) * (frame.u_high_m - frame.u_low_m) / 2)
    usable = (frame.rho_m > 0) & physical & (clock_error_ns <= RESIDUAL_CLOCK_NS)
    usable[usable] = atlas.supports_many(rho=frame.rho_m[usable], beta=beta[usable],
                                         lo=frame.u_low_m[usable], hi=frame.u_high_m[usable])
    return usable


def anchor_time_shift(part, frame: PieceFrame, origin: float, index: np.ndarray) -> np.ndarray:
    r"""Time shift :math:`t_c + (\kappa_\beta - \kappa)(u_1 + u_2)/2` of the selected pieces (step 3).

    :math:`t_c = t_\text{start} + \kappa z - t_\text{origin}` is the time of
    the closest point of the piece to the OM, relative to the time origin of
    the OM. The anchors emit with :math:`\kappa_\beta`; the second term makes
    them agree with the piece at the middle of :math:`[u_1, u_2]`.

    Parameters
    ----------
    part : lighthit.sources.SpectralLightElements
        Straight pieces.
    frame : PieceFrame
        From :func:`piece_frame`.
    origin : float
        Time origin of the OM, ns.
    index : (M,) int array
        The pieces to shift.

    Returns
    -------
    (M,) array
        Shift, ns.

    Example
    -------
    For a piece placed symmetrically, :math:`u_1 + u_2 = 0`, the shift is
    :math:`t_c` alone: :math:`t_c = 5 + 2\kappa - 1 = 10` ns for
    :math:`\kappa = 3` ns/m, :math:`z = 2` m:

    >>> from types import SimpleNamespace
    >>> piece = SimpleNamespace(start_ns=np.array([5.0]), end_ns=np.array([17.0]), length_m=np.array([4.0]),
    ...                         beta=np.array([1.0]))
    >>> frame = PieceFrame(z_m=np.array([2.0]), radial_m=np.zeros((1, 3)), rho_m=np.array([3.0]),
    ...                    u_low_m=np.array([-2.0]), u_high_m=np.array([2.0]))
    >>> round(float(anchor_time_shift(piece, frame, origin=1.0, index=np.array([0]))[0]), 9)
    10.0
    """
    kappa_ns_per_m, kappa_beta_ns_per_m = piece_clocks(part)
    t_closest_ns = part.start_ns[index] + frame.z_m[index] * kappa_ns_per_m[index] - origin
    return t_closest_ns + (kappa_beta_ns_per_m[index] - kappa_ns_per_m[index]) * (
        frame.u_low_m[index] + frame.u_high_m[index]) / 2


def orientation_in_piece_frame(part, frame: PieceFrame, index: np.ndarray, normal: np.ndarray) -> np.ndarray:
    r"""The look of the OM in the frame (radial, axis :math:`\times` radial, axis) of each selected piece (step 3).

    .. math::
        \hat{\mathbf{e}}_x = \boldsymbol{\rho}/\rho, \quad
        \hat{\mathbf{e}}_y = \hat{\mathbf{a}} \times \hat{\mathbf{e}}_x, \quad
        \text{orientation} = (\hat{\mathbf{n}}\cdot\hat{\mathbf{e}}_x,\
        \hat{\mathbf{n}}\cdot\hat{\mathbf{e}}_y,\ \hat{\mathbf{n}}\cdot\hat{\mathbf{a}}).

    Parameters
    ----------
    part : lighthit.sources.SpectralLightElements
        Straight pieces.
    frame : PieceFrame
        From :func:`piece_frame`.
    index : (M,) int array
        The pieces to express.
    normal : (3,) array
        Unit look :math:`\hat{\mathbf{n}}` of the OM.

    Returns
    -------
    (M, 3) array

    Example
    -------
    An OM that looks along the piece axis has orientation :math:`(0, 0, 1)`;
    one that looks at the axis, :math:`(-1, 0, 0)`:

    >>> from types import SimpleNamespace
    >>> piece = SimpleNamespace(direction=np.array([[0.0, 0.0, 1.0]]))
    >>> frame = PieceFrame(z_m=np.array([2.0]), radial_m=np.array([[3.0, 0.0, 0.0]]), rho_m=np.array([3.0]),
    ...                    u_low_m=np.array([-2.0]), u_high_m=np.array([2.0]))
    >>> orientation_in_piece_frame(piece, frame, np.array([0]), np.array([0.0, 0.0, 1.0])).tolist()
    [[0.0, 0.0, 1.0]]
    >>> orientation_in_piece_frame(piece, frame, np.array([0]), np.array([-1.0, 0.0, 0.0])).tolist()
    [[-1.0, 0.0, 0.0]]
    """
    axis = part.direction[index]
    e_x = frame.radial_m[index] / frame.rho_m[index, None]
    e_y = np.cross(axis, e_x)
    return np.column_stack((e_x @ normal, e_y @ normal, axis @ normal))


def leftover_intervals(length_m: np.ndarray, frame: PieceFrame, cached: np.ndarray) -> LeftoverIntervals:
    r"""The intervals along the pieces that the anchors did not answer, for the direct integral (step 3).

    A piece the anchors did not answer is left whole, :math:`[0, L]`. An
    answered piece covered :math:`u \in [u_1, u_2]`, that is distances
    :math:`l = z - u \in [z - u_2, z - u_1]` from its start; what remains is
    :math:`[0, z - u_2]` when :math:`z - u_2 > 0` and :math:`[z - u_1, L]`
    when :math:`z - u_1 < L`. The intervals are sorted by piece, and within a
    piece by position (the part before the answered range first), as
    :func:`lighthit.muon.universal_primary.split_source` expects.

    Parameters
    ----------
    length_m : (N,) array
        :math:`L` of every piece, m.
    frame : PieceFrame
        From :func:`piece_frame`.
    cached : (M,) int array
        Indices of the pieces the anchors answered.

    Returns
    -------
    LeftoverIntervals

    Example
    -------
    Two pieces of 4 m; the second is answered on :math:`u \in [-1, 1]` with
    :math:`z = 2`, i.e. :math:`l \in [1, 3]`, so :math:`[0, 1]` and
    :math:`[3, 4]` remain, and the first is left whole:

    >>> frame = PieceFrame(z_m=np.array([2.0, 2.0]), radial_m=np.zeros((2, 3)), rho_m=np.ones(2),
    ...                    u_low_m=np.array([-2.0, -1.0]), u_high_m=np.array([2.0, 1.0]))
    >>> left = leftover_intervals(np.array([4.0, 4.0]), frame, np.array([1]))
    >>> left.piece.tolist(), left.low_m.tolist(), left.high_m.tolist()
    ([0, 1, 1], [0.0, 0.0, 3.0], [4.0, 1.0, 4.0])
    """
    start_m = frame.z_m[cached] - frame.u_high_m[cached]
    end_m = frame.z_m[cached] - frame.u_low_m[cached]
    cached_length_m = length_m[cached]
    whole = np.ones(len(length_m), bool)
    whole[cached] = False
    has_before = start_m > 0
    has_after = end_m < cached_length_m
    piece = np.concatenate((np.flatnonzero(whole), cached[has_before], cached[has_after]))
    low_m = np.concatenate((np.zeros(whole.sum()), np.zeros(has_before.sum()), end_m[has_after]))
    high_m = np.concatenate((length_m[whole], start_m[has_before], cached_length_m[has_after]))
    # sort by piece, then the part before the answered range, then the part after it
    position_in_piece = np.repeat([0, 0, 1], [whole.sum(), has_before.sum(), has_after.sum()])
    order = np.lexsort((position_in_piece, piece))
    return LeftoverIntervals(piece=piece[order], low_m=low_m[order], high_m=high_m[order])


def supported_time_part(kernel, part, position: np.ndarray, normal: np.ndarray, origin: float, edges: np.ndarray,
                        atlas: FirstTimeBetaAtlas) -> TimePart:
    r"""Order-1 charge and bins of the pieces of ``part`` the anchors answer at one OM, and the rest (step 3).

    The steps, each a function of this module: the frame of every piece at the
    OM (:func:`piece_frame`); the pieces the anchors can answer
    (:func:`usable_pieces`); their look in the frame
    (:func:`orientation_in_piece_frame`) and time shift
    (:func:`anchor_time_shift`); the anchors' answer
    (:meth:`FirstTimeBetaAtlas.query_many`); what is left for the direct
    integral (:func:`leftover_intervals`).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Not used; the signature of the route.
    part : lighthit.sources.SpectralLightElements
        Straight pieces.
    position, normal : (3,) arrays
        Centre of the OM (m) and its look.
    origin : float
        Time origin of the OM, ns.
    edges : (T + 1,) array
        Time edges relative to it, ns.
    atlas : FirstTimeBetaAtlas

    Returns
    -------
    TimePart

    Example
    -------
    A piece whose clock is :math:`1/(\beta c)` is taken whole:

    >>> from lighthit.sources import SpectralLightElements
    >>> from lighthit.muon.track_first_atlas import example_atlas
    >>> atlas = FirstTimeBetaAtlas.from_stores(np.array([0.999, 1.0]), [example_atlas(), example_atlas()])
    >>> beta, length = 0.9995, 4.0
    >>> piece = SpectralLightElements(start_m=np.zeros((1, 3)), direction=np.array([[0.0, 0.0, 1.0]]),
    ...                               length_m=np.array([length]), coefficient0=np.array([length]),
    ...                               coefficient2=np.array([-length / beta**2]), beta=np.array([beta]),
    ...                               start_ns=np.array([0.0]), end_ns=np.array([length / (beta * 0.299792458)]),
    ...                               row_index=np.arange(1), uid=np.zeros(1, int))
    >>> part = supported_time_part(None, piece, position=np.array([3.0, 0.0, 2.0]), normal=np.array([0.0, 0.0, 1.0]),
    ...                            origin=0.0, edges=np.array([7.0, 10.0]), atlas=atlas)
    >>> part.cached, len(part.leftovers[0])
    (1, 0)
    """
    # 1. frame of every piece at the OM
    frame = piece_frame(part, position, atlas)
    # 2. pieces the anchors can answer
    usable_index = np.flatnonzero(usable_pieces(part, frame, atlas))
    # 3. their look in the piece frame and the time shift of the anchors
    orientation = orientation_in_piece_frame(part, frame, usable_index, normal)
    shift_ns = anchor_time_shift(part, frame, origin, usable_index)
    # 4. the anchors' answer
    charge_pe, bins_pe, ok = atlas.query_many(
        rho=frame.rho_m[usable_index], orientation=orientation, lo=frame.u_low_m[usable_index],
        hi=frame.u_high_m[usable_index], edges=edges, shift=shift_ns, beta=part.beta[usable_index],
        coefficient0_per_m=part.coefficient0[usable_index] / part.length_m[usable_index])
    # 5. what the anchors did not answer goes to the direct integral
    cached_index = usable_index[ok]
    leftovers = leftover_intervals(part.length_m, frame, cached_index)
    return TimePart(charge_pe=float(charge_pe[ok].sum()), bins_pe=bins_pe[ok].sum(0), leftovers=tuple(leftovers),
                    cached=int(ok.sum()))
