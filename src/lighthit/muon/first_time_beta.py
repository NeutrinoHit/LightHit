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
is a line in :math:`s = 1/\beta^2 - 1`, in which the yield is linear.

Notation
--------
As in :mod:`lighthit.muon.track_first_atlas`, and:

=========================  ===================================  ==========
symbol                     name in the code                     unit
=========================  ===================================  ==========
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
   when it is physical (:math:`-c_2\beta^2 = c_0`), its clock is close to
   :math:`\kappa_\beta` over the piece,

   .. math::
       |\kappa_\beta - \kappa|\,\frac{u_2 - u_1}{2} \le 1\ \text{ps},

   and the anchors support it. The anchors emit with :math:`\kappa_\beta`;
   the time shift :math:`t_c + (\kappa_\beta - \kappa)(u_1 + u_2)/2` makes
   them agree with the piece at its middle, and the residual above is the
   largest time error at its ends. Outside :math:`[x_0\rho, x_K\rho]` and
   the rejected pieces are returned as intervals for the direct integral.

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
#: Not derived: the bins are 1 ns or wider (``docs/muon-ge2.md``, "Numbers
#: to measure").
RESIDUAL_CLOCK_NS = 1e-3

#: Relative tolerance of :math:`-c_2\beta^2 = c_0` (step 3). The original
#: step check allows four epsilons (primary_polyline.BETA_CONSISTENCY_RTOL).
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


def supported_time_part(kernel, part, position: np.ndarray, normal: np.ndarray, origin: float, edges: np.ndarray,
                        atlas: FirstTimeBetaAtlas) -> TimePart:
    r"""Order-1 charge and bins of the pieces of ``part`` the anchors answer at one OM, and the rest (step 3).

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
    axis = part.direction
    delta = position[None, :] - part.start_m
    z = np.einsum('ij,ij->i', delta, axis)
    radial = delta - z[:, None] * axis
    rho = np.linalg.norm(radial, axis=1)
    length = part.length_m
    beta = part.beta
    lo = np.maximum(z - length, max(s.x_edges[0] for s in atlas.stores) * rho)
    hi = np.minimum(z, min(s.x_edges[-1] for s in atlas.stores) * rho)
    clock = (part.end_ns - part.start_ns) / length
    ideal = 1 / (beta * C_VACUUM_M_PER_NS)
    physical = np.isclose(-part.coefficient2 * beta**2, part.coefficient0, rtol=PHYSICAL_RTOL, atol=0)
    usable = (rho > 0) & physical & (abs(ideal - clock) * (hi - lo) / 2 <= RESIDUAL_CLOCK_NS)
    usable[usable] = atlas.supports_many(rho=rho[usable], beta=beta[usable], lo=lo[usable], hi=hi[usable])
    u = np.flatnonzero(usable)
    ex = radial[u] / rho[u, None]
    ey = np.cross(axis[u], ex)
    orientation = np.column_stack((ex @ normal, ey @ normal, axis[u] @ normal))
    # t_c and the clock difference at the middle of the piece
    closest = part.start_ns[u] + z[u] * clock[u] - origin
    shift = closest + (ideal[u] - clock[u]) * (lo[u] + hi[u]) / 2
    q, bins, ok = atlas.query_many(rho=rho[u], orientation=orientation, lo=lo[u], hi=hi[u], edges=edges, shift=shift,
                                   beta=beta[u], coefficient0_per_m=part.coefficient0[u] / length[u])
    cached = u[ok]
    start = z[cached] - hi[cached]
    end = z[cached] - lo[cached]
    whole = np.ones(len(part), bool)
    whole[cached] = False
    before = start > 0
    after = end < length[cached]
    ids = np.concatenate((np.flatnonzero(whole), cached[before], cached[after]))
    low = np.concatenate((np.zeros(whole.sum()), np.zeros(before.sum()), end[after]))
    high = np.concatenate((length[whole], start[before], length[cached][after]))
    order = np.lexsort((np.repeat([0, 0, 1], [whole.sum(), before.sum(), after.sum()]), ids))
    return TimePart(charge_pe=float(q[ok].sum()), bins_pe=bins[ok].sum(0),
                    leftovers=(ids[order], low[order], high[order]), cached=int(ok.sum()))
