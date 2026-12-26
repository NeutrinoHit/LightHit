r"""Compiled queries of many pieces in the atlases of the primary muon.

Why
---
The route asks the order-1 atlas (:mod:`lighthit.muon.track_first_atlas`)
and the order :math:`\ge 2` atlas (:mod:`lighthit.muon.track_ge2_atlas`)
for many (piece, OM) pairs per muon. A Python call per pair costs
more than the arithmetic; these kernels repeat, pair by pair, the arithmetic
of the scalar query they replace on the tables of one radial bracket. A pair
the scalar query would refuse is marked in ``ok_out`` (order 1) instead of
raising, so the caller can send it to its direct fallback.

Notation
--------
As in :mod:`lighthit.muon.track_first_atlas` (order 1) and
:mod:`lighthit.muon.track_ge2_atlas` (order :math:`\ge 2`):

============================  =====================================  ============
symbol                        name in the code                       unit
============================  =====================================  ============
:math:`p`                     pair (piece, OM)                       --
:math:`\rho`                  ``rho``: distance of the OM from       m
                              the line of the piece
:math:`\hat n`                ``look``: look of the OM in the        1
                              frame of the track
:math:`u_1,\ u_2`             ``lo``, ``hi``: ends of the piece      m
                              along the line, :math:`u_1 \le u_2`
:math:`a,\ b`                 ``a``, ``b``: ends of the piece,       m
                              :math:`a \ge b` (order :math:`\ge 2`)
:math:`s_p`                   ``shift``: time shift of the pair      ns
:math:`r_j`                   ``radii``, radius nodes of the atlas   m
:math:`w`                     ``w`` = :math:`(\rho - r_{j_0})/`      1
                              :math:`(r_{j_0+1} - r_{j_0})`
:math:`x = u/\rho`            ``x_edges``: scaled source position    1
:math:`y`                     ``t_edges``: scaled time               ns/m
:math:`f_m(\hat n)`           ``features``: monomials of the look    1
:math:`c_0'`                  ``density``: :math:`c_0` per metre     photons nm/m
:math:`T_0`                   ``radial_origin``                      ns
:math:`\omega`                ``omega``: frequencies of the          1/ns
                              order :math:`\ge 2` spectra
============================  =====================================  ============

Method
------
* :func:`first_bracket`: step 3 of :mod:`lighthit.muon.track_first_atlas`
  for every pair of one bracket :math:`[r_j, r_{j+1}]`; the scalar
  reference is :meth:`lighthit.muon.track_first_atlas.TrackFirstQueries.query`
  (``tests/test_atlas_batch.py`` compares them pair by pair).
* :func:`ge2_bracket`: the order :math:`\ge 2` spectrum of every pair from
  three radial rows; the scalar reference is
  :meth:`lighthit.muon.track_ge2_atlas.DiskTrackGe2Atlas.segment` (same test).

Both kernels loop over the pairs, one step per helper:

1. the monomials of the look (:func:`_look_monomials`,
   :func:`_ge2_look_monomials`);
2. (order 1) the cells of the source ends (:func:`_source_cells`) and the
   scaled time edges (:func:`_edges_inside_window`);
3. at each of two radius nodes, the charge (:func:`_prefix_difference`
   over :func:`_contract_charge`), the time CDF at the knots
   (:func:`_time_cdf_at_edges`) and the checks of the scalar query;
4. the mixing of the two nodes in :math:`w` (:func:`_mix_radial_nodes`);
   for order :math:`\ge 2`, the three rows with Lagrange weights
   (:func:`_add_ge2_row`) and the phase of the closest approach.

Timings of the kernels are in the comments above them.
"""
import math

import numpy as np
from .._jit import njit

from .track_first_atlas import NEGATIVE_RECONSTRUCTION_RTOL, SOURCE_RANGE_ROUNDOFF

#: Number of monomials :math:`g_m` of the look in the order :math:`\ge 2`
#: tables: :math:`n_x^i n_z^j`, :math:`i + j \le 3`, that is
#: :math:`(3 + 1)(3 + 2)/2 = 10`, in the order of
#: :func:`_ge2_look_monomials` (:func:`lighthit.muon.track_ge2_primitive.look_polynomials`).
GE2_MONOMIALS = 10


@njit(cache=True, nogil=True)
def _interp_sorted(x, xp, fp):
    """``np.interp`` at one point: linear between the knots, the end values outside."""
    if x <= xp[0]:
        return fp[0]
    n = len(xp)
    if x >= xp[n - 1]:
        return fp[n - 1]
    k = np.searchsorted(xp, x, side='right') - 1
    return (fp[k + 1] - fp[k]) / (xp[k + 1] - xp[k]) * (x - xp[k]) + fp[k]


@njit(cache=True, nogil=True)
def _look_monomials(n_x, n_z, powers, features):
    r""":math:`f_m = n_x^{i_m} n_z^{j_m}` for the ``powers`` :math:`(i_m, j_m)`; written into ``features``."""
    for m in range(powers.shape[0]):
        features[m] = n_x ** powers[m, 0] * n_z ** powers[m, 1]


@njit(cache=True, nogil=True)
def _source_cells(u_1_m, u_2_m, rho_m, x_edges, cells, fractions):
    r"""Cells and fractions of the scaled ends :math:`x_{1,2} = u_{1,2}/\rho` in the atlas grid.

    An end outside the grid by more than the roundoff
    (:data:`SOURCE_RANGE_ROUNDOFF` of :math:`\max(1, |x_{edge}|)`), a
    non-finite end or :math:`x_1 > x_2` refuses the pair (returns False);
    within the roundoff the end is clipped to the grid. For end :math:`k`
    the cell :math:`i` has :math:`x_i \le x < x_{i+1}` and the fraction is
    :math:`(x - x_i)/(x_{i+1} - x_i)`; written into ``cells`` and ``fractions``.
    """
    x_count = len(x_edges)
    low = x_edges[0]
    high = x_edges[x_count - 1]
    tolerance_low = SOURCE_RANGE_ROUNDOFF * max(1., abs(low))
    tolerance_high = SOURCE_RANGE_ROUNDOFF * max(1., abs(high))
    x_low = u_1_m / rho_m
    x_high = u_2_m / rho_m
    if (not (np.isfinite(x_low) and np.isfinite(x_high)) or x_low > x_high
            or x_low < low - tolerance_low or x_high > high + tolerance_high):
        return False
    x_low = min(max(x_low, low), high)
    x_high = min(max(x_high, low), high)
    for k in range(2):
        x = x_low if k == 0 else x_high
        i = min(max(np.searchsorted(x_edges, x, side='right') - 1, 0), x_count - 2)
        cells[k] = i
        fractions[k] = (x - x_edges[i]) / (x_edges[i + 1] - x_edges[i])
    return True


@njit(cache=True, nogil=True)
def _edges_inside_window(y_edges, t_edges, early_edges_allowed):
    r"""True if the scaled time edges lie inside the atlas window.

    The last edge must not exceed the last knot ``t_edges[-1]``; the first
    must not precede ``t_edges[0]`` unless ``early_edges_allowed`` (light
    does not exist before :math:`\tau = 0`, so the table is zero there).
    """
    last = len(t_edges) - 1
    before_first = y_edges[0] < t_edges[0] and not early_edges_allowed
    return not (before_first or y_edges[len(y_edges) - 1] > t_edges[last])


@njit(cache=True, nogil=True)
def _contract_charge(prefix, j, i, fraction, features):
    r""":math:`\sum_m f_m\,[(1 - \text{fraction})\,P_{j,i,m} + \text{fraction}\,P_{j,i+1,m}]`."""
    value = 0.
    for m in range(len(features)):
        value += ((1 - fraction) * prefix[j, i, m] + fraction * prefix[j, i + 1, m]) * features[m]
    return value


@njit(cache=True, nogil=True)
def _contract_cdf(prefix, t, i, fraction, features):
    r""":math:`\sum_m f_m\,[(1 - \text{fraction})\,C_{i,t,m} + \text{fraction}\,C_{i+1,t,m}]`."""
    value = 0.
    for m in range(len(features)):
        value += ((1 - fraction) * prefix[i, t, m] + fraction * prefix[i + 1, t, m]) * features[m]
    return value


@njit(cache=True, nogil=True)
def _prefix_difference(left_1, left_2, right_1, right_2):
    r"""The integral over :math:`[x_1, x_2]` from the left or the right prefixes.

    With the left prefixes :math:`Q_L` (from the first edge) and the right
    prefixes :math:`Q_R` (to the last edge) at :math:`x_1` and :math:`x_2`,
    both :math:`Q_L(x_2) - Q_L(x_1)` and :math:`Q_R(x_1) - Q_R(x_2)` give the
    integral; the one whose prefixes are smaller in sum,
    :math:`|Q_L(x_1)| + |Q_L(x_2)| \le |Q_R(x_1)| + |Q_R(x_2)|` (the one
    that cancels less), is used.
    """
    if abs(left_1) + abs(left_2) <= abs(right_1) + abs(right_2):
        return left_2 - left_1
    return right_1 - right_2


@njit(cache=True, nogil=True)
def _time_cdf_at_edges(y_aligned, t_edges, cdf_left, cdf_right, cells, fractions, features,
                       cdf, stamp, tag, values):
    r"""The time CDF :math:`C(y'_e)` at the aligned edges, from the knots they fall between.

    :math:`C` at a knot :math:`t` is the contraction of the left and right
    CDF prefixes at :math:`x_1, x_2` with :math:`f_m`, as in
    :func:`_prefix_difference`; between the knots it is linear in
    :math:`y`. Each knot is evaluated once per (pair, node): ``stamp[t]`` holds
    the ``tag`` of the last evaluation and ``cdf[t]`` its value. ``values[e]``
    is written for every edge.
    """
    time_count = len(t_edges)
    for e in range(len(y_aligned)):
        y = y_aligned[e]
        if y <= t_edges[0]:
            knot_low = 0
            knot_high = 0
        elif y >= t_edges[time_count - 1]:
            knot_low = time_count - 1
            knot_high = time_count - 1
        else:
            knot_low = np.searchsorted(t_edges, y, side='right') - 1
            knot_high = knot_low + 1
        for t in (knot_low, knot_high):
            if stamp[t] != tag:
                stamp[t] = tag
                left_low = _contract_cdf(cdf_left, t, cells[0], fractions[0], features)
                right_low = _contract_cdf(cdf_right, t, cells[0], fractions[0], features)
                left_high = _contract_cdf(cdf_left, t, cells[1], fractions[1], features)
                right_high = _contract_cdf(cdf_right, t, cells[1], fractions[1], features)
                cdf[t] = _prefix_difference(left_low, left_high, right_low, right_high)
        values[e] = _interp_sorted(y, t_edges, cdf)


@njit(cache=True, nogil=True)
def _radial_node(p, node, j, r, y_edges, t_edges, radii, radial_origin, early_edges_allowed, charge_left,
                 charge_right, cdf_left, cdf_right, cells, fractions, features, y_aligned, cdf, stamp,
                 values, q_node, a_nodes, bins_node):
    r"""Charge, bins and :math:`a_j` of one pair at the radius node :math:`j` (step 3).

    :math:`q_j` from :func:`_prefix_difference` of the charge prefixes;
    :math:`y'_e = y_e + T_0 (1/\rho - 1/r_j)`; the bins
    :math:`B_{j,e} = C(y'_{e+1}) - C(y'_e)` from :func:`_time_cdf_at_edges`;
    :math:`a_j = \sum_m f_m Q^m_L(r_j, x_{end})`. The checks of the scalar
    query: the aligned edges inside the window (before the first knot only if
    ``early_edges_allowed``); :math:`a_j > 0`; :math:`q_j` and every bin not below
    :math:`-\text{rtol}\,a_j`
    (:data:`~lighthit.muon.track_first_atlas.NEGATIVE_RECONSTRUCTION_RTOL`),
    where only roundoff reaches the clips :math:`\max(\cdot, 0)`. Returns
    False if one fails; otherwise writes ``q_node[node]``, ``a_nodes[node]``
    and ``bins_node[node]``.
    """
    x_end = charge_left.shape[1] - 1
    left_1 = _contract_charge(charge_left, j, cells[0], fractions[0], features)
    left_2 = _contract_charge(charge_left, j, cells[1], fractions[1], features)
    right_1 = _contract_charge(charge_right, j, cells[0], fractions[0], features)
    right_2 = _contract_charge(charge_right, j, cells[1], fractions[1], features)
    q = _prefix_difference(left_1, left_2, right_1, right_2)
    radial_shift = radial_origin * (1 / r - 1 / radii[j])
    for e in range(len(y_edges)):
        y_aligned[e] = y_edges[e] + radial_shift
    if not _edges_inside_window(y_aligned, t_edges, early_edges_allowed):
        return False
    _time_cdf_at_edges(y_aligned=y_aligned, t_edges=t_edges, cdf_left=cdf_left, cdf_right=cdf_right,
                       cells=cells, fractions=fractions, features=features,
                       cdf=cdf, stamp=stamp, tag=2 * p + node, values=values)
    a_j = 0.
    for m in range(len(features)):
        a_j += charge_left[j, x_end, m] * features[m]
    tolerance = NEGATIVE_RECONSTRUCTION_RTOL * a_j
    if a_j <= 0 or q < -tolerance:
        return False
    for e in range(len(y_edges) - 1):
        b = values[e + 1] - values[e]
        if b < -tolerance:
            return False
        bins_node[node, e] = max(b, 0.)
    q_node[node] = max(q, 0.)
    a_nodes[node] = a_j
    return True


@njit(cache=True, nogil=True)
def _mix_radial_nodes(w, a_nodes, value_nodes):
    r""":math:`A\,[(1 - w)\, v_0/a_{j_0} + w\, v_1/a_{j_0+1}]` with :math:`A = a_{j_0}^{1-w} a_{j_0+1}^{w}`.

    The amplitude is interpolated in :math:`\ln a_j`, the shape
    :math:`v/a_j` linearly. :math:`w = 0` returns the node :math:`j_0`
    unchanged, :math:`w = 1` the node :math:`j_0 + 1`.
    """
    amplitude = math.exp((1 - w) * math.log(a_nodes[0]) + w * math.log(a_nodes[1]))
    return amplitude * ((1 - w) * value_nodes[0] / a_nodes[0] + w * value_nodes[1] / a_nodes[1])


# 22 ms for 2,000 pairs of one radial bracket with 100 time bins (one thread, 2026-12-12,
# loaded machine): NUMBA_NUM_THREADS=1 LIGHTHIT_DATA=... python scripts/time_atlas_batch.py
@njit(cache=True, nogil=True)
def first_bracket(rho: np.ndarray, look: np.ndarray, lo: np.ndarray, hi: np.ndarray, shift: np.ndarray,
                  density: np.ndarray, edges: np.ndarray, x_edges: np.ndarray, t_edges: np.ndarray,
                  radii: np.ndarray, powers: np.ndarray, charge_left: np.ndarray, charge_right: np.ndarray,
                  cdf_left0: np.ndarray, cdf_right0: np.ndarray, cdf_left1: np.ndarray, cdf_right1: np.ndarray,
                  j0: int, radial_origin: float, causal_zero: bool, q_out: np.ndarray, bins_out: np.ndarray,
                  ok_out: np.ndarray) -> None:
    r"""Order 1 of the pairs whose :math:`\rho` lies in :math:`[r_{j_0}, r_{j_0+1}]`.

    For every pair, with :math:`x_{1,2} = u_{1,2}/\rho`, the time edges
    :math:`y_e = (t_e - s_p)/\rho` (``edges - shift``) and at each radius
    :math:`j \in \{j_0, j_0 + 1\}` (the left or the right prefixes,
    whichever cancel less, :func:`_prefix_difference`):

    .. math::
        q_j = \sum_m f_m [Q^m_L(r_j, x_2) - Q^m_L(r_j, x_1)], \quad
        a_j = \sum_m f_m Q^m_L(r_j, x_{end}), \quad
        B_{j,e} = C(y'_{e+1}) - C(y'_e), \quad
        C(y) = \sum_m f_m [C^m_L(r_j, x_2, y) - C^m_L(r_j, x_1, y)],

    with :math:`y'_e = y_e + T_0(1/\rho - 1/r_j)`; :math:`C` is evaluated at
    the knots ``t_edges`` and interpolated linearly in :math:`y` between
    them. Then, with :math:`w = (\rho - r_{j_0})/(r_{j_0+1} - r_{j_0})`,

    .. math::
        q = A\Big((1 - w)\frac{q_{j_0}}{a_{j_0}} + w\frac{q_{j_0+1}}{a_{j_0+1}}\Big)c_0',
        \quad
        b_e = A\Big((1 - w)\frac{B_{j_0,e}}{a_{j_0}} + w\frac{B_{j_0+1,e}}{a_{j_0+1}}\Big)c_0',
        \quad A = \exp((1 - w)\ln a_{j_0} + w\ln a_{j_0+1}).

    :math:`w = 0` gives the node :math:`j_0`, :math:`w = 1` the node
    :math:`j_0 + 1`, each times :math:`c_0'`. A charge or bin below
    :math:`-\text{rtol}\,a_j` refuses the pair; one within roundoff of zero is
    set to 0. The edges :math:`y_e` must lie in the window of ``t_edges``
    (before its first knot only if ``causal_zero`` and the first knot is
    :math:`\le 0`), and so must the aligned edges :math:`y'_e`, as in
    :meth:`~lighthit.muon.track_first_atlas.TrackFirstAtlas.query`: with a
    first knot above 0 the light between :math:`\tau = 0` and that knot is not
    stored, and clamping to it would drop that light silently.

    Parameters
    ----------
    rho, lo, hi, shift, density : (N,) arrays
        :math:`\rho` (m), :math:`u_1, u_2` (m), :math:`s_p` (ns), :math:`c_0'`
        (photons nm/m, as in the Notation table: the atlas prefixes are
        normalised to a unit :math:`c_0`, defined in
        :mod:`lighthit.muon.track_first_atlas`, so that :math:`c_0'` times the
        mixed prefix is the charge in pe).
    look : (N, 3) array
        Unit looks.
    edges : (E,) array
        Common time edges, ns.
    x_edges : (K + 1,) array
        Edges of the scaled source position :math:`x = u/\rho`.
    t_edges : (M + 1,) array
        Knots of the scaled time :math:`y`, ns/m.
    radii : (R,) array
        Radius nodes :math:`r_j`, m.
    powers : (MONOMIALS, 2) int array
        Monomial powers :math:`(i_m, j_m)` of :math:`n_x^i n_z^j`;
        ``MONOMIALS`` = 10 is defined in :mod:`lighthit.muon.track_first_atlas`.
    charge_left, charge_right : (R, K + 1, MONOMIALS) arrays
        Charge prefixes of all radii.
    cdf_left0, cdf_right0, cdf_left1, cdf_right1 : (K + 1, M + 1, MONOMIALS) arrays
        Time-CDF prefixes of the radii :math:`j_0` and :math:`j_0 + 1`.
    j0 : int
        Index of the lower radius node, :math:`r_{j_0} \le \rho \le r_{j_0+1}`.
    radial_origin : float
        :math:`T_0`, ns.
    causal_zero : bool
        Allow edges before the first :math:`y` (no light before :math:`\tau = 0`).
    q_out : (N,) array
        Charges, pe; written.
    bins_out : (N, E - 1) array
        Bins, pe; written where ``ok_out``.
    ok_out : (N,) bool array
        False where the scalar query would raise; written.

    Returns
    -------
    None
    """
    edge_count = len(edges)
    features = np.empty(powers.shape[0])
    cdf = np.empty(len(t_edges))
    stamp = np.full(len(t_edges), -1, np.int64)
    y_edges = np.empty(edge_count)
    y_aligned = np.empty(edge_count)
    values = np.empty(edge_count)
    q_node = np.empty(2)
    a_nodes = np.empty(2)
    bins_node = np.empty((2, edge_count - 1))
    cells = np.empty(2, np.int64)
    fractions = np.empty(2)
    early_edges_allowed = causal_zero and t_edges[0] <= 0
    for p in range(len(rho)):
        ok_out[p] = False
        r = rho[p]
        # 1. f_m = n_x^i n_z^j
        _look_monomials(n_x=look[p, 0], n_z=look[p, 2], powers=powers, features=features)
        # 2. x_1, x_2 inside the cells (roundoff clipped); y_e = (t_e - s_p)/rho inside the window
        if not _source_cells(u_1_m=lo[p], u_2_m=hi[p], rho_m=r, x_edges=x_edges, cells=cells, fractions=fractions):
            continue
        for e in range(edge_count):
            y_edges[e] = (edges[e] - shift[p]) / r
        if not _edges_inside_window(y_edges, t_edges, early_edges_allowed):
            continue
        # 3. q_j, B_{j,e}, a_j at the two radius nodes j0 and j0 + 1, with their checks
        good = _radial_node(
            p=p, node=0, j=j0, r=r, y_edges=y_edges, t_edges=t_edges, radii=radii,
            radial_origin=radial_origin, early_edges_allowed=early_edges_allowed,
            charge_left=charge_left, charge_right=charge_right, cdf_left=cdf_left0, cdf_right=cdf_right0,
            cells=cells, fractions=fractions, features=features, y_aligned=y_aligned, cdf=cdf,
            stamp=stamp, values=values, q_node=q_node, a_nodes=a_nodes, bins_node=bins_node)
        good = good and _radial_node(
            p=p, node=1, j=j0 + 1, r=r, y_edges=y_edges, t_edges=t_edges, radii=radii,
            radial_origin=radial_origin, early_edges_allowed=early_edges_allowed,
            charge_left=charge_left, charge_right=charge_right, cdf_left=cdf_left1, cdf_right=cdf_right1,
            cells=cells, fractions=fractions, features=features, y_aligned=y_aligned, cdf=cdf,
            stamp=stamp, values=values, q_node=q_node, a_nodes=a_nodes, bins_node=bins_node)
        if not good:
            continue
        # 4. A = a_j^(1-w) a_{j+1}^w, shapes mixed linearly, times c_0'
        w = (r - radii[j0]) / (radii[j0 + 1] - radii[j0])
        q_out[p] = _mix_radial_nodes(w, a_nodes, q_node) * density[p]
        for e in range(edge_count - 1):
            bins_out[p, e] = _mix_radial_nodes(w, a_nodes, bins_node[:, e]) * density[p]
        ok_out[p] = True


@njit(cache=True, nogil=True)
def _ge2_look_monomials(n_x, n_z, angular):
    r""":math:`g_m` of the order :math:`\ge 2` tables, written into ``angular`` (10 values).

    In the order :math:`1, n_x, n_z, n_x^2, n_x n_z, n_z^2, n_x^3, n_x^2 n_z,
    n_x n_z^2, n_z^3` (:data:`GE2_MONOMIALS`).
    """
    angular[0] = 1.
    angular[1] = n_x
    angular[2] = n_z
    angular[3] = n_x * n_x
    angular[4] = n_x * n_z
    angular[5] = n_z * n_z
    angular[6] = n_x * n_x * n_x
    angular[7] = n_x * n_x * n_z
    angular[8] = n_x * n_z * n_z
    angular[9] = n_z * n_z * n_z


@njit(cache=True, nogil=True)
def _ge2_endpoint(u, edges, coefficients, prefix, angular, frequencies, out):
    r"""Primitive of one order :math:`\ge 2` row at ``u`` (clamped), contracted with the look.

    .. math::
        P(u) = \sum_{m=0}^{9} g_m\Big(\Pi_{k,m} + \sum_n c_{k,n,m} P_n(\xi)\Big),
        \qquad \xi = 2\frac{u - u_k}{u_{k+1} - u_k} - 1,

    with :math:`k` the panel of :math:`u` (``panel``), :math:`P_n` Legendre
    polynomials (the recurrence :math:`nP_n = (2n - 1)\xi P_{n-1} -
    (n - 1)P_{n-2}`), :math:`\Pi` the prefix of the panels before :math:`k`
    and :math:`g_m` the ten monomials of the look (``angular``); one value
    per frequency :math:`f`: the tables have the flat column
    ``column = m * frequencies + f``. Written into ``out`` (length
    ``frequencies``).
    """
    edge_count = len(edges)
    u = min(max(u, edges[0]), edges[edge_count - 1])
    panel = min(max(np.searchsorted(edges, u, side='right') - 1, 0), edge_count - 2)
    xi = 2 * (u - edges[panel]) / (edges[panel + 1] - edges[panel]) - 1
    degree = coefficients.shape[1]
    legendre = np.empty(degree)
    legendre[0] = 1.
    if degree > 1:
        legendre[1] = xi
    for n in range(2, degree):
        legendre[n] = ((2 * n - 1) * xi * legendre[n - 1] - (n - 1) * legendre[n - 2]) / n
    for f in range(frequencies):
        out[f] = 0.
    for m in range(GE2_MONOMIALS):
        weight = angular[m]
        for f in range(frequencies):
            column = m * frequencies + f
            value = prefix[panel, column]
            for n in range(degree):
                value += coefficients[panel, n, column] * legendre[n]
            out[f] += weight * value


@njit(cache=True, nogil=True)
def _front_at(u, radius, lo, hi, clock, front, slowness):
    r"""Arrival time of the light front from the source at ``u``, to align rows in time.

    .. math::
        t(u) = \begin{cases} s\sqrt{R^2 + u^2} - \kappa u, & u < R\kappa/\phi \\
                             R\phi, & \text{beyond,} \end{cases}

    with :math:`u` clamped to :math:`[lo, hi]`, :math:`R` the radius,
    :math:`\kappa` the emission clock (ns/m), :math:`\phi` the front slowness
    ``front`` (ns/m, the time per metre of the light front along the line
    at the radius :math:`R`) and :math:`s = \sqrt{\kappa^2 + \phi^2}`
    (``slowness``).

    Beyond the stationary point the earliest light arrives at its minimum
    :math:`R\phi`. Derivation: :math:`dt/du = s u/\sqrt{R^2 + u^2} - \kappa`
    vanishes at :math:`s^2 u^2 = \kappa^2 (R^2 + u^2)`, that is
    :math:`\phi^2 u^2 = \kappa^2 R^2` (since :math:`s^2 - \kappa^2 =
    \phi^2`), :math:`u = R\kappa/\phi`; there :math:`\sqrt{R^2 + u^2} =
    R s/\phi` and :math:`t = R s^2/\phi - R\kappa^2/\phi = R\phi`. The
    caller uses it only for :math:`\phi > 0` (``align_front`` is set only
    then); for :math:`\phi = 0` the front has no shift.

    Example
    -------
    At the stationary point the two branches meet at :math:`R\phi`:

    (:math:`\kappa = 3.3` ns/m is close to :math:`1/c = 3.336` ns/m.)

    >>> kappa, phi = 3.3, 0.5
    >>> s = math.hypot(kappa, phi)
    >>> R = 4.0
    >>> u = R * kappa / phi
    >>> round(s * math.hypot(R, u) - kappa * u, 12), R * phi
    (2.0, 2.0)

    The function itself gives :math:`R\phi` at and beyond the stationary
    point, and the first branch before it (at :math:`u = 0` that is
    :math:`sR`):

    >>> round(_front_at(u=u, radius=R, lo=-100.0, hi=100.0, clock=kappa, front=phi, slowness=s), 12)
    2.0
    >>> _front_at(u=2 * u, radius=R, lo=-100.0, hi=100.0, clock=kappa, front=phi, slowness=s)
    2.0
    >>> round(_front_at(u=0.0, radius=R, lo=-100.0, hi=100.0, clock=kappa, front=phi, slowness=s) / s, 12)
    4.0
    """
    u = min(max(u, lo), hi)
    if u < radius * clock / front:
        return slowness * math.hypot(radius, u) - clock * u
    return radius * front


@njit(cache=True, nogil=True)
def _add_ge2_row(row, r, nodes, a, b, scaled, align_front, edges, coefficients, prefix, angular,
                 omega, clock, front, slowness, reach, value_a, value_b, result):
    r"""One row's term of the Lagrange sum of :func:`ge2_bracket`; returns its weight :math:`L_r`.

    :math:`L_r = \prod_{s \ne r}(\rho - \rho_s)/(\rho_r - \rho_s)`; adds
    :math:`L_r [P_r(a\sigma_r)\,e^{i\omega\Delta_r(a)} -
    P_r(b\sigma_r)\,e^{i\omega\Delta_r(b)}]` to ``result``, with
    :math:`\sigma_r = \rho_r/\rho` if ``scaled`` else 1.
    """
    node_radius = nodes[row]
    weight = 1.
    for other in range(3):
        if other != row:
            weight *= (r - nodes[other]) / (node_radius - nodes[other])
    scale = node_radius / r if scaled else 1.
    _ge2_endpoint(u=a * scale, edges=edges, coefficients=coefficients, prefix=prefix,
                  angular=angular, frequencies=len(omega), out=value_a)
    _ge2_endpoint(u=b * scale, edges=edges, coefficients=coefficients, prefix=prefix,
                  angular=angular, frequencies=len(omega), out=value_b)
    if align_front:
        first = edges[0]
        last = edges[len(edges) - 1]
        # Delta_r(u) = t(u; rho) - t(u sigma_r; rho_r)
        delta_a = (_front_at(u=a, radius=r, lo=-reach, hi=reach, clock=clock, front=front, slowness=slowness)
                   - _front_at(u=a * scale, radius=node_radius, lo=first, hi=last, clock=clock, front=front,
                               slowness=slowness))
        delta_b = (_front_at(u=b, radius=r, lo=-reach, hi=reach, clock=clock, front=front, slowness=slowness)
                   - _front_at(u=b * scale, radius=node_radius, lo=first, hi=last, clock=clock, front=front,
                               slowness=slowness))
        for f in range(len(omega)):
            value_a[f] *= complex(math.cos(delta_a * omega[f]), math.sin(delta_a * omega[f]))
            value_b[f] *= complex(math.cos(delta_b * omega[f]), math.sin(delta_b * omega[f]))
    for f in range(len(omega)):
        result[f] += weight * (value_a[f] - value_b[f])
    return weight


# 55 ms for 2,000 pairs of 5 m pieces at 10-12 m (one thread, 2026-12-12, loaded machine):
# NUMBA_NUM_THREADS=1 LIGHTHIT_DATA=... python scripts/time_atlas_batch.py
@njit(cache=True, nogil=True)
def ge2_bracket(rho: np.ndarray, look: np.ndarray, a: np.ndarray, b: np.ndarray, closest: np.ndarray,
                density: np.ndarray, nodes: np.ndarray, log_norms: np.ndarray, omega: np.ndarray,
                edges0: np.ndarray, coefficients0: np.ndarray, prefix0: np.ndarray,
                edges1: np.ndarray, coefficients1: np.ndarray, prefix1: np.ndarray,
                edges2: np.ndarray, coefficients2: np.ndarray, prefix2: np.ndarray,
                scaled: bool, align_front: bool, clock: float, front: float, radius_high: float,
                out: np.ndarray) -> None:
    r"""Order :math:`\ge 2` spectra of the pairs that share the three radial rows ``nodes``.

    .. math::
        S_p(\omega) = c_0'\, e^{i\omega t_c}\, \exp\Big(\sum_r L_r \ln N_r\Big)
        \sum_{r=0}^{2} L_r \left[P_r(a\sigma_r)\,e^{i\omega\Delta_r(a)} -
        P_r(b\sigma_r)\,e^{i\omega\Delta_r(b)}\right],

    with the Lagrange weights :math:`L_r = \prod_{s \ne r}(\rho - \rho_s)/(\rho_r - \rho_s)`
    over the nodes :math:`\rho_r`, :math:`\sigma_r = \rho_r/\rho` (``scaled``)
    or 1, :math:`P_r` of :func:`_ge2_endpoint`, the row normalisations
    :math:`N_r` (``log_norms`` = :math:`\ln N_r`), the closest-approach time
    :math:`t_c` and, with ``align_front``, the front shift
    :math:`\Delta_r(u) = t(u; \rho) - t(u\sigma_r; \rho_r)` of :func:`_front_at`.
    In :math:`t(u; \rho)`, :math:`u` is clamped to
    :math:`[-\sqrt{R_{high}^2 - \rho^2}, \sqrt{R_{high}^2 - \rho^2}]`; in
    :math:`t(u\sigma_r; \rho_r)`, :math:`u\sigma_r` is clamped to the first and
    last panel edges of row :math:`r`.
    The three rows are added in order by :func:`_add_ge2_row`. For
    :math:`\rho` equal to a node :math:`\rho_r` its weight is 1 and the
    others 0.

    Parameters
    ----------
    rho, a, b, closest, density : (N,) arrays
        :math:`\rho` (m), the ends :math:`a \ge b` (m), :math:`t_c` (ns), :math:`c_0'`.
    look : (N, 3) array
        Unit looks.
    nodes, log_norms : (3,) arrays
        :math:`\rho_r` (m) and :math:`\ln N_r`.
    omega : (F,) array
        :math:`\omega`, 1/ns.
    edges0, coefficients0, prefix0, edges1, coefficients1, prefix1, edges2, coefficients2, prefix2 : arrays
        Panel edges (m), Legendre coefficients and prefixes of the three
        rows, as in :func:`_ge2_endpoint`.
    scaled : bool
        Read the rows at :math:`u\sigma_r` (self-similar rows) instead of
        at :math:`u`.
    align_front : bool
        Apply the phase :math:`e^{i\omega\Delta_r}`; needs ``front > 0``.
    clock, front : float
        :math:`\kappa`, :math:`\phi`, ns/m.
    radius_high : float
        Outer radius of the window, m; the reach :math:`\sqrt{R^2 - \rho^2}` clamps :math:`u`.
    out : (N, F) complex array
        :math:`S_p(\omega)`; written.

    Returns
    -------
    None
    """
    frequencies = len(omega)
    angular = np.empty(GE2_MONOMIALS)
    value_a = np.empty(frequencies, np.complex128)
    value_b = np.empty(frequencies, np.complex128)
    result = np.empty(frequencies, np.complex128)
    slowness = math.hypot(clock, front) if front > 0 else 0.
    for p in range(len(rho)):
        r = rho[p]
        # 1. g_m = n_x^i n_z^j
        _ge2_look_monomials(look[p, 0], look[p, 2], angular)
        # reach: u in [-sqrt(R^2 - rho^2), sqrt(R^2 - rho^2)]
        reach = math.sqrt(max(0., radius_high * radius_high - r * r))
        for f in range(frequencies):
            result[f] = 0.
        # 4. result = sum_r L_r [P_r(a sigma_r) e^{i omega Delta_r(a)} - P_r(b sigma_r) e^{i omega Delta_r(b)}]
        #    and ln_scale = sum_r L_r ln N_r
        ln_scale = 0.
        weight = _add_ge2_row(
            row=0, r=r, nodes=nodes, a=a[p], b=b[p], scaled=scaled, align_front=align_front,
            edges=edges0, coefficients=coefficients0, prefix=prefix0, angular=angular, omega=omega,
            clock=clock, front=front, slowness=slowness, reach=reach,
            value_a=value_a, value_b=value_b, result=result)
        ln_scale += weight * log_norms[0]
        weight = _add_ge2_row(
            row=1, r=r, nodes=nodes, a=a[p], b=b[p], scaled=scaled, align_front=align_front,
            edges=edges1, coefficients=coefficients1, prefix=prefix1, angular=angular, omega=omega,
            clock=clock, front=front, slowness=slowness, reach=reach,
            value_a=value_a, value_b=value_b, result=result)
        ln_scale += weight * log_norms[1]
        weight = _add_ge2_row(
            row=2, r=r, nodes=nodes, a=a[p], b=b[p], scaled=scaled, align_front=align_front,
            edges=edges2, coefficients=coefficients2, prefix=prefix2, angular=angular, omega=omega,
            clock=clock, front=front, slowness=slowness, reach=reach,
            value_a=value_a, value_b=value_b, result=result)
        ln_scale += weight * log_norms[2]
        # 4. S_p = c_0' exp(ln_scale) e^{i omega t_c} result
        amplitude = math.exp(ln_scale) * density[p]
        for f in range(frequencies):
            phase = closest[p] * omega[f]
            out[p, f] = result[f] * amplitude * complex(math.cos(phase), math.sin(phase))
