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

=========================  ===================================  ==========
symbol                     name in the code                     unit
=========================  ===================================  ==========
:math:`p`                  pair (piece, OM)                     --
:math:`\rho`               distance of the OM from the line     m
                           of the piece (``rho``)
:math:`\hat n`             look of the OM in the frame of the   1
                           track (``look``)
:math:`r_j`                radius nodes of the atlas            m
:math:`x = u/\rho`         scaled source position               1
:math:`y`                  scaled time (``t_edges``)            ns/m
:math:`f_m(\hat n)`        monomials of the look (``features``) 1
:math:`c_0'`               :math:`c_0` per metre (``density``)  photons nm/m
:math:`T_0`                ``radial_origin``                    ns
:math:`\omega`             frequencies of the order             1/ns
                           :math:`\ge 2` spectra
=========================  ===================================  ==========

Method
------
* :func:`first_bracket`: step 3 of :mod:`lighthit.muon.track_first_atlas`
  for every pair of one bracket :math:`[r_j, r_{j+1}]`; the scalar
  reference is :meth:`lighthit.muon.track_first_atlas.TrackFirstQueries.query`
  (``tests/test_atlas_batch.py`` compares them pair by pair).
* :func:`ge2_bracket`: the order :math:`\ge 2` spectrum of every pair from
  three radial rows; the scalar reference is
  :meth:`lighthit.muon.track_ge2_atlas.DiskTrackGe2Atlas.segment` (same test).
"""
import math

import numpy as np
from numba import njit

from .track_first_atlas import NEGATIVE_RECONSTRUCTION_RTOL, SOURCE_RANGE_ROUNDOFF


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


# 22 ms for 2,000 pairs of one radial bracket with 100 time bins (one thread, 2026-12-12,
# loaded machine): NUMBA_NUM_THREADS=1 LIGHTHIT_DATA=... python scripts/time_atlas_batch.py
@njit(cache=True, nogil=True)
def first_bracket(rho, look, lo, hi, shift, density, edges, x_edges, t_edges, radii, powers,
                  charge_left, charge_right, cdf_left0, cdf_right0, cdf_left1, cdf_right1, j0,
                  radial_origin, causal_zero, q_out, bins_out, ok_out):
    r"""Order 1 of the pairs whose :math:`\rho` lies in :math:`[r_{j_0}, r_{j_0+1}]`.

    For every pair, with :math:`x_{1,2} = u_{1,2}/\rho`, the time edges
    :math:`y_e = (t_e - s_p)/\rho` (``edges - shift``) and at each radius
    :math:`j \in \{j_0, j_0 + 1\}`:

    .. math::
        q_j = \sum_m f_m [Q^m_L(r_j, x_2) - Q^m_L(r_j, x_1)], \quad
        a_j = \sum_m f_m Q^m_L(r_j, x_{end}), \quad
        B_{j,e} = \Delta_e \sum_m f_m [C^m(r_j, x_2, y'_e) - C^m(r_j, x_1, y'_e)],

    :math:`y'_e = y_e + T_0(1/\rho - 1/r_j)`, the left or the right prefixes
    whichever cancel less; then

    .. math::
        q = A\Big((1 - w)\frac{q_{j_0}}{a_{j_0}} + w\frac{q_{j_0+1}}{a_{j_0+1}}\Big)c_0',
        \qquad A = \exp((1 - w)\ln a_{j_0} + w\ln a_{j_0+1}),

    and the bins likewise.

    Parameters
    ----------
    rho, lo, hi, shift, density : (N,) arrays
        :math:`\rho` (m), :math:`u_1, u_2` (m), :math:`s_p` (ns), :math:`c_0'`.
    look : (N, 3) array
        Unit looks.
    edges : (E,) array
        Common time edges, ns.
    x_edges, t_edges, radii : arrays
        The grid of the atlas.
    powers : (10, 2) int array
        Monomial powers.
    charge_left, charge_right : (R, K + 1, 10) arrays
        Charge prefixes of all radii.
    cdf_left0, cdf_right0, cdf_left1, cdf_right1 : (K + 1, M + 1, 10) arrays
        Time-CDF prefixes of the radii :math:`j_0` and :math:`j_0 + 1`.
    j0 : int
        The bracket.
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
    x_count = len(x_edges)
    time_count = len(t_edges)
    edge_count = len(edges)
    monomials = powers.shape[0]
    low = x_edges[0]
    high = x_edges[x_count - 1]
    tolerance_low = SOURCE_RANGE_ROUNDOFF * max(1., abs(low))
    tolerance_high = SOURCE_RANGE_ROUNDOFF * max(1., abs(high))
    features = np.empty(monomials)
    cdf = np.empty(time_count)
    stamp = np.full(time_count, -1, np.int64)
    time = np.empty(edge_count)
    aligned = np.empty(edge_count)
    values = np.empty(edge_count)
    q_node = np.empty(2)
    total_node = np.empty(2)
    bins_node = np.empty((2, edge_count - 1))
    cells = np.empty(2, np.int64)
    fractions = np.empty(2)
    ends = np.empty(4)
    for p in range(len(rho)):
        ok_out[p] = False
        r = rho[p]
        # f_m = n_x^i n_z^j
        for m in range(monomials):
            features[m] = look[p, 0] ** powers[m, 0] * look[p, 2] ** powers[m, 1]
        # x_1, x_2 inside the cells (roundoff clipped), their cells and fractions
        x_low = lo[p] / r
        x_high = hi[p] / r
        if (not (np.isfinite(x_low) and np.isfinite(x_high)) or x_low > x_high
                or x_low < low - tolerance_low or x_high > high + tolerance_high):
            continue
        x_low = min(max(x_low, low), high)
        x_high = min(max(x_high, low), high)
        for k in range(2):
            x = x_low if k == 0 else x_high
            i = min(max(np.searchsorted(x_edges, x, side='right') - 1, 0), x_count - 2)
            cells[k] = i
            fractions[k] = (x - x_edges[i]) / (x_edges[i + 1] - x_edges[i])
        # y_e = (t_e - s_p)/rho inside the window
        for e in range(edge_count):
            time[e] = (edges[e] - shift[p]) / r
        if ((time[0] < t_edges[0] and not (causal_zero and t_edges[0] <= 0))
                or time[edge_count - 1] > t_edges[time_count - 1]):
            continue
        good = True
        for node in range(2):
            j = j0 + node
            cdf_left = cdf_left0 if node == 0 else cdf_left1
            cdf_right = cdf_right0 if node == 0 else cdf_right1
            # q_j: the charge prefixes at x_1, x_2, left and right
            for side in range(2):
                prefix = charge_left if side == 0 else charge_right
                for k in range(2):
                    i = cells[k]
                    f = fractions[k]
                    value = 0.
                    for m in range(monomials):
                        value += ((1 - f) * prefix[j, i, m] + f * prefix[j, i + 1, m]) * features[m]
                    ends[2 * side + k] = value
            q = (ends[1] - ends[0] if abs(ends[0]) + abs(ends[1]) <= abs(ends[2]) + abs(ends[3])
                 else ends[2] - ends[3])
            # y'_e = y_e + T_0 (1/rho - 1/r_j)
            shift_rows = radial_origin * (1 / r - 1 / radii[j])
            for e in range(edge_count):
                aligned[e] = time[e] + shift_rows
            if aligned[edge_count - 1] > t_edges[time_count - 1] or (aligned[0] < t_edges[0] and not causal_zero):
                good = False
                break
            # the time CDF only at the knots the edges fall between
            tag = 2 * p + node
            for e in range(edge_count):
                y = aligned[e]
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
                        left_low = 0.
                        left_high = 0.
                        right_low = 0.
                        right_high = 0.
                        i = cells[0]
                        f = fractions[0]
                        for m in range(monomials):
                            left_low += ((1 - f) * cdf_left[i, t, m] + f * cdf_left[i + 1, t, m]) * features[m]
                            right_low += ((1 - f) * cdf_right[i, t, m] + f * cdf_right[i + 1, t, m]) * features[m]
                        i = cells[1]
                        f = fractions[1]
                        for m in range(monomials):
                            left_high += ((1 - f) * cdf_left[i, t, m] + f * cdf_left[i + 1, t, m]) * features[m]
                            right_high += ((1 - f) * cdf_right[i, t, m] + f * cdf_right[i + 1, t, m]) * features[m]
                        cdf[t] = (left_high - left_low if abs(left_low) + abs(left_high) <= abs(right_low) + abs(right_high)
                                  else right_low - right_high)
                values[e] = _interp_sorted(y, t_edges, cdf)
            # a_j and the sign checks of the scalar query
            total = 0.
            for m in range(monomials):
                total += charge_left[j, x_count - 1, m] * features[m]
            tolerance = NEGATIVE_RECONSTRUCTION_RTOL * total
            if total <= 0 or q < -tolerance:
                good = False
                break
            for e in range(edge_count - 1):
                b = values[e + 1] - values[e]
                if b < -tolerance:
                    good = False
                    break
                bins_node[node, e] = max(b, 0.)
            if not good:
                break
            q_node[node] = max(q, 0.)
            total_node[node] = total
        if not good:
            continue
        # A = a_j^(1-w) a_{j+1}^w, shapes mixed linearly, times c_0'
        w = (r - radii[j0]) / (radii[j0 + 1] - radii[j0])
        amplitude = math.exp((1 - w) * math.log(total_node[0]) + w * math.log(total_node[1]))
        q_out[p] = amplitude * ((1 - w) * q_node[0] / total_node[0] + w * q_node[1] / total_node[1]) * density[p]
        for e in range(edge_count - 1):
            bins_out[p, e] = (amplitude * ((1 - w) * bins_node[0, e] / total_node[0]
                                           + w * bins_node[1, e] / total_node[1]) * density[p])
        ok_out[p] = True


@njit(cache=True, nogil=True)
def _ge2_endpoint(u, edges, coefficients, prefix, angular, frequencies, out):
    r"""Primitive of one order :math:`\ge 2` row at ``u`` (clamped), contracted with the look.

    .. math::
        P(u) = \sum_{m=0}^{9} g_m\Big(\Pi_{k,m} + \sum_n c_{k,n,m} P_n(\xi)\Big),
        \qquad \xi = 2\frac{u - u_k}{u_{k+1} - u_k} - 1,

    with :math:`k` the panel of :math:`u`, :math:`P_n` Legendre polynomials,
    :math:`\Pi` the prefix of the panels before :math:`k` and :math:`g_m`
    the ten angular monomials of the look (``angular``); one value per
    frequency (index ``m * frequencies + f`` of the tables).
    """
    edge_count = len(edges)
    u = min(max(u, edges[0]), edges[edge_count - 1])
    panel = min(max(np.searchsorted(edges, u, side='right') - 1, 0), edge_count - 2)
    x = 2 * (u - edges[panel]) / (edges[panel + 1] - edges[panel]) - 1
    degree = coefficients.shape[1]
    legendre = np.empty(degree)
    legendre[0] = 1.
    if degree > 1:
        legendre[1] = x
    for n in range(2, degree):
        legendre[n] = ((2 * n - 1) * x * legendre[n - 1] - (n - 1) * legendre[n - 2]) / n
    for f in range(frequencies):
        out[f] = 0.
    for m in range(10):
        weight = angular[m]
        for f in range(frequencies):
            k = m * frequencies + f
            value = prefix[panel, k]
            for n in range(degree):
                value += coefficients[panel, n, k] * legendre[n]
            out[f] += weight * value


@njit(cache=True, nogil=True)
def _front_at(u, radius, lo, hi, clock, front, slowness):
    r"""Arrival time of the light front from the source at ``u``, to align rows in time.

    .. math::
        t(u) = \begin{cases} s\sqrt{R^2 + u^2} - \kappa u, & u < R\kappa/\phi \\
                             R\phi, & \text{beyond,} \end{cases}

    with :math:`u` clamped to :math:`[lo, hi]`, :math:`R` the radius,
    :math:`\kappa` the emission clock (ns/m), :math:`\phi` the front slowness
    and :math:`s = \sqrt{\kappa^2 + \phi^2}`: beyond the stationary point
    the earliest light arrives at its minimum :math:`R\phi`.
    """
    u = min(max(u, lo), hi)
    if u < radius * clock / front:
        return slowness * math.hypot(radius, u) - clock * u
    return radius * front


# 55 ms for 2,000 pairs of 5 m pieces at 10-12 m (one thread, 2026-12-12, loaded machine):
# NUMBA_NUM_THREADS=1 LIGHTHIT_DATA=... python scripts/time_atlas_batch.py
@njit(cache=True, nogil=True)
def ge2_bracket(rho, look, a, b, closest, density, nodes, log_norms, omega,
                edges0, coefficients0, prefix0, edges1, coefficients1, prefix1, edges2, coefficients2, prefix2,
                scaled, align_front, clock, front, radius_high, out):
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
        Panel edges, Legendre coefficients and prefixes of the three rows.
    scaled, align_front : bool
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
    angular = np.empty(10)
    value_a = np.empty(frequencies, np.complex128)
    value_b = np.empty(frequencies, np.complex128)
    result = np.empty(frequencies, np.complex128)
    slowness = math.hypot(clock, front) if front > 0 else 0.
    for p in range(len(rho)):
        r = rho[p]
        x = look[p, 0]
        z = look[p, 2]
        angular[0] = 1.
        angular[1] = x
        angular[2] = z
        angular[3] = x * x
        angular[4] = x * z
        angular[5] = z * z
        angular[6] = x * x * x
        angular[7] = x * x * z
        angular[8] = x * z * z
        angular[9] = z * z * z
        reach = math.sqrt(max(0., radius_high * radius_high - r * r))
        for f in range(frequencies):
            result[f] = 0.
        scale_log = 0.
        for row in range(3):
            # Lagrange weight L_r of the row
            node = nodes[row]
            weight = 1.
            for other in range(3):
                if other != row:
                    weight *= (r - nodes[other]) / (node - nodes[other])
            scale = node / r if scaled else 1.
            if row == 0:
                row_edges = edges0
                row_coefficients = coefficients0
                row_prefix = prefix0
            elif row == 1:
                row_edges = edges1
                row_coefficients = coefficients1
                row_prefix = prefix1
            else:
                row_edges = edges2
                row_coefficients = coefficients2
                row_prefix = prefix2
            _ge2_endpoint(u=a[p] * scale, edges=row_edges, coefficients=row_coefficients, prefix=row_prefix,
                          angular=angular, frequencies=frequencies, out=value_a)
            _ge2_endpoint(u=b[p] * scale, edges=row_edges, coefficients=row_coefficients, prefix=row_prefix,
                          angular=angular, frequencies=frequencies, out=value_b)
            if align_front:
                first, last = row_edges[0], row_edges[len(row_edges) - 1]
                front_a = _front_at(u=a[p], radius=r, lo=-reach, hi=reach, clock=clock, front=front,
                                    slowness=slowness)
                row_front_a = _front_at(u=a[p] * scale, radius=node, lo=first, hi=last, clock=clock, front=front,
                                        slowness=slowness)
                front_b = _front_at(u=b[p], radius=r, lo=-reach, hi=reach, clock=clock, front=front,
                                    slowness=slowness)
                row_front_b = _front_at(u=b[p] * scale, radius=node, lo=first, hi=last, clock=clock, front=front,
                                        slowness=slowness)
                for f in range(frequencies):
                    value_a[f] *= complex(math.cos((front_a - row_front_a) * omega[f]), math.sin((front_a - row_front_a) * omega[f]))
                    value_b[f] *= complex(math.cos((front_b - row_front_b) * omega[f]), math.sin((front_b - row_front_b) * omega[f]))
            for f in range(frequencies):
                result[f] += weight * (value_a[f] - value_b[f])
            scale_log += weight * log_norms[row]
        amplitude = math.exp(scale_log) * density[p]
        for f in range(frequencies):
            phase = closest[p] * omega[f]
            out[p, f] = result[f] * amplitude * complex(math.cos(phase), math.sin(phase))
