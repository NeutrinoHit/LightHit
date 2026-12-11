"""Numba kernel of :mod:`lighthit.direct_ring` (see its docstring for the formulas)."""
from __future__ import annotations

from collections import namedtuple

import numpy as np
from numba import njit, prange

from .constants import C_VACUUM_M_PER_NS


# The arguments of :func:`order0`, grouped by origin.
#: radiating elements (``sigma``, ``kappa``: their direction spread, 0 for sharp ones)
Steps = namedtuple("Steps", "start direction length c0 c2 beta t_start t_end sigma kappa")
#: medium, OM, cap-band, sub-band and string tables of one kernel (lighthit.direct_ring.RingTables)
Tables = namedtuple("Tables", (
    "pos ori area R n ng mu eg lam0 dlam knots acc n_max n_min spec_max mu_min "
    "band band_y0 band_dly band_xo band_y1 sub_n sub_vg sub_ln0 sub_ln2 sub_dr "
    "s_cx s_cy s_dev s_start s_count om_order om_z"))
#: where the cone's direction density is sampled for its peak, in spread sigmas about the cone
PEAK_SAMPLES_SIGMA = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
#: per-OM time origin and the uniform bins
Clock = namedtuple("Clock", "origins edge0 bin_w n_bins")
#: numerical choices (lighthit.direct_ring.RingConfig, as nodes and numbers)
Numerics = namedtuple("Numerics", (
    "end_x end_w inner_x inner_w piece_m pair_tol spread_switch spread_sigmas spread_x spread_w "
    "band_sigma cap0_x cap0_w cap2_x cap2_w cap6_x cap6_w peak_margin shared_ratio cap_mid_y chunks"))


@njit(cache=True, nogil=True, inline="always")
def _lambda_of_n(n_t, lam0, dlam, value):
    """Wavelength where the decreasing phase index equals ``value`` (clipped)."""
    if value >= n_t[0]:
        return lam0
    m = len(n_t) - 1
    if value <= n_t[m]:
        return lam0 + m * dlam
    lo, hi = 0, m
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if n_t[mid] > value:
            lo = mid
        else:
            hi = mid
    return lam0 + (lo + (n_t[lo] - value) / (n_t[lo] - n_t[hi])) * dlam


@njit(cache=True, nogil=True, inline="always")
def _add_range(om_z, om_order, i0, m, z0, z1, cand, nc):
    lo, hi = i0, i0 + m
    while lo < hi:
        mid = (lo + hi) >> 1
        if om_z[mid] < z0:
            lo = mid + 1
        else:
            hi = mid
    t = lo
    while t < i0 + m and om_z[t] <= z1:
        cand[nc] = om_order[t]
        nc += 1
        t += 1
    return nc


@njit(cache=True, nogil=True)
def _candidates(sx, sy, sz, dx, dy, dz, th_min, th_max, R,
                s_cx, s_cy, s_dev, s_start, s_count, om_order, om_z, cand, pts, r_cut=np.inf):
    """OMs of the strings crossed by the cone band [th_min, th_max] (widened per string),
    within ``r_cut`` of the point (``inf``: no cut)."""
    nc = 0
    cut = r_cut < np.inf
    for s in range(len(s_cx)):
        i0, m = s_start[s], s_count[s]
        a, b = s_cx[s] - sx, s_cy[s] - sy
        h = np.sqrt(a * a + b * b)
        dev = s_dev[s]
        if cut and h - dev > r_cut:
            continue
        if h <= dev + R + 1.0:
            if cut:
                nc = _add_range(om_z, om_order, i0, m, sz - r_cut, sz + r_cut, cand, nc)
            else:
                for t in range(m):
                    cand[nc] = om_order[i0 + t]
                    nc += 1
            continue
        delta = np.arcsin(min(1.0, (R + dev) / (h - dev)))
        c_hi = np.cos(max(th_min - delta, 0.0))
        c_lo = np.cos(min(th_max + delta, np.pi))
        k = a * dx + b * dy
        zlo = om_z[i0] - sz - 1.0
        zhi = om_z[i0 + m - 1] - sz + 1.0
        if cut:
            zlo = max(zlo, -r_cut)
            zhi = min(zhi, r_cut)
            if zhi <= zlo:
                continue
        npt = 2
        pts[0] = zlo
        pts[1] = zhi
        for ci in range(2):
            c = c_lo if ci == 0 else c_hi
            A = dz * dz - c * c
            B = 2.0 * k * dz
            C = k * k - c * c * h * h
            if abs(A) < 1e-14:
                if B != 0.0:
                    z = -C / B
                    if zlo < z < zhi:
                        pts[npt] = z
                        npt += 1
            else:
                disc = B * B - 4.0 * A * C
                if disc >= 0.0:
                    sq = np.sqrt(disc)
                    z = (-B - sq) / (2.0 * A)
                    if zlo < z < zhi:
                        pts[npt] = z
                        npt += 1
                    z = (-B + sq) / (2.0 * A)
                    if zlo < z < zhi:
                        pts[npt] = z
                        npt += 1
        for x_ in range(1, npt):
            v_ = pts[x_]
            y_ = x_ - 1
            while y_ >= 0 and pts[y_] > v_:
                pts[y_ + 1] = pts[y_]
                y_ -= 1
            pts[y_ + 1] = v_
        u_keep, v_keep, have = 0.0, 0.0, False
        for q_ in range(npt - 1):
            u, v = pts[q_], pts[q_ + 1]
            if v <= u:
                continue
            mid = 0.5 * (u + v)
            f = (k + mid * dz) / np.sqrt(h * h + mid * mid)
            if c_lo <= f <= c_hi:
                if have and u <= v_keep:
                    v_keep = v
                else:
                    if have:
                        nc = _add_range(om_z, om_order, i0, m, sz + u_keep - 1.0,
                                        sz + v_keep + 1.0, cand, nc)
                    u_keep, v_keep, have = u, v, True
        if have:
            nc = _add_range(om_z, om_order, i0, m, sz + u_keep - 1.0, sz + v_keep + 1.0, cand, nc)
    return nc


@njit(cache=True, nogil=True, inline="always")
def _i0e(z):
    """exp(-z) I0(z), z >= 0: power series up to 15, the asymptotic series above."""
    if z <= 15.0:
        term = 1.0
        total = 1.0
        q = 0.25 * z * z
        k = 1
        while True:
            term *= q / (k * k)
            total += term
            if term < 1e-17 * total:
                break
            k += 1
        return total * np.exp(-z)
    a = 1.0
    total = 1.0
    for k in range(1, 12):
        a *= (2.0 * k - 1.0) * (2.0 * k - 1.0) / (8.0 * k * z)
        total += a
    return total / np.sqrt(2.0 * np.pi * z)


@njit(cache=True, nogil=True, inline="always")
def _vmf_ring(kappa, alpha, theta):
    """Photon direction density (per steradian, unit total) at angle ``alpha`` from the
    mean direction: a cone of half angle ``theta`` about a direction drawn from
    vMF(kappa) around it, kappa/(4 pi sinh kappa) exp(kappa cos a cos t) I0(kappa sin a sin t)."""
    z = kappa * np.sin(alpha) * np.sin(theta)
    lead = kappa / (2.0 * np.pi * (-np.expm1(-2.0 * kappa)))
    return lead * np.exp(-kappa * (1.0 - np.cos(alpha - theta))) * _i0e(z)


@njit(cache=True, nogil=True, inline="always")
def _vmf_ring_cap(kappa, alpha, theta, rho, cap_x, cap_w):
    """Mean of :func:`_vmf_ring` over the cap of angular radius ``rho`` about the OM
    centre (at ``alpha``): Gauss-Legendre in the squared radius (``cap_x``, ``cap_w``)
    times ``2 m`` azimuths; the centre alone when ``cap_x`` has no node."""
    m = len(cap_x)
    if m == 0:
        return _vmf_ring(kappa, alpha, theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    total = 0.0
    for i in range(m):
        a = rho * np.sqrt(0.5 * (cap_x[i] + 1.0))
        cos_a, sin_a = np.cos(a), np.sin(a)
        for jb in range(2 * m):
            b = 2.0 * np.pi * (jb + 0.5) / (2 * m)
            cpsi = min(max(ca * cos_a + sa * sin_a * np.cos(b), -1.0), 1.0)
            total += 0.5 * cap_w[i] / (2 * m) * _vmf_ring(kappa, np.arccos(cpsi), theta)
    return total


@njit(cache=True, nogil=True, inline="always")
def _semi_band(table, y0, dly, x_over, x, y):
    x = abs(x)
    if y < y0:
        return np.sqrt(1.0 - x * x) if x < 1.0 else 0.0
    rows, cols = table.shape
    fr = np.log(y / y0) / dly
    i = min(int(fr), rows - 2)
    u = min(fr - i, 1.0)
    out = 0.0
    for k in range(2):
        yk = y0 * np.exp((i + k) * dly)
        fc = x / (1.0 + x_over * yk) * (cols - 1)
        j = int(fc)
        if j >= cols - 1:
            continue
        v = fc - j
        val = table[i + k, j] + v * (table[i + k, j + 1] - table[i + k, j])
        out += val * (u if k == 1 else 1.0 - u)
    return out


@njit(cache=True, nogil=True, inline="always")
def _ln_table(table, dr, r, k):
    """Row ``k`` of a table on the grid ``j dr``, linear in r (0 beyond its end)."""
    f = r / dr
    j = int(f)
    if j >= table.shape[1] - 1:
        return 0.0
    u = f - j
    return table[k, j] + u * (table[k, j + 1] - table[k, j])


@njit(cache=True, nogil=True, inline="always")
def _cap_light(r, R, sub_ln0, sub_dr):
    """``Omega(r) / (pi R^2)`` times the light of all sub-bands at distance ``r`` (last row
    of ``sub_ln0``): the factor of a pair's charge that depends on ``r`` alone."""
    omega = 2.0 * np.pi * (1.0 - np.sqrt(1.0 - min((R / r) ** 2, 1.0)))
    return omega / (np.pi * R * R) * _ln_table(sub_ln0, sub_dr, r, sub_ln0.shape[0] - 1)


@njit(cache=True, nogil=True)
def _smeared_pair(j, r, alpha, rho, pref, b, sg, kap, w0, w2, te, p_max, t, clock, num,
                  brk, q, bins, skipped):
    """Order 0 of one step piece whose direction is spread (vMF, transverse sigma ``sg``)
    at one OM. Returns 1 when evaluated, 0 when skipped by the bound.

    Narrow spreads (``sg <= band_sigma``, the cap not much smaller than ``sg``): the
    semicircle of the cap convolved with a Gaussian across the cone, wavelength by
    wavelength. Wider ones: the vMF-smeared cone, averaged over the cap, in the
    wavelength sub-bands of ``sub_n`` (the light of each from the tables ``sub_ln0``,
    ``sub_ln2`` of ``ln int eps g exp(-mu r) / lambda^2 [/ n^2] dlambda``)."""
    n_t, ng_t, mu_t, eg_t, lam0, dlam = t.n, t.ng, t.mu, t.eg, t.lam0, t.dlam
    knots, spec_max, mu_min, n_min, R = t.knots, t.spec_max, t.mu_min, t.n_min, t.R
    band, band_y0, band_dly, band_xo, band_y1 = t.band, t.band_y0, t.band_dly, t.band_xo, t.band_y1
    sub_n, sub_vg, sub_ln0, sub_ln2, sub_dr = t.sub_n, t.sub_vg, t.sub_ln0, t.sub_ln2, t.sub_dr
    origins, edge0, bin_w, n_bins = clock.origins, clock.edge0, clock.bin_w, clock.n_bins
    end_x, end_w, inner_x, inner_w = num.end_x, num.end_w, num.spread_x, num.spread_w
    pair_tol, switch, ksig, band_sigma = num.pair_tol, num.spread_switch, num.spread_sigmas, num.band_sigma
    cap0_x, cap0_w, cap2_x, cap2_w, cap6_x, cap6_w = num.cap0_x, num.cap0_w, num.cap2_x, num.cap2_w, num.cap6_x, num.cap6_w
    last = len(n_t) - 2
    y = sg / rho
    if y >= switch:
        cap_x, cap_w = cap0_x, cap0_w
    elif y >= num.cap_mid_y:
        cap_x, cap_w = cap2_x, cap2_w
    else:
        cap_x, cap_w = cap6_x, cap6_w
    if (sg > band_sigma or y >= band_y1) and b * n_min > 1.0:
        light0 = _ln_table(sub_ln0, sub_dr, r, sub_ln0.shape[0] - 1)
        th_lo = np.arccos(1.0 / (b * sub_n[0]))
        th_hi = np.arccos(1.0 / (b * sub_n[len(sub_n) - 1]))
        if pair_tol > 0.0:
            # i0e <= 1: the density is below lead exp(-kappa (1 - cos d)), d the least angle
            # from the cap to the cones of the band
            gap = max(max(th_lo, th_hi) - alpha, alpha - min(th_lo, th_hi), 0.0)
            gap = max(gap - rho - 0.5 * abs(th_hi - th_lo), 0.0)
            lead = kap / (2.0 * np.pi * (-np.expm1(-2.0 * kap)))
            p_up = min(lead * np.exp(-kap * (1.0 - np.cos(gap))), p_max)
            bound = pref * np.pi * np.pi * rho * rho * p_up * w0 * light0
            if bound < pair_tol:
                skipped[j] += bound
                return 0
        # one angular factor for the whole band when the spread is much wider than it
        shared = sg > num.shared_ratio * abs(th_hi - th_lo)
        if shared:
            pshared = _vmf_ring_cap(kap, alpha, 0.5 * (th_lo + th_hi), rho, cap_x, cap_w)
        total = 0.0
        for k in range(len(sub_n)):
            if shared:
                pbar = pshared
            else:
                cth = 1.0 / (b * sub_n[k])
                pbar = _vmf_ring_cap(kap, alpha, np.arccos(cth), rho, cap_x, cap_w)
            val = pref * np.pi * np.pi * rho * rho * pbar * (
                w0 * _ln_table(sub_ln0, sub_dr, r, k) + w2 * _ln_table(sub_ln2, sub_dr, r, k))
            if val <= 0.0:
                continue
            total += val
            vg = sub_vg[k]
            t_c = te + r / vg - origins[j] - edge0
            ib = int(np.floor(t_c / bin_w))
            early = 0.0
            if t_c - R / vg < ib * bin_w:
                s_e = (t_c - ib * bin_w) * vg / R
                early = 1.0 - s_e * s_e
            if 0 <= ib < n_bins:
                bins[j, ib] += val * (1.0 - early)
            if 0 <= ib - 1 < n_bins:
                bins[j, ib - 1] += val * early
        q[j] += total
        return 1
    exact = sg > band_sigma or y >= band_y1     # partial band of a slow step: per wavelength
    if exact:
        la = lam0
        lb = _lambda_of_n(n_t, lam0, dlam, 1.0 / b)
        if lb <= la:
            return 0
        if pair_tol > 0.0:
            bound = (pref * np.pi * np.pi * rho * rho * p_max * w0 * spec_max * np.exp(-mu_min * r)
                     * (lb - la))
            if bound < pair_tol:
                skipped[j] += bound
                return 0
        nb_ = 0
        brk[nb_] = la
        nb_ += 1
    else:
        a_hi = min(alpha + rho + ksig * sg, 0.5 * np.pi - 1e-9)
        a_lo = max(alpha - rho - ksig * sg, 0.0)
        la = _lambda_of_n(n_t, lam0, dlam, 1.0 / (b * np.cos(a_hi)))
        lb = _lambda_of_n(n_t, lam0, dlam, 1.0 / (b * np.cos(a_lo)))
        if lb <= la:
            return 0
        if pair_tol > 0.0:
            bound = (pref * rho * w0 * spec_max * np.exp(-mu_min * r)
                     / np.sin(max(a_lo, 1e-3)) * (lb - la))
            if bound < pair_tol:
                skipped[j] += bound
                return 0
        nb_ = 0
        brk[nb_] = la
        nb_ += 1
        for edge in (alpha - rho, alpha + rho):          # the edges of the semicircle
            if 0.0 < edge < 0.5 * np.pi:
                le = _lambda_of_n(n_t, lam0, dlam, 1.0 / (b * np.cos(edge)))
                if la < le < lb:
                    brk[nb_] = le
                    nb_ += 1
    for kk in range(len(knots)):
        if la < knots[kk] < lb:
            brk[nb_] = knots[kk]
            nb_ += 1
    brk[nb_] = lb
    nb_ += 1
    for x_ in range(1, nb_):                             # insertion sort of the breaks
        v_ = brk[x_]
        y_ = x_ - 1
        while y_ >= 0 and brk[y_] > v_:
            brk[y_ + 1] = brk[y_]
            y_ -= 1
        brk[y_ + 1] = v_
    total = 0.0
    for piece in range(nb_ - 1):
        p0, p1 = brk[piece], brk[piece + 1]
        span = p1 - p0
        if span <= 0.0:
            continue
        nk = len(inner_x) if exact else len(end_x)
        for k in range(nk):
            if exact:
                lam = p0 + span * 0.5 * (inner_x[k] + 1.0)
                jac = span * 0.5 * inner_w[k]
            else:
                s = 0.5 * (end_x[k] + 1.0)
                lam = p0 + span * 0.5 * (1.0 - np.cos(np.pi * s))
                jac = span * 0.25 * np.pi * np.sin(np.pi * s) * end_w[k]
            fi = (lam - lam0) / dlam
            ii = min(int(fi), last)
            tt = fi - ii
            n = n_t[ii] + tt * (n_t[ii + 1] - n_t[ii])
            cth = 1.0 / (b * n)
            if cth >= 1.0:
                continue
            theta = np.arccos(cth)
            if exact:
                shape = np.pi * np.pi * rho * rho * _vmf_ring_cap(kap, alpha, theta, rho, cap_x, cap_w)
            else:
                shape = rho * _semi_band(band, band_y0, band_dly, band_xo, (theta - alpha) / rho, y) \
                    / np.sqrt(1.0 - cth * cth)
            if shape <= 0.0:
                continue
            mu = mu_t[ii] + tt * (mu_t[ii + 1] - mu_t[ii])
            eg = eg_t[ii] + tt * (eg_t[ii + 1] - eg_t[ii])
            val = (w0 + w2 / (n * n)) / (lam * lam) * eg * np.exp(-mu * r) * shape * jac * pref
            total += val
            vg = C_VACUUM_M_PER_NS / (ng_t[ii] + tt * (ng_t[ii + 1] - ng_t[ii]))
            t_c = te + r / vg - origins[j] - edge0
            ib = int(np.floor(t_c / bin_w))
            early = 0.0
            if t_c - R / vg < ib * bin_w:
                s_e = (t_c - ib * bin_w) * vg / R
                early = 1.0 - s_e * s_e
            if 0 <= ib < n_bins:
                bins[j, ib] += val * (1.0 - early)
            if 0 <= ib - 1 < n_bins:
                bins[j, ib - 1] += val * early
    q[j] += total
    return 1


@njit(cache=True, nogil=True)
def _steps(lo, hi, s, t, clock, num, q, bins, skipped):
    """Order 0 of elements ``lo..hi`` added to ``q``, ``bins``, ``skipped``; (pairs, OM tests)."""
    start, direction, length, c0, c2 = s.start, s.direction, s.length, s.c0, s.c2
    beta, t_start, t_end, sigma, kappa = s.beta, s.t_start, s.t_end, s.sigma, s.kappa
    pos, ori, area, R, acc = t.pos, t.ori, t.area, t.R, t.acc
    n_t, ng_t, mu_t, eg_t, lam0, dlam = t.n, t.ng, t.mu, t.eg, t.lam0, t.dlam
    knots, n_max, n_min, spec_max, mu_min = t.knots, t.n_max, t.n_min, t.spec_max, t.mu_min
    sub_ln0, sub_dr = t.sub_ln0, t.sub_dr
    s_cx, s_cy, s_dev, s_start, s_count, om_order, om_z = (t.s_cx, t.s_cy, t.s_dev, t.s_start,
                                                          t.s_count, t.om_order, t.om_z)
    origins, edge0, bin_w, n_bins = clock.origins, clock.edge0, clock.bin_w, clock.n_bins
    end_x, end_w, inner_x, inner_w = num.end_x, num.end_w, num.inner_x, num.inner_w
    piece_m, pair_tol, ksig = num.piece_m, num.pair_tol, num.spread_sigmas
    n_om = pos.shape[0]
    cand = np.empty(n_om, np.int64)
    pts = np.empty(6)
    brk = np.empty(len(knots) + 6)
    last = len(n_t) - 2
    acc_step = 2.0 / (len(acc) - 1)
    acc_max = acc.max()
    area_max = area.max()
    lam_span = (len(n_t) - 1) * dlam
    pairs = 0
    tested = 0
    for i in range(lo, hi):
        b = beta[i]
        if b * n_max <= 1.0:
            continue
        th_max = np.arccos(1.0 / (b * n_max))
        th_min = np.arccos(min(1.0 / (b * n_min), 1.0))
        sg = sigma[i]
        kap = 0.0
        p_max = 0.0
        r_cut = np.inf
        if sg > 0.0:
            # spread inside the step: a wider band of OMs, cut where no pair can reach pair_tol
            kap = kappa[i]
            th_mid = 0.5 * (th_min + th_max)
            p_max = 0.0
            for frac in PEAK_SAMPLES_SIGMA:
                p_max = max(p_max, _vmf_ring(kap, min(max(th_mid + frac * sg, 0.0), np.pi), th_mid))
            p_max = min(num.peak_margin * p_max, kap / (2.0 * np.pi * (-np.expm1(-2.0 * kap))))
            th_min = max(th_min - ksig * sg, 0.0)
            th_max = min(th_max + ksig * sg, np.pi)
            r_cut = np.inf
            if pair_tol > 0.0:
                # no pair farther than r_cut reaches pair_tol: the bound of every pair,
                # area acc p_max w0 Omega/(pi R^2) int eps g exp(-mu r)/lambda^2, decreases with r
                pieces_i = max(1, int(np.ceil(length[i] / piece_m)))
                scale = area_max * acc_max * p_max * c0[i] / pieces_i
                lo_r, hi_r = R, sub_dr * (sub_ln0.shape[1] - 1)
                if scale * _cap_light(lo_r, R, sub_ln0, sub_dr) <= pair_tol:
                    r_cut = lo_r
                elif scale * _cap_light(hi_r, R, sub_ln0, sub_dr) > pair_tol:
                    r_cut = hi_r
                else:
                    while hi_r - lo_r > sub_dr:
                        mid_r = 0.5 * (lo_r + hi_r)
                        if scale * _cap_light(mid_r, R, sub_ln0, sub_dr) > pair_tol:
                            lo_r = mid_r
                        else:
                            hi_r = mid_r
                    r_cut = hi_r
        pieces = max(1, int(np.ceil(length[i] / piece_m)))
        dl = length[i] / pieces
        dt = (t_end[i] - t_start[i]) / pieces
        w0 = c0[i] / pieces
        w2 = c2[i] / pieces
        dx, dy, dz = direction[i, 0], direction[i, 1], direction[i, 2]
        for p in range(pieces):
            sx = start[i, 0] + (p + 0.5) * dl * dx
            sy = start[i, 1] + (p + 0.5) * dl * dy
            sz = start[i, 2] + (p + 0.5) * dl * dz
            te = t_start[i] + (p + 0.5) * dt
            if sg > 0.0:
                nc = _candidates(sx, sy, sz, dx, dy, dz, th_min, th_max, R, s_cx, s_cy, s_dev,
                                 s_start, s_count, om_order, om_z, cand, pts, r_cut)
            else:
                nc = _candidates(sx, sy, sz, dx, dy, dz, th_min, th_max, R, s_cx, s_cy, s_dev,
                                 s_start, s_count, om_order, om_z, cand, pts)
            tested += nc
            for jj in range(nc):
                j = cand[jj]
                wx, wy, wz = pos[j, 0] - sx, pos[j, 1] - sy, pos[j, 2] - sz
                r = np.sqrt(wx * wx + wy * wy + wz * wz)
                if r <= R * 1.0001:
                    continue
                cos_a = min(max((wx * dx + wy * dy + wz * dz) / r, -1.0), 1.0)
                alpha = np.arccos(cos_a)
                rho = np.arcsin(R / r)
                if alpha + rho < th_min or alpha - rho > th_max:
                    continue
                if sg > 0.0:
                    c_om = -(ori[j, 0] * wx + ori[j, 1] * wy + ori[j, 2] * wz) / r
                    fa = (c_om + 1.0) / acc_step
                    ia = min(max(int(fa), 0), len(acc) - 2)
                    accv = acc[ia] + (fa - ia) * (acc[ia + 1] - acc[ia])
                    omega = 2.0 * np.pi * (1.0 - np.sqrt(1.0 - (R / r) ** 2))
                    pref = area[j] * accv * omega / (np.pi * R * R) / (np.pi * np.pi * rho * rho)
                    pairs += _smeared_pair(j, r, alpha, rho, pref, b, sg, kap, w0, w2, te, p_max,
                                           t, clock, num, brk, q, bins, skipped)
                    continue
                a_hi = min(alpha + rho, 0.5 * np.pi - 1e-9)
                la = _lambda_of_n(n_t, lam0, dlam, 1.0 / (b * np.cos(a_hi)))
                lb = _lambda_of_n(n_t, lam0, dlam, 1.0 / (b * np.cos(max(alpha - rho, 0.0))))
                if lb <= la:
                    continue
                c_om = -(ori[j, 0] * wx + ori[j, 1] * wy + ori[j, 2] * wz) / r
                fa = (c_om + 1.0) / acc_step
                ia = min(max(int(fa), 0), len(acc) - 2)
                accv = acc[ia] + (fa - ia) * (acc[ia + 1] - acc[ia])
                omega = 2.0 * np.pi * (1.0 - np.sqrt(1.0 - (R / r) ** 2))
                pref = area[j] * accv * omega / (np.pi * R * R) / (np.pi * np.pi * rho * rho)
                if pair_tol > 0.0:
                    bound = (pref * rho * w0 * spec_max * np.exp(-mu_min * r)
                             / np.sin(max(th_min, 1e-3)) * (lb - la))
                    if bound < pair_tol:
                        skipped[j] += bound
                        continue
                pairs += 1
                total = 0.0
                p0 = la
                kk = 0
                while kk < len(knots) and knots[kk] <= la:
                    kk += 1
                while p0 < lb:
                    p1 = lb
                    if kk < len(knots) and knots[kk] < lb:
                        p1 = knots[kk]
                        kk += 1
                    span = p1 - p0
                    end_piece = (p0 == la) or (p1 == lb)
                    nk = len(end_x) if end_piece else len(inner_x)
                    for k in range(nk):
                        if end_piece:
                            s = 0.5 * (end_x[k] + 1.0)
                            lam = p0 + span * 0.5 * (1.0 - np.cos(np.pi * s))
                            jac = span * 0.25 * np.pi * np.sin(np.pi * s) * end_w[k]
                        else:
                            lam = p0 + span * 0.5 * (inner_x[k] + 1.0)
                            jac = span * 0.5 * inner_w[k]
                        fi = (lam - lam0) / dlam
                        ii = min(int(fi), last)
                        tt = fi - ii
                        n = n_t[ii] + tt * (n_t[ii + 1] - n_t[ii])
                        cth = 1.0 / (b * n)
                        if cth >= 1.0:
                            continue
                        dev = np.arccos(cth) - alpha
                        semi2 = rho * rho - dev * dev
                        if semi2 <= 0.0:
                            continue
                        mu = mu_t[ii] + tt * (mu_t[ii + 1] - mu_t[ii])
                        eg = eg_t[ii] + tt * (eg_t[ii + 1] - eg_t[ii])
                        val = ((w0 + w2 / (n * n)) / (lam * lam) * eg * np.exp(-mu * r)
                               * np.sqrt(semi2 / (1.0 - cth * cth))) * jac * pref
                        total += val
                        vg = C_VACUUM_M_PER_NS / (ng_t[ii] + tt * (ng_t[ii + 1] - ng_t[ii]))
                        t_c = te + r / vg - origins[j] - edge0
                        ib = int(np.floor(t_c / bin_w))
                        early = 0.0
                        if t_c - R / vg < ib * bin_w:
                            s_e = (t_c - ib * bin_w) * vg / R
                            early = 1.0 - s_e * s_e
                        if 0 <= ib < n_bins:
                            bins[j, ib] += val * (1.0 - early)
                        if 0 <= ib - 1 < n_bins:
                            bins[j, ib - 1] += val * early
                    p0 = p1
                q[j] += total
    return pairs, tested


@njit(cache=True, nogil=True, parallel=True)
def order0(s, t, clock, num):
    """Charge, bins and skipped bounds of every OM, and the counts of pairs and OM tests, for
    the elements ``s`` (:class:`Steps`); fixed chunks keep the sums independent of threads."""
    n_om = t.pos.shape[0]
    n_steps = s.start.shape[0]
    n_bins = clock.n_bins
    chunks = max(1, min(num.chunks, n_steps))
    q_c = np.zeros((chunks, n_om))
    b_c = np.zeros((chunks, n_om, n_bins))
    s_c = np.zeros((chunks, n_om))
    counts = np.zeros((chunks, 2), np.int64)
    for c in prange(chunks):
        lo = c * n_steps // chunks
        hi = (c + 1) * n_steps // chunks
        pairs, tested = _steps(lo, hi, s, t, clock, num, q_c[c], b_c[c], s_c[c])
        counts[c, 0] = pairs
        counts[c, 1] = tested
    q = np.zeros(n_om)
    bins = np.zeros((n_om, n_bins))
    skipped = np.zeros(n_om)
    for c in range(chunks):
        q += q_c[c]
        bins += b_c[c]
        skipped += s_c[c]
    return q, bins, skipped, counts[:, 0].sum(), counts[:, 1].sum()
