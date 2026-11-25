"""Numba kernel of :mod:`lighthit.direct_ring` (see its docstring for the formulas)."""
from __future__ import annotations

import numpy as np
from numba import njit, prange

C_M_PER_NS = 0.299792458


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
                s_cx, s_cy, s_dev, s_start, s_count, om_order, om_z, cand, pts):
    """OMs of the strings crossed by the cone band [th_min, th_max] (widened per string)."""
    nc = 0
    for s in range(len(s_cx)):
        i0, m = s_start[s], s_count[s]
        a, b = s_cx[s] - sx, s_cy[s] - sy
        h = np.sqrt(a * a + b * b)
        dev = s_dev[s]
        if h <= dev + R + 1.0:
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


@njit(cache=True, nogil=True)
def _steps(lo, hi, start, direction, length, c0, c2, beta, t_start, t_end,
           pos, ori, area, R, n_t, ng_t, mu_t, eg_t, lam0, dlam, knots, acc,
           n_max, n_min, spec_max, mu_min, origins, edge0, bin_w, n_bins,
           end_x, end_w, inner_x, inner_w, piece_m, pair_tol,
           s_cx, s_cy, s_dev, s_start, s_count, om_order, om_z, q, bins, skipped):
    n_om = pos.shape[0]
    cand = np.empty(n_om, np.int64)
    pts = np.empty(6)
    last = len(n_t) - 2
    acc_step = 2.0 / (len(acc) - 1)
    pairs = 0
    tested = 0
    for i in range(lo, hi):
        b = beta[i]
        if b * n_max <= 1.0:
            continue
        th_max = np.arccos(1.0 / (b * n_max))
        th_min = np.arccos(min(1.0 / (b * n_min), 1.0))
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
                        vg = C_M_PER_NS / (ng_t[ii] + tt * (ng_t[ii + 1] - ng_t[ii]))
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
def order0(start, direction, length, c0, c2, beta, t_start, t_end,
           pos, ori, area, R, n_t, ng_t, mu_t, eg_t, lam0, dlam, knots, acc,
           n_max, n_min, spec_max, mu_min, origins, edge0, bin_w, n_bins,
           end_x, end_w, inner_x, inner_w, piece_m, pair_tol,
           s_cx, s_cy, s_dev, s_start, s_count, om_order, om_z, chunks):
    """Charge and bins of every OM; fixed chunks keep the sums independent of threads."""
    n_om = pos.shape[0]
    n_steps = start.shape[0]
    chunks = max(1, min(chunks, n_steps))
    q_c = np.zeros((chunks, n_om))
    b_c = np.zeros((chunks, n_om, n_bins))
    s_c = np.zeros((chunks, n_om))
    counts = np.zeros((chunks, 2), np.int64)
    for c in prange(chunks):
        lo = c * n_steps // chunks
        hi = (c + 1) * n_steps // chunks
        pairs, tested = _steps(lo, hi, start, direction, length, c0, c2, beta, t_start, t_end,
                               pos, ori, area, R, n_t, ng_t, mu_t, eg_t, lam0, dlam, knots, acc,
                               n_max, n_min, spec_max, mu_min, origins, edge0, bin_w, n_bins,
                               end_x, end_w, inner_x, inner_w, piece_m, pair_tol,
                               s_cx, s_cy, s_dev, s_start, s_count, om_order, om_z,
                               q_c[c], b_c[c], s_c[c])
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
