"""Compiled many-pair time queries of the primary track atlases.

Each kernel repeats, pair by pair, the arithmetic of the scalar query it
replaces (``TrackFirstAtlas.query``, ``DiskTrackGe2Atlas.segment``) on the
tables of one radial bracket. A pair the scalar query would refuse is marked
in ``ok`` instead of raising, so the caller can send it to its fallback.
"""
import math
import numpy as np
from numba import njit

_EPS = np.finfo(np.float64).eps


@njit(cache=True, nogil=True)
def _interp_sorted(x, xp, fp):
    """``np.interp`` at one point with the end values outside ``xp``."""
    if x <= xp[0]:
        return fp[0]
    n = len(xp)
    if x >= xp[n-1]:
        return fp[n-1]
    k = np.searchsorted(xp, x, side='right')-1
    return (fp[k+1]-fp[k])/(xp[k+1]-xp[k])*(x-xp[k])+fp[k]


@njit(cache=True, nogil=True)
def first_bracket(rho, look, lo, hi, shift, density, edges, x_edges, t_edges, radii, powers,
                  charge_left, charge_right, cdf_left0, cdf_right0, cdf_left1, cdf_right1, j0,
                  radial_origin, causal_zero, q_out, bins_out, ok_out):
    """Order-1 charge and bins of pairs whose radius lies in [radii[j0], radii[j0+1]].

    ``cdf_*0`` and ``cdf_*1`` are the time rows j0 and j0+1 (x, time, 10).
    Bins use the time edges ``edges - shift`` of every pair.
    """
    nx = len(x_edges); nt = len(t_edges); ne = len(edges); nm = powers.shape[0]
    low = x_edges[0]; high = x_edges[nx-1]
    tol_low = 64*_EPS*max(1., abs(low)); tol_high = 64*_EPS*max(1., abs(high))
    features = np.empty(nm); cdf = np.empty(nt); stamp = np.full(nt, -1, np.int64)
    time = np.empty(ne); aligned = np.empty(ne); values = np.empty(ne)
    qn = np.empty(2); an = np.empty(2); bn = np.empty((2, ne-1))
    idx = np.empty(2, np.int64); frac = np.empty(2); ends = np.empty(4)
    for p in range(len(rho)):
        ok_out[p] = False
        r = rho[p]
        for m in range(nm):
            features[m] = look[p, 0]**powers[m, 0]*look[p, 2]**powers[m, 1]
        u0 = lo[p]/r; u1 = hi[p]/r
        if (not (np.isfinite(u0) and np.isfinite(u1)) or u0 > u1
                or u0 < low-tol_low or u1 > high+tol_high):
            continue
        u0 = min(max(u0, low), high); u1 = min(max(u1, low), high)
        for k in range(2):
            u = u0 if k == 0 else u1
            i = min(max(np.searchsorted(x_edges, u, side='right')-1, 0), nx-2)
            idx[k] = i; frac[k] = (u-x_edges[i])/(x_edges[i+1]-x_edges[i])
        for e in range(ne):
            time[e] = (edges[e]-shift[p])/r
        if ((time[0] < t_edges[0] and not (causal_zero and t_edges[0] <= 0))
                or time[ne-1] > t_edges[nt-1]):
            continue
        good = True
        for jj in range(2):
            j = j0+jj
            cl = cdf_left0 if jj == 0 else cdf_left1
            cr = cdf_right0 if jj == 0 else cdf_right1
            for side in range(2):
                a = charge_left if side == 0 else charge_right
                for k in range(2):
                    i = idx[k]; f = frac[k]; s = 0.
                    for m in range(nm):
                        s += ((1-f)*a[j, i, m]+f*a[j, i+1, m])*features[m]
                    ends[2*side+k] = s
            q = (ends[1]-ends[0] if abs(ends[0])+abs(ends[1]) <= abs(ends[2])+abs(ends[3])
                 else ends[2]-ends[3])
            shift_rows = radial_origin*(1/r-1/radii[j])
            for e in range(ne):
                aligned[e] = time[e]+shift_rows
            if aligned[ne-1] > t_edges[nt-1] or (aligned[0] < t_edges[0] and not causal_zero):
                good = False; break
            # Time-CDF values only at the knots the edges fall between.
            tag = 2*p+jj
            for e in range(ne):
                x = aligned[e]
                if x <= t_edges[0]:
                    lo_knot = 0; hi_knot = 0
                elif x >= t_edges[nt-1]:
                    lo_knot = nt-1; hi_knot = nt-1
                else:
                    lo_knot = np.searchsorted(t_edges, x, side='right')-1; hi_knot = lo_knot+1
                for t in (lo_knot, hi_knot):
                    if stamp[t] != tag:
                        stamp[t] = tag
                        l0 = 0.; l1 = 0.; r0 = 0.; r1 = 0.
                        i = idx[0]; f = frac[0]
                        for m in range(nm):
                            l0 += ((1-f)*cl[i, t, m]+f*cl[i+1, t, m])*features[m]
                            r0 += ((1-f)*cr[i, t, m]+f*cr[i+1, t, m])*features[m]
                        i = idx[1]; f = frac[1]
                        for m in range(nm):
                            l1 += ((1-f)*cl[i, t, m]+f*cl[i+1, t, m])*features[m]
                            r1 += ((1-f)*cr[i, t, m]+f*cr[i+1, t, m])*features[m]
                        cdf[t] = l1-l0 if abs(l0)+abs(l1) <= abs(r0)+abs(r1) else r0-r1
                values[e] = _interp_sorted(x, t_edges, cdf)
            total = 0.
            for m in range(nm):
                total += charge_left[j, nx-1, m]*features[m]
            tolerance = 256*_EPS*max(total, 1e-300)
            if total <= 0 or q < -tolerance:
                good = False; break
            for e in range(ne-1):
                b = values[e+1]-values[e]
                if b < -tolerance:
                    good = False; break
                bn[jj, e] = max(b, 0.)
            if not good:
                break
            qn[jj] = max(q, 0.); an[jj] = total
        if not good:
            continue
        w = (r-radii[j0])/(radii[j0+1]-radii[j0])
        amplitude = math.exp((1-w)*math.log(an[0])+w*math.log(an[1]))
        q_out[p] = amplitude*((1-w)*qn[0]/an[0]+w*qn[1]/an[1])*density[p]
        for e in range(ne-1):
            bins_out[p, e] = amplitude*((1-w)*bn[0, e]/an[0]+w*bn[1, e]/an[1])*density[p]
        ok_out[p] = True


@njit(cache=True, nogil=True)
def _ge2_endpoint(u, edges, coefficients, prefix, angular, nf, out):
    """Angular-contracted primitive of one full >=2 row at ``u`` (clamped)."""
    ne = len(edges)
    u = min(max(u, edges[0]), edges[ne-1])
    panel = min(max(np.searchsorted(edges, u, side='right')-1, 0), ne-2)
    x = 2*(u-edges[panel])/(edges[panel+1]-edges[panel])-1
    degree = coefficients.shape[1]
    legendre = np.empty(degree)
    legendre[0] = 1.
    if degree > 1:
        legendre[1] = x
    for n in range(2, degree):
        legendre[n] = ((2*n-1)*x*legendre[n-1]-(n-1)*legendre[n-2])/n
    for f in range(nf):
        out[f] = 0.
    for m in range(10):
        weight = angular[m]
        for f in range(nf):
            k = m*nf+f
            value = prefix[panel, k]
            for n in range(degree):
                value += coefficients[panel, n, k]*legendre[n]
            out[f] += weight*value


@njit(cache=True, nogil=True)
def _front_at(u, radius, lo, hi, clock, front, slowness):
    """Arrival-front delay used to align neighbouring rows in time."""
    u = min(max(u, lo), hi)
    if u < radius*clock/front:
        return slowness*math.hypot(radius, u)-clock*u
    return radius*front


@njit(cache=True, nogil=True)
def ge2_bracket(rho, look, a, b, closest, density, nodes, lognorm, omega,
                edges0, coef0, prefix0, edges1, coef1, prefix1, edges2, coef2, prefix2,
                scaled, align_front, clock, front, radius_high, out):
    """>=2 spectra of pairs sharing the three radial rows ``nodes``."""
    nf = len(omega)
    angular = np.empty(10); va = np.empty(nf, np.complex128); vb = np.empty(nf, np.complex128)
    result = np.empty(nf, np.complex128)
    slowness = math.hypot(clock, front) if front > 0 else 0.
    for p in range(len(rho)):
        r = rho[p]; x = look[p, 0]; z = look[p, 2]
        angular[0] = 1.; angular[1] = x; angular[2] = z; angular[3] = x*x; angular[4] = x*z
        angular[5] = z*z; angular[6] = x*x*x; angular[7] = x*x*z; angular[8] = x*z*z; angular[9] = z*z*z
        reach = math.sqrt(max(0., radius_high*radius_high-r*r))
        for f in range(nf):
            result[f] = 0.
        scale_log = 0.
        for row in range(3):
            node = nodes[row]; weight = 1.
            for other in range(3):
                if other != row:
                    weight *= (r-nodes[other])/(node-nodes[other])
            scale = node/r if scaled else 1.
            if row == 0:
                e = edges0; c = coef0; pr = prefix0
            elif row == 1:
                e = edges1; c = coef1; pr = prefix1
            else:
                e = edges2; c = coef2; pr = prefix2
            _ge2_endpoint(a[p]*scale, e, c, pr, angular, nf, va)
            _ge2_endpoint(b[p]*scale, e, c, pr, angular, nf, vb)
            if align_front:
                ta = _front_at(a[p], r, -reach, reach, clock, front, slowness)
                na = _front_at(a[p]*scale, node, e[0], e[len(e)-1], clock, front, slowness)
                tb = _front_at(b[p], r, -reach, reach, clock, front, slowness)
                nb = _front_at(b[p]*scale, node, e[0], e[len(e)-1], clock, front, slowness)
                for f in range(nf):
                    va[f] *= complex(math.cos((ta-na)*omega[f]), math.sin((ta-na)*omega[f]))
                    vb[f] *= complex(math.cos((tb-nb)*omega[f]), math.sin((tb-nb)*omega[f]))
            for f in range(nf):
                result[f] += weight*(va[f]-vb[f])
            scale_log += weight*lognorm[row]
        amplitude = math.exp(scale_log)*density[p]
        for f in range(nf):
            phase = closest[p]*omega[f]
            out[p, f] = result[f]*amplitude*complex(math.cos(phase), math.sin(phase))
