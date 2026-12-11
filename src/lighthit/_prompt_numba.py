"""Compiled helpers of the order-1 prompt calculation.

The order-1 kernels themselves count light at the first entry into the glass
(:mod:`lighthit.receiver_prompt`, :mod:`lighthit.receiver_segment`). This
module keeps what they share with :mod:`lighthit.prompt`:

* the compression of element rings into pencils (``subsegment_cells``,
  ``compress_subsegments``, ``finish_pencils``) and the shape of a pencil
  (``_prepare_pencil_shape``);
* the panel boundaries along a straight segment (``_segment_a_breaks``);
* the Gaussian rule of the inverse-angle measure (``_GAUSS_TAU``,
  ``_GAUSS_W``, ``_prepare_gauss_inverse``);
* bit-exact geometry identifiers and the logarithmic angle bins of the
  first-entry atlases;
* the distance from modules to segments (``min_distance_to_segments``).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange, types
from numba.extending import intrinsic
from llvmlite import ir

__all__ = []

TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------- utilities

_GL48 = np.polynomial.legendre.leggauss(48)
_GAUSS_TAU = 0.25 * math.pi * (_GL48[0] + 1.0)
_GAUSS_W = 0.25 * math.pi * _GL48[1]


@njit(cache=True, nogil=True)
def _prepare_gauss_inverse(tau, weight):
    """Receiver-independent factors for the supplied Gaussian rule."""
    tangent = np.empty(tau.shape[0])
    weighted_sec2 = np.empty(tau.shape[0])
    for k in range(tau.shape[0]):
        t = math.tan(tau[k])
        tangent[k] = t
        weighted_sec2[k] = weight[k] * (1.0 + t * t)
    return tangent, weighted_sec2


# ------------------------------------------------------------------ segments

@njit(cache=True, nogil=True)
def _segment_a_breaks(b, z_r, length, cone_cos, cone_sin, dtda, inv_v_lo, inv_v_hi,
                      w_front, grade_ratio, grade_min, max_rel, out):
    """Panel boundaries along a segment.

    Geometric grading towards the Cherenkov root (log singularity of the
    azimuth-integrated integrand), then subdivision so that every panel spans
    at most ``w_front`` ns of front time ``t_f(a) = t0 + a dtda + r(a)/v``
    for every group speed, and at most ``max_rel * r(a)`` metres.
    """
    capacity = out.shape[0]
    root = z_r - b * cone_cos / cone_sin
    centre = min(max(root, 0.0), length)
    r_star = math.sqrt(b * b + (z_r - centre) ** 2)
    # On the extension of a finite segment there is no interior cone root
    # and no azimuthal singularity. Ordinary front/geometry subdivision below
    # suffices, without dividing by the zero transverse distance.
    delta = 0.3 * r_star * r_star / b if b > 1e-12 else length
    delta_min = (max(delta * grade_min, 0.25 * abs(root - centre))
                 if b > 1e-12 else delta)
    raw = np.empty(capacity)
    n = 0
    raw[n] = 0.0
    n += 1
    raw[n] = length
    n += 1
    raw[n] = centre
    n += 1
    step = delta
    while step > delta_min and n < capacity - 2:
        raw[n] = centre - step
        n += 1
        raw[n] = centre + step
        n += 1
        step *= grade_ratio
    # clip and sort
    for i in range(n):
        raw[i] = min(max(raw[i], 0.0), length)
    raw[:n] = np.sort(raw[:n])
    count = 0
    for i in range(n):
        if count == 0 or raw[i] > out[count - 1] + 1e-12 * max(length, 1.0):
            if count >= capacity:
                break
            out[count] = raw[i]
            count += 1
    # subdivide for front spread and geometry
    final = np.empty(capacity)
    m = 0
    for i in range(count - 1):
        lo = out[i]
        hi = out[i + 1]
        slope = 0.0
        r_min = 1e300
        for k in range(3):
            a = lo + 0.5 * k * (hi - lo)
            dz = z_r - a
            r = math.sqrt(b * b + dz * dz)
            cos_g = dz / r
            slope = max(slope, abs(dtda - cos_g * inv_v_lo), abs(dtda - cos_g * inv_v_hi))
            r_min = min(r_min, r)
        pieces = max(1, int(math.ceil((hi - lo) * slope / w_front)),
                     int(math.ceil((hi - lo) / (max_rel * r_min))))
        for k in range(pieces):
            if m >= capacity - 1:
                break
            final[m] = lo + (hi - lo) * k / pieces
            m += 1
    final[m] = out[count - 1]
    m += 1
    out[:m] = final[:m]
    return m


# ----------------------------------------------------- element compression

@njit(cache=True, nogil=True, inline="always")
def _pixel(sx, sy, sz, n_face):
    """Equi-angular cube-sphere pixel index of a unit vector."""
    ax = abs(sx)
    ay = abs(sy)
    az = abs(sz)
    if ax >= ay and ax >= az:
        face = 0 if sx > 0 else 1
        u = sy / ax
        v = sz / ax
    elif ay >= az:
        face = 2 if sy > 0 else 3
        u = sx / ay
        v = sz / ay
    else:
        face = 4 if sz > 0 else 5
        u = sx / az
        v = sy / az
    quarter = 0.25 * math.pi
    i = int((math.atan(u) + quarter) / (2.0 * quarter) * n_face)
    j = int((math.atan(v) + quarter) / (2.0 * quarter) * n_face)
    if i >= n_face:
        i = n_face - 1
    if j >= n_face:
        j = n_face - 1
    if i < 0:
        i = 0
    if j < 0:
        j = 0
    return (face * n_face + i) * n_face + j


@njit(cache=True, nogil=True, inline="always")
def _hash_slot(keys, key):
    mask = keys.shape[0] - 1
    mixed = key ^ (key >> 31)
    mixed = (mixed & 0x7FFFFFFF) * 0x5BD1E995 + ((mixed >> 31) & 0x7FFFFFFF) * 0x1B873593
    slot = (mixed ^ (mixed >> 17)) & mask
    while True:
        current = keys[slot]
        if current == key or current == -1:
            return slot
        slot = (slot + 1) & mask


@njit(cache=True)
def _grow(keys, values, used):
    capacity = keys.shape[0] * 2
    new_keys = np.full(capacity, -1, dtype=np.int64)
    new_values = np.zeros((capacity, values.shape[1]))
    for slot in range(keys.shape[0]):
        if keys[slot] != -1:
            target = _hash_slot(new_keys, keys[slot])
            new_keys[target] = keys[slot]
            new_values[target] = values[slot]
    return new_keys, new_values


N_PENCIL_MOMENTS = 23  # w0 w2 wx wy wz wt wsx wsy wsz wxx wtt sxx syy szz sxy sxz syz xx yy zz xy xz yz


@njit(cache=True, nogil=True, inline="always")
def _subsegment_point(start, direction, length, start_ns, end_ns, i, ia, n_a):
    """Centre and time of sub-segment ``ia`` of the ``n_a`` of element ``i``."""
    frac = (ia + 0.5) / n_a
    px = start[i, 0] + frac * length[i] * direction[i, 0]
    py = start[i, 1] + frac * length[i] * direction[i, 1]
    pz = start[i, 2] + frac * length[i] * direction[i, 2]
    t = start_ns[i] + frac * (end_ns[i] - start_ns[i])
    return px, py, pz, t


@njit(cache=True, nogil=True, inline="always")
def _cell_key(px, py, pz, cell_m, origin_m, dims):
    cx = min(max(int(math.floor((px - origin_m[0]) / cell_m)), 0), dims[0] - 1)
    cy = min(max(int(math.floor((py - origin_m[1]) / cell_m)), 0), dims[1] - 1)
    cz = min(max(int(math.floor((pz - origin_m[2]) / cell_m)), 0), dims[2] - 1)
    return (cx * dims[1] + cy) * dims[2] + cz


@njit(cache=True, nogil=True)
def subsegment_cells(start, direction, length, start_ns, end_ns, cell_m, a_step,
                     origin_m, dims):
    """Position cell, element and index of every sub-segment of every element.

    Elements are split into ``ceil(length / a_step)`` sub-segments as in
    :func:`compress_subsegments`; the rows are in (element, sub-segment) order.
    """
    count = 0
    for i in range(length.shape[0]):
        count += max(1, int(math.ceil(length[i] / a_step)))
    cells = np.empty(count, dtype=np.int64)
    element = np.empty(count, dtype=np.int64)
    sub = np.empty(count, dtype=np.int64)
    k = 0
    for i in range(length.shape[0]):
        n_a = max(1, int(math.ceil(length[i] / a_step)))
        for ia in range(n_a):
            px, py, pz, _ = _subsegment_point(start, direction, length, start_ns,
                                              end_ns, i, ia, n_a)
            cells[k] = _cell_key(px, py, pz, cell_m, origin_m, dims)
            element[k] = i
            sub[k] = ia
            k += 1
    return cells, element, sub


@njit(cache=True, nogil=True)
def compress_subsegments(start, direction, length, c0, c2, cone_cos, start_ns,
                         end_ns, cell_m, n_face, ring_nodes, a_step, origin_m, dims,
                         element, sub, capacity):
    """Deposit the Cherenkov rings of the listed sub-segments into (cell, direction pixel) bins.

    Element ``i`` is split into ``n_a = ceil(length / a_step)`` sub-segments;
    sub-segment ``sub[k]`` of element ``element[k]`` has its cone sampled
    with ``ring_nodes`` azimuths (a per-element golden-ratio phase offset
    avoids aliasing between elements).  Every node carries
    ``c / (n_a ring_nodes)`` of both spectral fields and is added to the bin
    of its position cell and direction pixel.  Bins sum their nodes in the
    order of the list.  Returns the moment table (``N_PENCIL_MOMENTS``
    columns) of the occupied bins and their keys; ``capacity`` (a power of
    two) is the initial size of the hash table.
    """
    keys = np.full(capacity, -1, dtype=np.int64)
    values = np.zeros((capacity, N_PENCIL_MOMENTS))
    used = 0
    golden = 0.6180339887498949
    n_pix = 6 * n_face * n_face
    step_c = math.cos(TWO_PI / ring_nodes)
    step_s = math.sin(TWO_PI / ring_nodes)
    for k in range(element.shape[0]):
        i = element[k]
        ia = sub[k]
        ux = direction[i, 0]
        uy = direction[i, 1]
        uz = direction[i, 2]
        if abs(uz) < 0.9:
            hx, hy, hz = 0.0, 0.0, 1.0
        else:
            hx, hy, hz = 1.0, 0.0, 0.0
        e1x = uy * hz - uz * hy
        e1y = uz * hx - ux * hz
        e1z = ux * hy - uy * hx
        norm = math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
        e1x /= norm
        e1y /= norm
        e1z /= norm
        e2x = uy * e1z - uz * e1y
        e2y = uz * e1x - ux * e1z
        e2z = ux * e1y - uy * e1x
        cc = cone_cos[i]
        cs = math.sqrt(max(1.0 - cc * cc, 0.0))
        n_a = max(1, int(math.ceil(length[i] / a_step)))
        share = 1.0 / (n_a * ring_nodes)
        arc2 = (TWO_PI * cs / ring_nodes) ** 2 / 12.0
        sub2 = (length[i] / n_a) ** 2 / 12.0
        w0 = c0[i] * share
        w2 = c2[i] * share
        offset = ((i * golden) % 1.0) * TWO_PI / ring_nodes
        px, py, pz, t = _subsegment_point(start, direction, length, start_ns, end_ns,
                                          i, ia, n_a)
        cell_key = _cell_key(px, py, pz, cell_m, origin_m, dims)
        cp = math.cos(offset)
        sp = math.sin(offset)
        for q in range(ring_nodes):
            if q > 0:
                cp, sp = cp * step_c - sp * step_s, sp * step_c + cp * step_s
            sx = cc * ux + cs * (cp * e1x + sp * e2x)
            sy = cc * uy + cs * (cp * e1y + sp * e2y)
            sz = cc * uz + cs * (cp * e1z + sp * e2z)
            key = cell_key * n_pix + _pixel(sx, sy, sz, n_face)
            if 2 * (used + 1) > keys.shape[0]:
                keys, values = _grow(keys, values, used)
            slot = _hash_slot(keys, key)
            if keys[slot] == -1:
                keys[slot] = key
                used += 1
            row = values[slot]
            row[0] += w0
            row[1] += w2
            row[2] += w0 * px
            row[3] += w0 * py
            row[4] += w0 * pz
            row[5] += w0 * t
            row[6] += w0 * sx
            row[7] += w0 * sy
            row[8] += w0 * sz
            row[9] += w0 * (px * px + py * py + pz * pz + sub2)
            row[10] += w0 * t * t
            # direction second moments, with the exact variance of the
            # arc this node stands for along the ring tangent
            tx = -sp * e1x + cp * e2x
            ty = -sp * e1y + cp * e2y
            tz = -sp * e1z + cp * e2z
            row[11] += w0 * (sx * sx + arc2 * tx * tx)
            row[12] += w0 * (sy * sy + arc2 * ty * ty)
            row[13] += w0 * (sz * sz + arc2 * tz * tz)
            row[14] += w0 * (sx * sy + arc2 * tx * ty)
            row[15] += w0 * (sx * sz + arc2 * tx * tz)
            row[16] += w0 * (sy * sz + arc2 * ty * tz)
            # position second moments with the sub-segment's own spread
            row[17] += w0 * (px * px + sub2 * ux * ux)
            row[18] += w0 * (py * py + sub2 * uy * uy)
            row[19] += w0 * (pz * pz + sub2 * uz * uz)
            row[20] += w0 * (px * py + sub2 * ux * uy)
            row[21] += w0 * (px * pz + sub2 * ux * uz)
            row[22] += w0 * (py * pz + sub2 * uy * uz)
    out = np.empty((used, N_PENCIL_MOMENTS))
    out_keys = np.empty(used, dtype=np.int64)
    k = 0
    for slot in range(keys.shape[0]):
        if keys[slot] != -1:
            out[k] = values[slot]
            out_keys[k] = keys[slot]
            k += 1
    return out_keys, out


# ------------------------------------------------- pencil shape and bins

@njit(cache=True, nogil=True)
def _prepare_pencil_shape(pencil_dir, pencil_major, pencil_pos_cov):
    """Minor axes, three covariance projections and traces, once per pencil."""
    prepared = np.empty((pencil_dir.shape[0], 7))
    for p in range(pencil_dir.shape[0]):
        ax_, ay_, az_ = pencil_major[p]
        sx_, sy_, sz_ = pencil_dir[p]
        bx_ = sy_ * az_ - sz_ * ay_
        by_ = sz_ * ax_ - sx_ * az_
        bz_ = sx_ * ay_ - sy_ * ax_
        cov = pencil_pos_cov[p]
        prepared[p, 0] = bx_
        prepared[p, 1] = by_
        prepared[p, 2] = bz_
        prepared[p, 3] = (ax_ * (cov[0] * ax_ + cov[3] * ay_ + cov[4] * az_)
                         + ay_ * (cov[3] * ax_ + cov[1] * ay_ + cov[5] * az_)
                         + az_ * (cov[4] * ax_ + cov[5] * ay_ + cov[2] * az_))
        prepared[p, 4] = (bx_ * (cov[0] * bx_ + cov[3] * by_ + cov[4] * bz_)
                         + by_ * (cov[3] * bx_ + cov[1] * by_ + cov[5] * bz_)
                         + bz_ * (cov[4] * bx_ + cov[5] * by_ + cov[2] * bz_))
        prepared[p, 5] = (ax_ * (cov[0] * bx_ + cov[3] * by_ + cov[4] * bz_)
                         + ay_ * (cov[3] * bx_ + cov[1] * by_ + cov[5] * bz_)
                         + az_ * (cov[4] * bx_ + cov[5] * by_ + cov[2] * bz_))
        prepared[p, 6] = cov[0] + cov[1] + cov[2]
    return prepared


@njit(cache=True, nogil=True, inline="always")
def _geometry_bit_hash(value):
    value = (value ^ (value >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return value ^ (value >> np.uint64(31))


@njit(cache=True, nogil=True)
def _exact_pencil_geometry_ids(pencil_pos, pencil_t):
    """Stable first-occurrence IDs for bitwise equal position and clock.

    Float bit keys preserve signed zero and every original float64 value.
    Only the reusable geometry is indexed; pencil accumulation stays in its
    original order, including pencils with different directions or shapes.
    """
    n = pencil_pos.shape[0]
    pos_bits = pencil_pos.view(np.uint64)
    time_bits = pencil_t.view(np.uint64)
    capacity = 8
    while capacity < 2 * n:
        capacity *= 2
    slots = np.full(capacity, -1, dtype=np.int64)
    representatives = np.empty(n, dtype=np.int64)
    ids = np.empty(n, dtype=np.int64)
    used = 0
    mask = np.uint64(capacity - 1)
    for p in range(n):
        hashed = _geometry_bit_hash(pos_bits[p, 0])
        hashed = _geometry_bit_hash(hashed ^ pos_bits[p, 1])
        hashed = _geometry_bit_hash(hashed ^ pos_bits[p, 2])
        hashed = _geometry_bit_hash(hashed ^ time_bits[p])
        slot = np.int64(hashed & mask)
        while slots[slot] >= 0:
            geometry = slots[slot]
            q = representatives[geometry]
            if (pos_bits[p, 0] == pos_bits[q, 0]
                    and pos_bits[p, 1] == pos_bits[q, 1]
                    and pos_bits[p, 2] == pos_bits[q, 2]
                    and time_bits[p] == time_bits[q]):
                break
            slot = (slot + 1) & (capacity - 1)
        if slots[slot] < 0:
            slots[slot] = used
            representatives[used] = p
            used += 1
        ids[p] = slots[slot]
    return ids, representatives[:used]


@intrinsic
def _float64_bits(typing_context, value):
    """Reinterpret one float64 register as uint64 without allocation."""
    if value != types.float64:
        return None
    signature = types.uint64(types.float64)

    def codegen(context, builder, sig, args):
        return builder.bitcast(args[0], ir.IntType(64))

    return signature, codegen

@njit(cache=True, nogil=True, inline='always')
def scalar_theta_index(theta, theta_lo, log_theta_ratio):
    if theta < theta_lo:
        return 0
    return 1 + int(math.log(theta / theta_lo) / log_theta_ratio)

@njit(cache=True, nogil=True)
def build_theta_thresholds(theta_lo, log_theta_ratio, theta_bins, max_adjustments=128):
    """First representable angle at every scalar index transition.

    Construction performs at most max_adjustments neighboring-float moves
    per threshold. An empty result requests the original scalar fallback.
    """
    empty = np.empty(0, dtype=np.float64)
    if (not math.isfinite(theta_lo) or theta_lo <= 0.0 or theta_lo > math.pi
            or not math.isfinite(log_theta_ratio) or log_theta_ratio <= 0.0
            or theta_bins < 2 or theta_bins > 4096 or max_adjustments < 0):
        return empty
    maximum = math.log(math.pi / theta_lo) / log_theta_ratio
    if not math.isfinite(maximum) or maximum < 0.0 or maximum > 4094.0:
        return empty
    # A caller's table size must cover every physical angle exactly.
    if theta_bins != 2 + int(maximum):
        return empty
    thresholds = np.empty(theta_bins - 1, dtype=np.float64)
    thresholds[0] = theta_lo
    for k in range(1, theta_bins - 1):
        value = theta_lo * math.exp(k * log_theta_ratio)
        if not math.isfinite(value) or value <= 0.0:
            return empty
        changes = 0
        while scalar_theta_index(value, theta_lo, log_theta_ratio) < k + 1:
            if changes >= max_adjustments:
                return empty
            value = np.nextafter(value, np.inf)
            changes += 1
        previous = np.nextafter(value, -np.inf)
        while scalar_theta_index(previous, theta_lo, log_theta_ratio) >= k + 1:
            if changes >= max_adjustments:
                return empty
            value = previous
            previous = np.nextafter(value, -np.inf)
            changes += 1
        if value < thresholds[k - 1]:
            return empty
        thresholds[k] = value
    return thresholds

@njit(cache=True, nogil=True, inline='always')
def threshold_theta_index(theta, theta_lo, log_theta_ratio, thresholds):
    """Equivalent scalar index, using upper-bound search over transitions."""
    if (thresholds.shape[0] == 0 or not math.isfinite(theta)
            or theta > math.pi):
        return scalar_theta_index(theta, theta_lo, log_theta_ratio)
    low = 0
    high = thresholds.shape[0]
    while low < high:
        middle = (low + high) // 2
        if theta < thresholds[middle]:
            high = middle
        else:
            low = middle + 1
    return low

@njit(cache=True, nogil=True)
def build_theta_bit_lut(theta_lo, thresholds):
    """Coarse float-bit buckets contain exact lower-bound starting indices."""
    empty = np.empty(0, dtype=np.int64)
    if (thresholds.shape[0] == 0 or not math.isfinite(theta_lo)
            or theta_lo <= 0.0 or theta_lo > math.pi):
        return empty, 0
    first = np.int64(_float64_bits(theta_lo) >> np.uint64(47))
    last = np.int64(_float64_bits(math.pi) >> np.uint64(47))
    count = last - first + 1
    if count < 1 or count > 4096:
        return empty, 0
    bits = thresholds.view(np.uint64)
    lut = np.empty(count, dtype=np.int64)
    position = 0
    for bucket in range(count):
        lower = np.uint64(first + bucket) << np.uint64(47)
        while position < bits.shape[0] and bits[position] <= lower:
            position += 1
        lut[bucket] = position
    return lut, first

@njit(cache=True, nogil=True, inline='always')
def bit_lut_theta_index(theta, theta_lo, log_theta_ratio, thresholds, lut, first):
    if (thresholds.shape[0] == 0 or not math.isfinite(theta)
            or theta > math.pi):
        return scalar_theta_index(theta, theta_lo, log_theta_ratio)
    if theta < theta_lo:
        return 0
    if lut.shape[0] == 0:
        return threshold_theta_index(theta, theta_lo, log_theta_ratio, thresholds)
    bucket = np.int64(_float64_bits(theta) >> np.uint64(47)) - np.int64(first)
    if bucket < 0 or bucket >= lut.shape[0]:
        return threshold_theta_index(theta, theta_lo, log_theta_ratio, thresholds)
    index = lut[bucket]
    while index < thresholds.shape[0] and theta >= thresholds[index]:
        index += 1
    return index

# ------------------------------------------------------- module selection

@njit(cache=True, parallel=True)
def min_distance_to_segments(receivers, start, direction, length):
    """Distance from every module to the nearest point of any segment."""
    n_recv = receivers.shape[0]
    out = np.empty(n_recv)
    for d in prange(n_recv):
        best = 1e300
        for i in range(start.shape[0]):
            ox = receivers[d, 0] - start[i, 0]
            oy = receivers[d, 1] - start[i, 1]
            oz = receivers[d, 2] - start[i, 2]
            along = ox * direction[i, 0] + oy * direction[i, 1] + oz * direction[i, 2]
            if along < 0.0:
                along = 0.0
            elif along > length[i]:
                along = length[i]
            dx = ox - along * direction[i, 0]
            dy = oy - along * direction[i, 1]
            dz = oz - along * direction[i, 2]
            value = dx * dx + dy * dy + dz * dz
            if value < best:
                best = value
        out[d] = math.sqrt(best)
    return out


@njit(cache=True, nogil=True)
def finish_pencils(keys, rows, order):
    """Merge chunk tables (sorted by ``order``) and turn moments into pencils.

    Returns ``(position (P,3), direction (P,3), w0, w2, time, major (P,3),
    var_major, var_minor, pos_cov (P,6))``.  The direction covariance is
    projected on the tangent plane of the mean direction and diagonalised
    there in closed form; ``pos_cov`` is ``xx yy zz xy xz yz``.
    """
    n = keys.shape[0]
    count = 0
    for i in range(n):
        if i == 0 or keys[order[i]] != keys[order[i - 1]]:
            count += 1
    acc = np.zeros((count, rows.shape[1]))
    k = -1
    for i in range(n):
        if i == 0 or keys[order[i]] != keys[order[i - 1]]:
            k += 1
        row = rows[order[i]]
        for c in range(rows.shape[1]):
            acc[k, c] += row[c]
    keep = 0
    for p in range(count):
        if acc[p, 0] > 0.0:
            keep += 1
    position = np.empty((keep, 3))
    direction = np.empty((keep, 3))
    w0 = np.empty(keep)
    w2 = np.empty(keep)
    time = np.empty(keep)
    major = np.empty((keep, 3))
    var_major = np.empty(keep)
    var_minor = np.empty(keep)
    pos_cov = np.empty((keep, 6))
    q = 0
    for p in range(count):
        a = acc[p]
        w = a[0]
        if w <= 0.0:
            continue
        mx = a[2] / w
        my = a[3] / w
        mz = a[4] / w
        position[q, 0] = mx
        position[q, 1] = my
        position[q, 2] = mz
        time[q] = a[5] / w
        w0[q] = w
        w2[q] = a[1]
        rx = a[6] / w
        ry = a[7] / w
        rz = a[8] / w
        norm = math.sqrt(rx * rx + ry * ry + rz * rz)
        dx = rx / norm
        dy = ry / norm
        dz = rz / norm
        direction[q, 0] = dx
        direction[q, 1] = dy
        direction[q, 2] = dz
        # direction covariance about the resultant
        cxx = a[11] / w - rx * rx
        cyy = a[12] / w - ry * ry
        czz = a[13] / w - rz * rz
        cxy = a[14] / w - rx * ry
        cxz = a[15] / w - rx * rz
        cyz = a[16] / w - ry * rz
        # tangent basis (e1, e2) at d
        if abs(dz) < 0.9:
            hx, hy, hz = 0.0, 0.0, 1.0
        else:
            hx, hy, hz = 1.0, 0.0, 0.0
        e1x = dy * hz - dz * hy
        e1y = dz * hx - dx * hz
        e1z = dx * hy - dy * hx
        nn = math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
        e1x /= nn
        e1y /= nn
        e1z /= nn
        e2x = dy * e1z - dz * e1y
        e2y = dz * e1x - dx * e1z
        e2z = dx * e1y - dy * e1x
        c11 = (e1x * (cxx * e1x + cxy * e1y + cxz * e1z)
               + e1y * (cxy * e1x + cyy * e1y + cyz * e1z)
               + e1z * (cxz * e1x + cyz * e1y + czz * e1z))
        c22 = (e2x * (cxx * e2x + cxy * e2y + cxz * e2z)
               + e2y * (cxy * e2x + cyy * e2y + cyz * e2z)
               + e2z * (cxz * e2x + cyz * e2y + czz * e2z))
        c12 = (e1x * (cxx * e2x + cxy * e2y + cxz * e2z)
               + e1y * (cxy * e2x + cyy * e2y + cyz * e2z)
               + e1z * (cxz * e2x + cyz * e2y + czz * e2z))
        half = 0.5 * (c11 + c22)
        disc = math.sqrt(max(0.25 * (c11 - c22) ** 2 + c12 * c12, 0.0))
        var_major[q] = max(half + disc, 0.0)
        var_minor[q] = max(half - disc, 0.0)
        angle = 0.5 * math.atan2(2.0 * c12, c11 - c22)
        ca = math.cos(angle)
        sa = math.sin(angle)
        major[q, 0] = ca * e1x + sa * e2x
        major[q, 1] = ca * e1y + sa * e2y
        major[q, 2] = ca * e1z + sa * e2z
        pos_cov[q, 0] = max(a[17] / w - mx * mx, 0.0)
        pos_cov[q, 1] = max(a[18] / w - my * my, 0.0)
        pos_cov[q, 2] = max(a[19] / w - mz * mz, 0.0)
        pos_cov[q, 3] = a[20] / w - mx * my
        pos_cov[q, 4] = a[21] / w - mx * mz
        pos_cov[q, 5] = a[22] / w - my * mz
        q += 1
    return position, direction, w0, w2, time, major, var_major, var_minor, pos_cov
