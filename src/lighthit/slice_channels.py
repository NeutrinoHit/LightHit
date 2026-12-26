r"""Coefficient accumulation of the axial-slice basis: the harmonic channels of the light on every (slice, tick) row.

Why
---
The basis (:mod:`lighthit.axial_slices`) needs, for every slice :math:`r` of
the axis and every tick :math:`k` of the emission-time lattice, the sum

.. math::
    D_{(r,k), (f,j), c} = \sum_q \sum_i Q^{(f)}_i w_q\, f_j(\mathbf x_i(s_q))\,
        w_r(z_i(s_q))\, u_k(t_i(s_q))\, H_{i,c},
    \qquad H_{i,c} = P_\ell(\mu_i)\, Y_{\ell m}(\hat u'_i),

over the chord points :math:`(i, q)`: the light of field :math:`f`, the
transverse weight :math:`f_j \in \{1, x, y, x^2, y^2\}`
(:mod:`lighthit.transverse_stencil`), the axial and time Lagrange weights of
the point and the harmonic coefficients :math:`H` of its Cherenkov cone in
channel :math:`c = (\ell, m)`. A 100 GeV shower has about :math:`2\cdot10^5`
radiating elements, two chord nodes each, links to 2-4 slices and 1-4
ticks, and some 300 channels; the sum is the main cost of the compilation.

The points whose first link (base slice and base tick) is the same share all
their links. Such a group is deposited as one dense product,
:math:`(\text{links} \cdot F \cdot J) \times n_{group}` times
:math:`n_{group} \times C`; small groups go through an element loop in Numba.
The Fourier sum over the ticks of a slice, :func:`fourier_sum`, gives the
channels of the slice at the readout frequencies.

Notation
--------
As in :mod:`lighthit.axial_slices`, and

================================  =====================  ======================================
symbol                            name in the code       meaning
================================  =====================  ======================================
:math:`H_{i,c}`                   ``harmonics``          cone coefficients of channel :math:`c`
:math:`(r, k)`                    row                    a (slice, tick) pair, one row of ``deposit``
:math:`(f, j)`                    factor column          field :math:`f`, transverse weight :math:`j`
:math:`D`                         ``deposit``            the sum above, (rows, F * J, C)
================================  =====================  ======================================

Method
------
For every chord node :math:`q`:

1. **Cone coefficients** (:func:`cone_harmonics_into`): :math:`H_{i,c}` of a
   block of chord points, in parallel.
2. **Groups** (:func:`deposit_node`): the points sorted by their first link;
   a group of at least :data:`GEMM_GROUP` points adds
   :math:`(W \otimes F)^T H` to its rows, the others are added point by point
   (:func:`deposit_on_rows`).

Then, per slice:

3. **Fourier sum** (:func:`fourier_sum`): :math:`A_{r,(f,j),c}(\omega) =
   \sum_k D_{(r,k),(f,j),c}\, e^{i\omega k\Delta t}`.

Nothing is approximated here; the approximations are the weights
(:mod:`lighthit.axial_slices`). The order of the additions depends on the
grouping, so that :data:`GEMM_GROUP` and :data:`DEPOSIT_CHUNK` fix the last
bits of the channels; the number of Numba threads does not
(``tests/test_route_speedups.py``).

Documentation: docs/shower-route.md, "Axial-slice basis".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from numba import get_num_threads
    from ._jit import njit, prange
except ImportError as exc:  # pragma: no cover - exercised only without numba
    raise ImportError("slice_channels requires the optional 'accelerate' extra") from exc

from .axial_fast import HarmonicLayout, cone_harmonics_row_into

__all__ = ["CHANNELS_PER_BLOCK", "ChannelDeposit", "DEPOSIT_CHUNK", "GEMM_GROUP",
           "NodeLinks", "accumulate_channels", "channel_blocks", "cone_harmonics_into",
           "deposit_node", "deposit_on_rows", "fourier_sum"]

#: Chord points whose cone coefficients are held at once: a block of
#: 65536 points times the 277 channels of the shower route
#: (``KernelConfig.source_degree`` 32, :math:`|m| \le 4`) is 145 MB of
#: float64. Whole groups are taken, as many as fit; a block exceeds it only
#: when a single group does.
DEPOSIT_CHUNK = 65536

#: Smallest group deposited by a matrix product; smaller groups go through
#: the element loop. On a synthetic shower of 400000 elements, L = 32,
#: :math:`|m| \le 4`, 65 frequencies, 14 threads, the compilation took
#: 0.36-0.40 s for any value from 1 to 128 and 0.69 s with the element loop
#: alone; the channels differ by at most 1.3e-15 of the largest
#: (``PYTHONPATH=src python scripts/shower_basis/time_axial_slices.py``,
#: section "group size"). 32 is the value the golden outputs were recorded with.
GEMM_GROUP = 32

#: Fewest channels per parallel block of :func:`deposit_on_rows`. Every block
#: loops over all the points, so more blocks than ``channels / 16`` only
#: repeat that loop; the sums do not depend on the blocks.
CHANNELS_PER_BLOCK = 16


# ---------------------------------------------------------------------------
# 1. Cone coefficients
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, parallel=True)
def cone_harmonics_into(vectors: np.ndarray, cones: np.ndarray, starts: np.ndarray,
                        recurrence_a: np.ndarray, recurrence_b: np.ndarray, max_m: int,
                        out: np.ndarray) -> None:
    r"""The cone coefficients :math:`P_\ell(\mu_i)\,Y_{\ell m}(\hat u'_i)` of every point, in parallel (step 1).

    The formula of :func:`lighthit.axial_source.cone_harmonics`, row by row
    by :func:`lighthit.axial_fast.cone_harmonics_row_into`.

    Parameters
    ----------
    vectors : (N, 3) array
        :math:`\hat u'_i` in the axis frame.
    cones : (N,) array
        :math:`\mu_i`.
    starts : (L + 2,) int array
        :attr:`lighthit.axial_fast.HarmonicLayout.degree_start`.
    recurrence_a, recurrence_b : (L + 1, M + 1) arrays
        The recurrence of :func:`lighthit.axial_fast.harmonic_layout`.
    max_m : int
        :math:`M`.
    out : (N, C) array
        Overwritten.

    Returns
    -------
    None

    Example
    -------
    >>> from lighthit.axial_fast import harmonic_layout
    >>> layout = harmonic_layout(2, 0)
    >>> out = np.empty((1, 3))
    >>> cone_harmonics_into(vectors=np.array([[0.0, 0.0, 1.0]]), cones=np.zeros(1),
    ...     starts=layout.degree_start, recurrence_a=layout.recurrence_a,
    ...     recurrence_b=layout.recurrence_b, max_m=0, out=out)
    >>> out.round(6).tolist()
    [[0.282095, 0.0, -0.315392]]
    """
    for i in prange(vectors.shape[0]):
        cone_harmonics_row_into(x=vectors[i, 0], y=vectors[i, 1], z=vectors[i, 2],
                                cone_cosine=cones[i], starts=starts, recurrence_a=recurrence_a,
                                recurrence_b=recurrence_b, max_m=max_m, out=out[i])


# ---------------------------------------------------------------------------
# 2. Groups and their deposit
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, parallel=True)
def deposit_on_rows(rows: np.ndarray, weights: np.ndarray, factors: np.ndarray,
                    harmonics: np.ndarray, out: np.ndarray, blocks: int) -> None:
    r"""Add every point to the rows of its links: ``out[row, k, c] += weights[i, j] * factors[i, k] * harmonics[i, c]`` (step 2).

    .. math::
        D_{\mathrm{row}(i,j), k, c} \mathrel{+}= W_{i,j}\, F_{i,k}\, H_{i,c}.

    Parallel over blocks of channels, so that no two threads write one entry;
    within a block the points and links are added in their order, so the sums
    do not depend on ``blocks``. Zero weights and factors are skipped.

    Parameters
    ----------
    rows : (N, K) int array
        Row of link :math:`j` of point :math:`i`.
    weights : (N, K) array
        :math:`W_{i,j}`: axial times time weight of the link.
    factors : (N, F * J) array
        :math:`F_{i,k} = Q^{(f)}_i w_q f_j`.
    harmonics : (N, C) array
        :math:`H_{i,c}`.
    out : (R, F * J, C) array
        Added to.
    blocks : int
        Number of channel blocks, at least 1 (:func:`channel_blocks`).

    Returns
    -------
    None

    Example
    -------
    >>> out = np.zeros((2, 1, 1))
    >>> deposit_on_rows(rows=np.array([[0, 1]]), weights=np.array([[0.25, 0.75]]),
    ...     factors=np.array([[2.0]]), harmonics=np.array([[1.0]]), out=out, blocks=1)
    >>> out.ravel().tolist()
    [0.5, 1.5]
    """
    count, links = rows.shape
    columns = factors.shape[1]
    channels = out.shape[2]
    for block in prange(blocks):
        channel_low = (channels * block) // blocks
        channel_high = (channels * (block + 1)) // blocks
        for i in range(count):
            for j in range(links):
                row = rows[i, j]
                weight = weights[i, j]
                if weight == 0.0:
                    continue
                for k in range(columns):
                    weight_factor = weight * factors[i, k]
                    if weight_factor == 0.0:
                        continue
                    for c in range(channel_low, channel_high):
                        out[row, k, c] += weight_factor * harmonics[i, c]


def channel_blocks(channels: int) -> int:
    r"""Number of parallel channel blocks of :func:`deposit_on_rows`: the threads, at most ``channels / 16``.

    Parameters
    ----------
    channels : int
        :math:`C`.

    Returns
    -------
    int
        :math:`\max(1, \min(\text{threads}, \lfloor C / 16 \rfloor))`
        (:data:`CHANNELS_PER_BLOCK`).

    Example
    -------
    >>> channel_blocks(8)
    1
    """
    return max(1, min(int(get_num_threads()), channels // CHANNELS_PER_BLOCK))


@dataclass(frozen=True)
class NodeLinks:
    r"""The chord points of one chord node and their links to the (slice, tick) rows.

    Attributes
    ----------
    rows : (N, K) int array
        Row of every link.
    group_key : (N,) int array
        Row of the first link (base slice, base tick) among all rows, before
        any rows were dropped: points with the same key share all their links.
    weights : (N, K) array
        Weight of every link, zero for a link that is not kept.
    factors : (N, F * J) array
        :math:`Q^{(f)}_i w_q f_j`.
    vectors : (N, 3) array
        :math:`\hat u'_i`.
    cones : (N,) array
        :math:`\mu_i`.
    live : (N, K) bool array or None
        The kept links, when some rows were dropped (point selection).
    """
    rows: np.ndarray
    group_key: np.ndarray
    weights: np.ndarray
    factors: np.ndarray
    vectors: np.ndarray
    cones: np.ndarray
    live: np.ndarray | None = None


def deposit_node(deposit: np.ndarray, node: NodeLinks, *, layout: HarmonicLayout, max_m: int,
                 blocks: int) -> None:
    r"""Add the points of one chord node to ``deposit`` group by group (steps 1-2).

    The points are sorted by their group key (stable); about
    :data:`DEPOSIT_CHUNK` points of whole groups at a time get their cone
    coefficients :math:`H` (:func:`cone_harmonics_into`). A group of
    :math:`n \ge` :data:`GEMM_GROUP` points with the common rows
    :math:`\mathrm{row}_j` adds

    .. math::
        D_{\mathrm{row}_j, k, c} \mathrel{+}= \sum_{i \in g} W_{i,j} F_{i,k} H_{i,c},

    a product :math:`(W \otimes F)^T H` of shape (links :math:`\cdot\,F J`, :math:`C`);
    the smaller groups go to :func:`deposit_on_rows`. Links that are not kept
    point to row 0 with weight 0 and are not added: a repeated row in one
    fancy-indexed addition would undo a real contribution to row 0.

    Parameters
    ----------
    deposit : (R, F * J, C) array
        Added to.
    node : NodeLinks
        The points of the node.
    layout : lighthit.axial_fast.HarmonicLayout
        The channels.
    max_m : int
        :math:`M`.
    blocks : int
        :func:`channel_blocks`.

    Returns
    -------
    None

    Example
    -------
    Two points in one group, light 1 and 3 on row 0, the isotropic channel
    :math:`Y_{00} = 1/\sqrt{4\pi}` only:

    >>> from lighthit.axial_fast import harmonic_layout
    >>> deposit = np.zeros((1, 1, 1))
    >>> node = NodeLinks(rows=np.zeros((2, 1), np.int64), group_key=np.zeros(2, np.int64),
    ...     weights=np.ones((2, 1)),
    ...     factors=np.array([[1.0], [3.0]]), vectors=np.array([[0.0, 0.0, 1.0]] * 2),
    ...     cones=np.zeros(2))
    >>> deposit_node(deposit, node, layout=harmonic_layout(0, 0), max_m=0, blocks=1)
    >>> bool(np.isclose(deposit[0, 0, 0], 4 / np.sqrt(4 * np.pi)))
    True
    """
    count = len(node.rows)
    links = node.rows.shape[1]
    columns = node.factors.shape[1]
    channels = deposit.shape[2]
    order = np.argsort(node.group_key, kind="stable")
    group_key = node.group_key[order]
    edges = np.flatnonzero(np.diff(group_key)) + 1
    group_start = np.concatenate(([0], edges))
    group_end = np.concatenate((edges, [count]))
    begin_group = 0
    while begin_group < len(group_start):
        # the whole groups that fit in DEPOSIT_CHUNK chord points, at least one
        first = group_start[begin_group]
        last_group = int(np.searchsorted(group_end, first + DEPOSIT_CHUNK, side="right"))
        last_group = max(last_group, begin_group + 1)
        last = group_end[last_group - 1]
        ids = order[first:last]

        # 1. H of these points
        harmonics = np.empty((last - first, channels))
        cone_harmonics_into(vectors=np.ascontiguousarray(node.vectors[ids]),
                            cones=np.ascontiguousarray(node.cones[ids]), starts=layout.degree_start,
                            recurrence_a=layout.recurrence_a, recurrence_b=layout.recurrence_b,
                            max_m=max_m, out=harmonics)
        weight = node.weights[ids]
        factor = node.factors[ids]

        # 2. small groups point by point, the others as one product each
        sizes = group_end[begin_group:last_group] - group_start[begin_group:last_group]
        small = np.repeat(sizes < GEMM_GROUP, sizes)
        if np.any(small):
            deposit_on_rows(rows=np.ascontiguousarray(node.rows[ids[small]]),
                            weights=np.ascontiguousarray(weight[small]),
                            factors=np.ascontiguousarray(factor[small]),
                            harmonics=np.ascontiguousarray(harmonics[small]), out=deposit,
                            blocks=blocks)
        for g in np.flatnonzero(sizes >= GEMM_GROUP) + begin_group:
            low = group_start[g] - first
            high = group_end[g] - first
            block = (weight[low:high, :, None] * factor[low:high, None, :]).reshape(high - low, -1)
            product = (block.T @ harmonics[low:high]).reshape(links, columns, channels)
            if node.live is not None:
                live_links = node.live[ids[low]]
                deposit[node.rows[ids[low], live_links]] += product[live_links]
            else:
                deposit[node.rows[ids[low]]] += product  # distinct rows per point
        begin_group = last_group


@dataclass(frozen=True)
class ChannelDeposit:
    r"""The sums :math:`D` of every (slice, tick) row.

    Attributes
    ----------
    deposit : (R, F * J, C) array
        :math:`D_{(r,k),(f,j),c}`.
    points_per_node : list of int
        Chord points deposited for every chord node.
    blocks : int
        Channel blocks of :func:`deposit_on_rows`.
    """
    deposit: np.ndarray
    points_per_node: list[int]
    blocks: int


def accumulate_channels(nodes: list[NodeLinks], *, rows: int, columns: int,
                        layout: HarmonicLayout, max_m: int) -> ChannelDeposit:
    r"""The sum :math:`D` over all chord nodes (steps 1-2 for every node).

    Parameters
    ----------
    nodes : list of NodeLinks
        One per chord node, in the order of the nodes.
    rows : int
        Number of (slice, tick) rows :math:`R`.
    columns : int
        :math:`F J`.
    layout : lighthit.axial_fast.HarmonicLayout
        The channels.
    max_m : int
        :math:`M`.

    Returns
    -------
    ChannelDeposit

    Example
    -------
    >>> from lighthit.axial_fast import harmonic_layout
    >>> node = NodeLinks(rows=np.zeros((1, 1), np.int64), group_key=np.zeros(1, np.int64),
    ...     weights=np.ones((1, 1)),
    ...     factors=np.ones((1, 1)), vectors=np.array([[0.0, 0.0, 1.0]]), cones=np.zeros(1))
    >>> accumulate_channels([node, node], rows=1, columns=1, layout=harmonic_layout(0, 0),
    ...                     max_m=0).points_per_node
    [1, 1]
    """
    channels = len(layout.kept)
    deposit = np.zeros((rows, columns, channels))
    blocks = channel_blocks(channels)
    points_per_node = []
    for node in nodes:
        points_per_node.append(len(node.rows))
        if len(node.rows):
            deposit_node(deposit, node, layout=layout, max_m=max_m, blocks=blocks)
    return ChannelDeposit(deposit=deposit, points_per_node=points_per_node, blocks=blocks)


# ---------------------------------------------------------------------------
# 3. Fourier sum
# ---------------------------------------------------------------------------

def fourier_sum(rows: np.ndarray, times_ns: np.ndarray, omega_per_ns: np.ndarray) -> np.ndarray:
    r"""The channels of a slice at the readout frequencies: :math:`\sum_k D_k\, e^{i\omega t_k}` (step 3).

    .. math::
        A_{n}(\omega) = \sum_k D_{k,n} \cos(\omega t_k) + i \sum_k D_{k,n} \sin(\omega t_k),

    two real matrix products, with :math:`t_k = k\,\Delta t` measured from
    the time origin of the lattice.

    Parameters
    ----------
    rows : (K, N) array
        :math:`D_{k,n}`: the ticks :math:`k` of the slice, any flattened
        columns :math:`n`.
    times_ns : (K,) array
        :math:`t_k`, ns.
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.

    Returns
    -------
    (N, W) complex array

    Example
    -------
    A unit at :math:`t = 1` ns and :math:`\omega = \pi/2`:

    >>> fourier_sum(np.array([[1.0]]), np.array([1.0]), np.array([0.0, np.pi / 2])).round(12)
    array([[1.+0.j, 0.+1.j]])
    """
    phase = np.outer(times_ns, omega_per_ns)
    block = rows.T
    return (block @ np.cos(phase)) + 1j * (block @ np.sin(phase))
