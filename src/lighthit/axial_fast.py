r"""The axial source compiled cell by cell, with real harmonics by recurrence in Numba.

Why
---
:meth:`lighthit.axial_source.AxialSource.of` multiplies every element by its
channels and frequencies before the sum over the cells: a payload of
elements x channels x frequencies complex numbers, 5.8 GB for 20000 elements
at the 277 channels and 65 frequencies of the shower route
(docs/route-speed.md), so it works in blocks of a few hundred elements and
computes the harmonics of every block once per chord node. Here the same sum
is done one cell at a time as a small dense matrix product, so that no
payload larger than one cell's links is made. Nothing is approximated: the lattice, the deposit,
the chord rule, the channels and the emission phases are those of the
reference; only the order of the additions differs
(``tests/test_axial_fast.py`` compares the two at relative 1e-10).

The real harmonics are computed by the recurrence of the normalised
associated Legendre functions (:func:`real_harmonics_into`), which the order
:math:`\ge 2` kernels of the shower basis (:mod:`lighthit._shower_basis`) and
of the muon joint source (:mod:`lighthit.muon.joint_source`) call inside
their own Numba loops with the table of :func:`harmonic_layout`.

Notation
--------
As in :mod:`lighthit.axial_source`, and

=================================  ======================  ====================================================
symbol                             name in the code        meaning
=================================  ======================  ====================================================
:math:`\bar P_\ell^m(\mu)`         ``value``               normalised associated Legendre function, :math:`N_{\ell m}P_\ell^m`
:math:`a_{\ell m}, b_{\ell m}`     ``recurrence_a, _b``    coefficients of the recurrence in :math:`\ell`
:math:`D_{j,n}`                    ``spread``              deposit matrix: :math:`Q_i w_q W_j` of link :math:`n = (q, i)`
:math:`H_{i,c}`                    ``angular``             :math:`P_\ell(\mu_i)\,Y_{\ell m}(\hat u'_i)` of channel :math:`c`
=================================  ======================  ====================================================

Method
------
1. **Frame** (:class:`lighthit.axial_source.AxisFrame`).
2. **Deposit** (:func:`lighthit.axial_source.deposit_on_lattice`), the same
   lattice as the reference.
3. **Channels** (:func:`harmonic_layout`, :func:`cone_harmonics_fast`):
   :math:`H_{i,c} = P_\ell(\mu_i)\,Y_{\ell m}(\hat u'_i)` by recurrence, for a
   block of elements.
4. **Sum per cell** (:func:`accumulate_cell_channels`): with the deposit
   matrix :math:`D` of the block (one column per chord point
   :math:`n = (q, i)`),

   .. math::
       A_{j,c}(\omega) \mathrel{+}= \sum_{n} D_{j,n}\, H_{i(n),c}\,
       e^{i\omega(t_n - t_{ref})},

   a product :math:`H^T (D\,e^{i\omega t})` over the links of cell :math:`j`.

Documentation: docs/shower-route.md, "Axial source".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

try:
    from numba import njit
except ImportError as exc:
    raise ImportError("axial_fast requires the optional 'accelerate' extra") from exc

from .axial_source import (AxialGrid, AxialSource, AxisFrame, channel_index,
                           deposit_on_lattice, source_summary)

if TYPE_CHECKING:
    from .g4_source import LightElements

__all__ = ["HarmonicLayout", "accumulate_cell_channels", "compile_axial_source_fast",
           "cone_harmonics_fast", "harmonic_layout", "real_harmonics_into"]


# ---------------------------------------------------------------------------
# Real harmonics by recurrence
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HarmonicLayout:
    r"""Where the channels of each degree sit, and the recurrence coefficients.

    Attributes
    ----------
    degree_start : (L + 2,) int array
        First channel of degree :math:`\ell`; the last entry is the number of
        channels.
    recurrence_a, recurrence_b : (L + 1, M + 1) arrays
        :math:`a_{\ell m}, b_{\ell m}` of :func:`real_harmonics_into`, for
        :math:`\ell \ge m + 2`; zero elsewhere.
    kept : (C,) int array
        Flat harmonic position :math:`\ell^2 + \ell + m` of each channel
        (:func:`lighthit.axial_source.channel_index`).
    channel_degree : (C,) int array
        :math:`\ell` of each channel.
    """
    degree_start: np.ndarray
    recurrence_a: np.ndarray
    recurrence_b: np.ndarray
    kept: np.ndarray
    channel_degree: np.ndarray


def harmonic_layout(degree: int, azimuthal_degree: int) -> HarmonicLayout:
    r"""The channels of :math:`\ell \le L`, :math:`|m| \le M` and the coefficients of their recurrence.

    .. math::
        a_{\ell m} = \sqrt{\frac{4\ell^2 - 1}{\ell^2 - m^2}}, \qquad
        b_{\ell m} = \sqrt{\frac{(2\ell + 1)\,((\ell - 1)^2 - m^2)}{(2\ell - 3)(\ell^2 - m^2)}}.

    Parameters
    ----------
    degree : int
        :math:`L`.
    azimuthal_degree : int
        :math:`M`; values above :math:`L` act as :math:`L`.

    Returns
    -------
    HarmonicLayout

    Example
    -------
    >>> harmonic_layout(2, 1).degree_start.tolist()
    [0, 1, 4, 7]
    """
    max_m = min(int(degree), int(azimuthal_degree))
    channels = channel_index(degree, max_m)
    starts = np.concatenate(([0], np.cumsum(np.bincount(channels.degree,
                                                         minlength=degree + 1))))
    recurrence_a = np.zeros((degree + 1, max_m + 1))
    recurrence_b = recurrence_a.copy()
    for m in range(max_m + 1):
        for ell in range(m + 2, degree + 1):
            recurrence_a[ell, m] = np.sqrt((4 * ell * ell - 1) / (ell * ell - m * m))
            recurrence_b[ell, m] = np.sqrt(((2 * ell + 1) * ((ell - 1) ** 2 - m * m))
                                           / ((2 * ell - 3) * (ell * ell - m * m)))
    return HarmonicLayout(degree_start=starts.astype(np.int64), recurrence_a=recurrence_a,
                          recurrence_b=recurrence_b, kept=channels.flat_index,
                          channel_degree=channels.degree)


# Hot loop: called once per direction. In _cone_harmonics_kernel, 20000
# directions at L = 32, M = 4 take 8.7 ms, 35 times less than the numpy
# cone_harmonics (PYTHONPATH=src python scripts/time_axial_source.py,
# on a loaded 14-core Mac, 2026-12-12).
@njit(cache=True, nogil=True)
def real_harmonics_into(x: float, y: float, z: float, degree: int, max_m: int,
                        starts: np.ndarray, recurrence_a: np.ndarray, recurrence_b: np.ndarray,
                        out: np.ndarray) -> None:
    r"""Real spherical harmonics :math:`Y_{\ell m}` of the direction :math:`(x, y, z)`, written into ``out``.

    With :math:`\mu = \cos\theta = z/r` and :math:`\sin\theta = \sqrt{x^2+y^2}/r`
    (computed from :math:`x, y`, so that there is no cancellation near the
    poles), the normalised :math:`\bar P_\ell^m = N_{\ell m}P_\ell^m` without
    the Condon-Shortley phase follow from :math:`\bar P_0^0 = 1/\sqrt{4\pi}` by

    .. math::
        \bar P_m^m = \sqrt{\tfrac{2m+1}{2m}}\,\sin\theta\,\bar P_{m-1}^{m-1}, \qquad
        \bar P_{m+1}^m = \sqrt{2m+3}\,\mu\,\bar P_m^m, \qquad
        \bar P_\ell^m = a_{\ell m}\,\mu\,\bar P_{\ell-1}^m - b_{\ell m}\,\bar P_{\ell-2}^m,

    and :math:`\cos m\varphi, \sin m\varphi` by the rotation
    :math:`e^{i m\varphi} = e^{i(m-1)\varphi} e^{i\varphi}`. Then
    :math:`Y_{\ell 0} = \bar P_\ell^0`, :math:`Y_{\ell, \pm m} = \sqrt2\,\bar P_\ell^m
    (\cos m\varphi, \sin m\varphi)`: the harmonics of
    :func:`lighthit.axial_source.real_spherical_harmonics`.

    Parameters
    ----------
    x, y, z : float
        The direction; it need not be a unit vector.
    degree, max_m : int
        :math:`L` and :math:`M \le L`.
    starts, recurrence_a, recurrence_b : arrays
        :class:`HarmonicLayout` of ``(degree, max_m)``.
    out : (C,) array
        Receives the channels in the order of
        :func:`lighthit.axial_source.channel_index`.

    Returns
    -------
    None

    Example
    -------
    >>> layout = harmonic_layout(1, 1)
    >>> out = np.empty(4)
    >>> real_harmonics_into(x=0.0, y=1.0, z=1.0, degree=1, max_m=1,
    ...                     starts=layout.degree_start, recurrence_a=layout.recurrence_a,
    ...                     recurrence_b=layout.recurrence_b, out=out)
    >>> out.round(6).tolist()
    [0.282095, 0.345494, 0.345494, 0.0]
    """
    radius = np.sqrt(x * x + y * y + z * z)
    mu = z / radius
    transverse = np.sqrt(x * x + y * y)
    sine = transverse / radius
    cos_phi = 1.0 if transverse == 0.0 else x / transverse
    sin_phi = 0.0 if transverse == 0.0 else y / transverse
    cos_m_phi = 1.0
    sin_m_phi = 0.0
    diagonal = 1.0 / np.sqrt(4 * np.pi)
    for m in range(max_m + 1):
        if m:
            # P_m^m from P_{m-1}^{m-1}; e^{i m phi} from e^{i (m-1) phi}
            diagonal *= np.sqrt((2.0 * m + 1) / (2.0 * m)) * sine
            cos_m_phi, sin_m_phi = (cos_m_phi * cos_phi - sin_m_phi * sin_phi,
                                    sin_m_phi * cos_phi + cos_m_phi * sin_phi)
        below = diagonal
        for ell in range(m, degree + 1):
            # P_l^m from P_{l-1}^m (previous) and P_{l-2}^m (below)
            if ell == m:
                value = below
            elif ell == m + 1:
                value = np.sqrt(2 * m + 3) * mu * below
                previous = value
            else:
                value = recurrence_a[ell, m] * mu * previous - recurrence_b[ell, m] * below
                below, previous = previous, value
            centre = starts[ell] + min(ell, max_m)
            if m == 0:
                out[centre] = value
            else:
                out[centre - m] = np.sqrt(2) * value * sin_m_phi
                out[centre + m] = np.sqrt(2) * value * cos_m_phi


# Hot loop: 20000 directions at L = 32, M = 4 take 8.7 ms, 35 times less than
# the numpy cone_harmonics (PYTHONPATH=src python scripts/time_axial_source.py,
# on a loaded 14-core Mac, 2026-12-12).
@njit(cache=True, nogil=True)
def _cone_harmonics_kernel(vectors: np.ndarray, cones: np.ndarray, starts: np.ndarray,
                           recurrence_a: np.ndarray, recurrence_b: np.ndarray,
                           max_m: int) -> np.ndarray:
    """Numba loop of :func:`cone_harmonics_fast` over the elements."""
    degree = len(starts) - 2
    result = np.empty((len(vectors), starts[-1]), np.float64)
    for i in range(len(vectors)):
        real_harmonics_into(x=vectors[i, 0], y=vectors[i, 1], z=vectors[i, 2], degree=degree,
                            max_m=max_m, starts=starts, recurrence_a=recurrence_a,
                            recurrence_b=recurrence_b, out=result[i])
        # P_l(mu) by Bonnet's recurrence, once per l for all its m
        before = 1.0
        current = cones[i]
        for ell in range(degree + 1):
            if ell == 0:
                legendre = 1.0
            elif ell == 1:
                legendre = current
            else:
                legendre = ((2 * ell - 1) * cones[i] * current - (ell - 1) * before) / ell
                before, current = current, legendre
            for c in range(starts[ell], starts[ell + 1]):
                result[i, c] *= legendre
    return result


def cone_harmonics_fast(degree: int, *, local_directions: np.ndarray, cone_cosine: np.ndarray,
                        azimuthal_degree: int) -> np.ndarray:
    r"""Harmonic coefficients :math:`P_\ell(\mu_i)\,Y_{\ell m}(\hat u'_i)` of Cherenkov cones, in Numba.

    The formula and its derivation are those of
    :func:`lighthit.axial_source.cone_harmonics`, its numpy reference;
    :math:`Y_{\ell m}` by :func:`real_harmonics_into` and :math:`P_\ell` by
    Bonnet's recurrence
    :math:`\ell P_\ell = (2\ell - 1)\mu P_{\ell-1} - (\ell - 1) P_{\ell-2}`.

    Parameters
    ----------
    degree : int
        :math:`L`.
    local_directions : (N, 3) array
        :math:`\hat u'_i` in the axis frame.
    cone_cosine : (N,) array
        :math:`\mu_i`.
    azimuthal_degree : int
        :math:`M`.

    Returns
    -------
    (N, C) array

    Example
    -------
    >>> cone_harmonics_fast(2, local_directions=np.array([[0.0, 0.0, 1.0]]),
    ...                     cone_cosine=np.array([0.0]), azimuthal_degree=0).round(6)
    array([[ 0.282095,  0.      , -0.315392]])
    """
    layout = harmonic_layout(degree, azimuthal_degree)
    return _cone_harmonics_kernel(
        vectors=np.ascontiguousarray(local_directions, dtype=float),
        cones=np.ascontiguousarray(cone_cosine, dtype=float), starts=layout.degree_start,
        recurrence_a=layout.recurrence_a, recurrence_b=layout.recurrence_b,
        max_m=min(int(degree), int(azimuthal_degree)))


# ---------------------------------------------------------------------------
# The sum, one cell at a time
# ---------------------------------------------------------------------------

# Hot loop: a block of 16384 elements, 2 chord nodes, 1850 cells, 277 channels
# and 65 frequencies take 0.33 s
# (PYTHONPATH=src python scripts/time_axial_source.py,
# on a loaded 14-core Mac, 2026-12-12).
def accumulate_cell_channels(spread: csr_matrix, *, angular: np.ndarray,
                             node_elements: np.ndarray, times_ns: np.ndarray,
                             omega_per_ns: np.ndarray, reference_ns: float, out: np.ndarray,
                             link_chunk: int) -> None:
    r"""Add :math:`\sum_n D_{j,n} H_{i(n),c}\, e^{i\omega(t_n - t_{ref})}` to every cell :math:`j` of ``out``.

    For cell :math:`j` the links :math:`n` are the nonzero entries of row
    :math:`j` of :math:`D`; their sum is the real matrix products
    :math:`H^T (D \cos\omega t)` and :math:`H^T (D \sin\omega t)` over up to
    ``link_chunk`` links at a time.

    Parameters
    ----------
    spread : (cells, links) CSR matrix
        :math:`D_{j,n} = Q_i w_q W_j`.
    angular : (elements, channels) array
        :math:`H`.
    node_elements : (links,) int array
        :math:`i(n)`, the element of link :math:`n`.
    times_ns : (links,) array
        :math:`t_n`, ns.
    omega_per_ns : (F,) array
        :math:`\omega`, rad/ns.
    reference_ns : float
        :math:`t_{ref}`, ns.
    out : (cells, channels, F) complex array
        Updated in place.
    link_chunk : int
        Largest number of links of one product.

    Returns
    -------
    None

    Example
    -------
    >>> spread = csr_matrix(np.array([[2.0]]))
    >>> out = np.zeros((1, 1, 1), complex)
    >>> accumulate_cell_channels(spread, angular=np.array([[0.5]]), node_elements=np.array([0]),
    ...                          times_ns=np.array([0.0]), omega_per_ns=np.array([0.0]),
    ...                          reference_ns=0.0, out=out, link_chunk=8)
    >>> out.ravel().tolist()
    [(1+0j)]
    """
    omega = np.asarray(omega_per_ns, float)
    times = np.asarray(times_ns, float)
    phase = np.exp(1j * (times[:, None] - reference_ns) * omega[None, :])
    for cell in range(spread.shape[0]):
        low, high = spread.indptr[cell:cell + 2]
        for begin in range(low, high, link_chunk):
            end = min(begin + link_chunk, high)
            link = spread.indices[begin:end]
            weight = spread.data[begin:end, None]
            harmonics = angular[node_elements[link]]
            out[cell].real += harmonics.T @ (weight * phase[link].real)
            out[cell].imag += harmonics.T @ (weight * phase[link].imag)


# 20000 elements, 277 channels, 65 frequencies, cells of 0.12 m: 0.77 s, 15 times
# less than AxialSource.of (PYTHONPATH=src python scripts/time_axial_source.py,
# on a loaded 14-core Mac, 2026-12-12).
def compile_axial_source_fast(elements: LightElements, degree: int, omega_per_ns: np.ndarray, *,
                              azimuthal_degree: int = 0, cell_m: float | None = None,
                              bins: int = 512, across_m: float | None = None,
                              deposit: str = "linear", element_order: int = 2,
                              frame: AxisFrame | None = None, chunk: int = 16384,
                              link_chunk: int = 8192, axial_only: bool = False) -> AxialSource:
    r"""The axial source of :meth:`lighthit.axial_source.AxialSource.of`, summed cell by cell (steps 1-4).

    Parameters
    ----------
    elements : lighthit.g4_source.LightElements
        The elements, one photon count each.
    degree : int
        :math:`L`.
    omega_per_ns : (F,) array
        :math:`\omega`, rad/ns.
    azimuthal_degree : int
        :math:`M`.
    cell_m, bins, across_m, deposit, element_order, axial_only
        The lattice, :class:`lighthit.axial_source.AxialGrid`.
    frame : AxisFrame, optional
        :meth:`AxisFrame.of` the elements if omitted.
    chunk : int
        Elements per block of :math:`H`. 16384: a memory choice; at the 277
        channels of the shower route the block is 36 MB.
    link_chunk : int
        Links per product of :func:`accumulate_cell_channels`. 8192: a
        memory choice; at 277 channels and 65 frequencies the operands of one
        product are 18 MB (harmonics) and 8.5 MB (phases).

    Returns
    -------
    AxialSource
        Its ``summary`` gains ``compiler``.

    Example
    -------
    >>> from lighthit.sources import CherenkovTrack
    >>> track = CherenkovTrack([0.0, 0.0, -2.0], [0.0, 0.0, 1.0], 4.0, beta=0.99)
    >>> elements = track.to_elements(step_m=0.25).field(0)
    >>> source = compile_axial_source_fast(elements, 2, [0.0], cell_m=0.25)
    >>> light = source.channels[:, 0, 0].sum().real * np.sqrt(4 * np.pi)
    >>> bool(np.isclose(light, elements.photons.sum()))
    True
    """
    grid = AxialGrid(cell_m=cell_m, across_m=across_m, bins=bins, deposit=deposit,
                     element_order=element_order, axial_only=axial_only)
    if not isinstance(degree, (int, np.integer)) or degree < 0:
        raise ValueError("degree must be a nonnegative integer")
    if not isinstance(azimuthal_degree, (int, np.integer)) or azimuthal_degree < 0:
        raise ValueError("azimuthal_degree must be a nonnegative integer")
    if not isinstance(chunk, (int, np.integer)) or chunk < 1 or link_chunk < 1:
        raise ValueError("chunk sizes must be positive")
    omega = np.atleast_1d(np.asarray(omega_per_ns, float))
    if omega.ndim != 1 or not len(omega) or not np.isfinite(omega).all():
        raise ValueError("omega_per_ns must be a nonempty finite 1-D array")
    photons = np.asarray(elements.photons, float)
    if (not len(photons) or not np.isfinite(photons).all() or np.any(photons < 0)
            or photons.sum() <= 0):
        raise ValueError("photons must be finite, nonnegative and not all zero")

    # 1. frame
    frame = frame or AxisFrame.of(elements)

    # 2. chord points deposited on the lattice of the reference
    cells = deposit_on_lattice(elements, frame, grid)
    nodes, corners, count = cells.cell.shape

    # 3-4. per block of elements: H by recurrence, then the sum cell by cell
    channels = channel_index(degree, azimuthal_degree)
    table = np.zeros((len(cells.centre_m), len(channels.flat_index), len(omega)), complex)
    reference = float(np.asarray(elements.start_ns).min())
    for begin in range(0, count, int(chunk)):
        piece = slice(begin, begin + int(chunk))
        size = len(photons[piece])
        angular = cone_harmonics_fast(degree,
                                      local_directions=frame.rotate(elements.direction[piece]),
                                      cone_cosine=elements.cone_cosine[piece],
                                      azimuthal_degree=azimuthal_degree)
        # link n = (q, i) is column q * size + i of D
        link_column = (np.arange(nodes)[:, None, None] * size
                       + np.arange(size)[None, None, :]).repeat(corners, axis=1)
        spread = coo_matrix(
            ((photons[piece][None, None, :] * cells.weight[:, :, piece]).reshape(-1),
             (cells.cell[:, :, piece].reshape(-1), link_column.reshape(-1))),
            shape=(len(cells.centre_m), size * nodes)).tocsr()
        accumulate_cell_channels(spread, angular=angular,
                                 node_elements=np.tile(np.arange(size), nodes),
                                 times_ns=cells.time_ns[:, piece].reshape(-1),
                                 omega_per_ns=omega, reference_ns=reference, out=table,
                                 link_chunk=int(link_chunk))

    summary = source_summary(elements, frame, cells, degree=degree,
                             azimuthal_degree=azimuthal_degree, grid=grid,
                             reference_ns=reference)
    summary.update(coefficients=int(table.size), compiler="cell by cell, no approximation")
    return AxialSource(frame=frame, z_m=cells.centre_m[:, 0], transverse_m=cells.centre_m[:, 1:],
                       channels=table, kept=channels.flat_index, channel_degree=channels.degree,
                       degree=int(degree), azimuthal_degree=int(azimuthal_degree),
                       reference_ns=reference, summary=summary)
