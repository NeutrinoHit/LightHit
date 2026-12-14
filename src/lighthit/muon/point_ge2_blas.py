r"""Order :math:`\ge 2` of the muon's secondary point sources: the point operator contracted in batched real matrix products.

Why
---
The secondaries of a muon (delta electrons, small showers) are point
sources with an angular distribution of their light; their order
:math:`\ge 2` at an OM is the point operator of
:func:`lighthit.muon.point_ge2.apply_point_spectral`, which evaluates the
radial spline of the table for every (point, OM, degree, detector pair,
frequency) in a scalar loop. Here the pairs (point, OM) of one wavelength
band and one interval of the radial grid are stacked into the rows of a real
matrix, and the spline coefficients of that band and interval into a second
real matrix: one matrix product (BLAS) evaluates all frequencies of all
pairs. Only the order of the floating-point additions changes: every point,
every harmonic up to the supplied degrees, every coefficient of the radial
cubic, every wavelength band and every frequency is kept, and no new basis
is introduced. ``tests/test_point_ge2_blas.py`` checks the result against
the scalar operator, against a plain numpy sum of the formula below (with
the geometry and rotations of :mod:`lighthit.rotation`) to relative
:math:`10^{-12}`, and against :math:`\sqrt{4\pi}\,s\,e^{-\mu_a r}/(4\pi
r^2)\,e^{i\omega(t + r/v)}` for an isotropic source seen by an isotropic
OM with the constant coefficient 1.

Notation
--------
===============================  ==================================  ===========
symbol                           name in the code                    unit
===============================  ==================================  ===========
:math:`\mathbf x_p,\ t_p`        point position, emission time       m, ns
                                 (``points_m``, ``times_ns``)
:math:`S_{b,p,\ell m}`           real angular coefficients of point  1
                                 :math:`p` in band :math:`b`,
                                 :math:`\ell \le L`, :math:`|m| \le M`
                                 (``angular``, kept layout)
:math:`\mathbf r_j,\ \hat n_j`   OM position and axis (``receivers``,  m, 1
                                 ``looks``)
:math:`\mathbf r,\ r`            :math:`\mathbf r_j - \mathbf x_p` in  m
                                 the frame of the table, its length
:math:`\theta,\ \varphi`         polar angles of :math:`\hat r`      rad
:math:`E^\ell_{\nu m}`           real rotation rows                  1
                                 (:func:`lighthit.rotation.rotation_rows_explicit`)
:math:`Y_{\lambda\mu}(\hat a)`   real harmonics of the OM axis in    1
                                 the frame of :math:`\hat r`
:math:`\alpha_\lambda`           Legendre coefficients of the        1
                                 acceptance, :math:`\lambda \le L_A`
:math:`(\lambda, \mu)`           detector pair, :math:`0 \le \mu     1
                                 \le \lambda` (``pair_lambda``,
                                 ``pair_mu``)
:math:`i,\ \tau`                 interval of the radial grid and     1
                                 :math:`\tau = \ln r - \ln r_i`
:math:`c^{(q)}_{b i \ell \kappa}(\omega)`  cubic coefficient of   1
                                 :math:`\tau^{3-q}`, pair
                                 :math:`\kappa` (``coefficients``)
:math:`s_{bj}`                   OM factor of band :math:`b`         m\ :sup:`2`
                                 (``out_scale``)
:math:`\mu_{a,b},\ v_b`          absorption, light speed             1/m, m/ns
:math:`\omega`                   frequencies (``omega``)             rad/ns
===============================  ==================================  ===========

Method
------
The operator (the same as the scalar one):

.. math::
    G_j(\omega) = e^{i\omega t_0} \sum_{p,b} s_{bj}\,
    \frac{e^{-\mu_{a,b} r}}{4\pi r^2}\, e^{i\omega (t_p - t_0 + r/v_b)}
    \sum_{\ell,\kappa} W_{b p j,\ell\kappa}
    \sum_{q=0}^{3} c^{(q)}_{b i\ell\kappa}(\omega)\,\tau^{3-q},

with :math:`t_0 = \min_p t_p` (without :math:`r/v_b` for tables of
absolute phase) and the angular weight of pair :math:`\kappa = (\lambda, \mu)`

.. math::
    W_{\ell\kappa} = \alpha_\lambda\big(Y_{\lambda\mu}(\hat a)\,S'_{\ell\mu}
    + Y_{\lambda,-\mu}(\hat a)\,S'_{\ell,-\mu}\big), \qquad
    S'_{\ell\nu} = \sum_m E^\ell_{\nu m}(\theta, \varphi)\,S_{\ell m},

the second term absent at :math:`\mu = 0`. Pairs at :math:`r` outside
``radial_window_m`` and pairs whose point is dark in every band seen by the
OM are skipped.

1. **Frame**: points, OMs and axes are rotated into the frame of the table
   (``frame``) about its centre; the clock is shifted by :math:`t_0`.
2. **Pairs** (:func:`supported_pairs`): every (point, OM) pair inside the
   radial window with :math:`r`, :math:`i` and :math:`\tau`
   (:func:`lighthit._directional_numba.radial_interval`).
3. **Angular weights** (:func:`angular_weights`): per pair and band,
   :math:`W_{\ell\kappa}` from the geometry
   (:func:`lighthit._directional_numba.pair_geometry`,
   :func:`~lighthit._directional_numba.axis_in_pair_frame`), the harmonics
   (:func:`~lighthit._directional_numba.real_harmonics_full_into`) and the
   rotation rows (:func:`~lighthit._directional_numba.wigner_d_into`,
   :func:`~lighthit._directional_numba.real_rotation_rows_into`).
4. **Matrix product** (:func:`contract_pairs`): the pairs are sorted by
   their interval :math:`i` and taken in blocks of ``block_size`` rows. The
   design matrix of a block and band has the row
   :math:`D_{(\ell\kappa q)} = W_{\ell\kappa}\,\tau^{3-q}`; the coefficient
   matrix (:func:`coefficient_matrix`) has the rows :math:`(\ell\kappa q)`
   and the columns :math:`(\omega, \text{re/im})`. :math:`D C` is
   :math:`\sum_{\ell\kappa q} W\,c^{(q)}\tau^{3-q}` for every frequency.
   The scalar operator sums the cubic by Horner's rule; this is the
   reassociation, of relative size :math:`10^{-16}` per term.
5. **Scale and phase** (:func:`accumulate_pairs`): each row times
   :math:`s_{bj} e^{-\mu_{a,b} r}/(4\pi r^2)\,e^{i\omega(t_p - t_0 +
   r/v_b)}`, added to its OM; at the end the factor
   :math:`e^{i\omega t_0}`.

:func:`apply_point_spectral_blas_multi` does the same for several sources
with their own frames and clocks in one pass, so that one product covers
the pairs of all sources in an interval.

Memory: the coefficient matrices of read-only packs are kept between calls
up to ``MATRIX_CACHE_BYTES``; a block holds
``8*block_size*((bands+4)*(degree+1)*pairs + 2*frequencies)`` bytes; no array
of shape (all points, all OMs, all frequencies) is formed. The thread count
of BLAS is set by the caller's environment. Documentation:
``docs/muon-route.md`` (secondaries, order :math:`\ge 2`).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .._directional_numba import (axis_in_pair_frame, pair_geometry, radial_interval,
                                  real_harmonics_full_into, real_rotation_rows_into,
                                  wigner_d_into, wigner_start_norms)
from ..axial_fast import harmonic_layout

#: Bytes of coefficient matrices of read-only packs kept between calls (and,
#: per call, of writable packs). The value of the code before the rewrite; one
#: (band, interval) matrix of the bundle pack is a small part of it.
MATRIX_CACHE_BYTES = 64 * 2 ** 20
#: Most points of one source taken together by :func:`apply_point_spectral_blas`
#: (with ``pair_budget_bytes``). The value of the code before the rewrite.
MAX_POINT_CHUNK = 8192
#: Bytes of the pair inventory counted per (point, OM) pair by
#: :func:`apply_point_spectral_blas`: five 8-byte arrays (point, OM,
#: :math:`r`, :math:`i`, :math:`\tau`) are 40 bytes, rounded up to the next
#: power of two as in the code before the rewrite. Counting 40 would change
#: the chunks of points and so the order of the additions.
PAIR_BYTES = 2 ** int(np.ceil(np.log2(5 * 8)))
#: Parallel tasks of :func:`angular_weights` at most; pairs are independent,
#: so the value changes the speed only. The value of the code before the
#: rewrite.
WEIGHT_TASKS = 64

_matrix_cache: OrderedDict = OrderedDict()
_matrix_cache_bytes = 0


# ---------------------------------------------------------------------------
# Intermediate results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PointPairs:
    r"""The (point, OM) pairs inside the radial window (step 2).

    Attributes
    ----------
    points : (P,) int array
        Point of each pair.
    receivers : (P,) int array
        OM of each pair.
    radius_m : (P,) array
        :math:`r`, m.
    interval : (P,) int array
        :math:`i`.
    offset : (P,) array
        :math:`\tau`.
    """
    points: np.ndarray
    receivers: np.ndarray
    radius_m: np.ndarray
    interval: np.ndarray
    offset: np.ndarray

    def __len__(self):
        return len(self.points)

    @classmethod
    def concatenate(cls, parts: list[PointPairs]) -> PointPairs:
        """One inventory from several, in their order."""
        return cls(*(np.concatenate([getattr(part, name) for part in parts])
                     for name in ('points', 'receivers', 'radius_m', 'interval', 'offset')))


@dataclass(frozen=True)
class PointSystem:
    """Points and OMs in the frame of the table (step 1).

    Attributes
    ----------
    points : (N, 3) array
        Point positions, m.
    receivers : (R, 3) array
        OM positions, m.
    looks : (R, 3) array
        OM axes.
    angular : (bands, N, channels) array
        :math:`S_{b,p,\\ell m}`.
    times_ns : (N,) array
        :math:`t_p - t_0`, ns.
    out_scale : (bands, R) array
        :math:`s_{bj}`.
    emitting : (bands, N) bool array
        Points with a nonzero channel in the band.
    """
    points: np.ndarray
    receivers: np.ndarray
    looks: np.ndarray
    angular: np.ndarray
    times_ns: np.ndarray
    out_scale: np.ndarray
    emitting: np.ndarray


@dataclass(frozen=True)
class OperatorLayout:
    """Degrees and index tables of the operator.

    Attributes
    ----------
    degree : int
        :math:`L`.
    max_m : int
        :math:`M = \\min(L, \\text{azimuthal degree})`.
    max_out : int
        :math:`L_A`.
    starts : (L + 2,) int array
        First channel of every degree in the kept layout.
    alpha : (L_A + 1,) array
        :math:`\\alpha_\\lambda`.
    pair_lambda, pair_mu : (K,) int arrays
        Detector pairs.
    start_norm : 2-D array
        :func:`lighthit._directional_numba.wigner_start_norms`.
    jmax : int
        :math:`\\max(M, L_A)`.
    """
    degree: int
    max_m: int
    max_out: int
    starts: np.ndarray
    alpha: np.ndarray
    pair_lambda: np.ndarray
    pair_mu: np.ndarray
    start_norm: np.ndarray
    jmax: int


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def apply_point_spectral_blas(bundle: dict, frame: object, points_m: np.ndarray,
                              angular: np.ndarray, times_ns: np.ndarray, receivers_m: np.ndarray,
                              looks: np.ndarray, alpha: np.ndarray, out_scale: np.ndarray, *,
                              azimuthal_degree: int = 4,
                              radial_window_m: tuple[float, float] = (3., 300.),
                              block_size: int = 128, pair_budget_bytes: int = 32 * 2 ** 20,
                              precision: str = 'float64') -> np.ndarray:
    """Order >=2 spectrum of point sources at OMs: the point operator by matrix products.

    Parameters
    ----------
    bundle : dict
        Table of order >=2: ``degree``, ``acceptance_degree``, ``omega``
        (rad/ns), ``log_r``, ``pair_lambda``, ``pair_mu``, ``coefficients``
        (band, interval, degree, pair, 4, frequency) complex, ``absorption``
        (1/m), ``speed`` (m/ns), ``phase`` (``'flight'`` or absolute).
    frame : AxisFrame
        Frame of the table: ``centre_m`` and ``rotate``.
    points_m : (N, 3) array
        Point positions, m.
    angular : (bands, N, channels) array
        Real angular coefficients in the kept layout of degree ``degree`` and
        ``azimuthal_degree``.
    times_ns : (N,) array
        Emission times, ns.
    receivers_m, looks : (R, 3) arrays
        OM positions (m) and axes.
    alpha : (>= L_A + 1,) array
        Legendre coefficients of the acceptance.
    out_scale : (bands, R) array
        OM factor per band, m^2.
    azimuthal_degree : int
        :math:`M` of ``angular``; 4, the default of
        :attr:`lighthit.transport.KernelConfig.azimuthal_degree`.
    radial_window_m : (float, float)
        Pairs with :math:`r` outside are skipped; inside the grid of the
        table. The default is the route's
        (:func:`lighthit.muon.point_ge2.apply_point_spectral`).
    block_size : int
        Pairs per matrix product.
    pair_budget_bytes : int
        Memory of the pair inventory of one chunk of points, at least
        ``PAIR_BYTES`` (one pair).
    precision : str
        ``'float64'``, or ``'float32'`` for complex64 coefficients: the
        products in single precision on a zero-copy view of the pack, the
        geometry, weights and sums in double.

    Returns
    -------
    (frequencies, R) complex array
        Photoelectrons per unit of the spectrum, as the scalar operator.

    Notes
    -----
    The block size, the pair budget and the defaults of the radial window
    are the values of the code before the rewrite.

    Example
    -------
    ``tests/test_point_ge2_blas.py`` builds a random pack and compares with
    :func:`lighthit.muon.point_ge2.apply_point_spectral`.
    """
    if precision not in ('float64', 'float32'):
        raise ValueError("precision must be 'float64' or 'float32'")
    if np.iscomplexobj(angular):
        raise ValueError('point angular coefficients must be real')
    if (not isinstance(azimuthal_degree, (int, np.integer))
            or isinstance(azimuthal_degree, (bool, np.bool_)) or azimuthal_degree < 0):
        raise ValueError('azimuthal_degree must be a nonnegative integer')
    for value, name, minimum in [(block_size, 'block_size', 1),
                                 (pair_budget_bytes, 'pair_budget_bytes', PAIR_BYTES)]:
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                or value < minimum):
            raise ValueError(f'{name} must be an integer >= {minimum}')
    values = np.ascontiguousarray(angular, dtype=float)
    points = np.asarray(points_m, float)
    times = np.asarray(times_ns, float)
    receivers = np.atleast_2d(np.asarray(receivers_m, float))
    normals = np.atleast_2d(np.asarray(looks, float))
    scale = np.ascontiguousarray(out_scale, dtype=float)
    if (times.ndim != 1 or points.ndim != 2 or points.shape[1] != 3
            or receivers.ndim != 2 or receivers.shape[1] != 3):
        raise ValueError('points and receivers require three coordinates; clocks must be one-dimensional')
    degree = int(bundle['degree'])
    channels = int(harmonic_layout(degree, min(degree, int(azimuthal_degree))).degree_start[-1])
    bands = len(bundle['absorption'])
    frequencies = len(bundle['omega'])
    if (values.shape != (bands, len(points), channels)
            or points.shape != (len(times), 3) or normals.shape != receivers.shape
            or scale.shape != (bands, len(receivers))):
        raise ValueError('incompatible point/spectral/angular/detector shapes')
    if not all(np.isfinite(a).all() for a in [values, points, times, receivers, normals, scale]):
        raise ValueError('point contraction requires finite values')
    if not len(points):
        return np.zeros((frequencies, len(receivers)), complex)
    low, high = checked_window(bundle, radial_window_m)
    layout = operator_layout(bundle, azimuthal_degree=azimuthal_degree, alpha=alpha)
    coefficients = checked_coefficients(bundle, precision)

    # 1. frame of the table, clock from the earliest point
    centre = np.asarray(frame.centre_m)
    reference = float(times.min())
    system = PointSystem(points=np.ascontiguousarray(frame.rotate(points - centre)),
                         receivers=np.ascontiguousarray(frame.rotate(receivers - centre)),
                         looks=np.ascontiguousarray(frame.rotate(normals)), angular=values,
                         times_ns=np.ascontiguousarray(times - reference), out_scale=scale,
                         emitting=np.ascontiguousarray(np.any(values != 0, axis=2)))
    result = np.zeros((len(receivers), frequencies), complex)
    local_cache = OrderedDict()

    # 2-5. pairs of one chunk of points; all OMs share the matrices of the chunk
    chunk = min(MAX_POINT_CHUNK, max(1, int(pair_budget_bytes) // max(PAIR_BYTES * len(receivers), 1)))
    for begin in range(0, len(points), chunk):
        end = min(begin + chunk, len(points))
        pairs = supported_pairs(system, log_r=np.asarray(bundle['log_r']), low=low, high=high,
                                begin=begin, end=end)
        if not len(pairs):
            continue
        contract_pairs(result, pairs=pairs, system=system, layout=layout, bundle=bundle,
                       coefficients=coefficients, block_size=block_size, precision=precision,
                       local_cache=local_cache)
    return result.T * np.exp(1j * np.asarray(bundle['omega']) * reference)[:, None]


def apply_point_spectral_blas_multi(bundle: dict, items: list, receivers_m: np.ndarray,
                                    looks: np.ndarray, alpha: np.ndarray, out_scale: np.ndarray, *,
                                    azimuthal_degree: int = 4,
                                    radial_window_m: tuple[float, float] = (3., 300.),
                                    block_size: int = 2048, precision: str = 'float32',
                                    per_item: bool = False) -> np.ndarray:
    """Sum of :func:`apply_point_spectral_blas` over several sources in one pass.

    Each source keeps its own frame, clock and pairs; the pairs of all
    sources are sorted by radial interval together, so one product of a
    (band, interval) covers many sources. The result equals the sum of the
    single calls up to the order of the additions (and single precision when
    asked).

    Parameters
    ----------
    bundle : dict
        As :func:`apply_point_spectral_blas`.
    items : list of tuples
        ``(frame, points_m, angular, times_ns, targets)`` per source;
        ``targets`` index the rows of ``receivers_m``, ``looks`` and the
        columns of ``out_scale`` that the source reaches.
    receivers_m, looks : (R, 3) arrays
        All OMs.
    alpha : array
        Legendre coefficients of the acceptance.
    out_scale : (bands, R) array
        OM factors.
    azimuthal_degree : int
        :math:`M` of the angular coefficients.
    radial_window_m : (float, float)
        Radial window, m.
    block_size : int
        Pairs per matrix product.
    precision : str
        ``'float32'`` (complex64 pack) or ``'float64'``.
    per_item : bool
        Return the spectrum of every source separately.

    Returns
    -------
    (frequencies, R) complex array, or (items, frequencies, R) with ``per_item``
        Zeros at the OMs a source does not reach.

    Notes
    -----
    The defaults of ``block_size`` and ``precision`` are the values of the
    code before the rewrite.

    Example
    -------
    ``tests/test_point_ge2_blas.py``: the sum and the separate spectra
    against single calls.
    """
    if precision not in ('float64', 'float32'):
        raise ValueError("precision must be 'float64' or 'float32'")
    receivers_all = np.atleast_2d(np.asarray(receivers_m, float))
    normals_all = np.atleast_2d(np.asarray(looks, float))
    scale_all = np.ascontiguousarray(out_scale, dtype=float)
    layout = operator_layout(bundle, azimuthal_degree=azimuthal_degree, alpha=alpha)
    bands = len(bundle['absorption'])
    omega = np.asarray(bundle['omega'])
    frequencies = len(omega)
    low, high = checked_window(bundle, radial_window_m)
    log_r = np.asarray(bundle['log_r'])
    coefficients = checked_coefficients(bundle, precision)

    # 1-2. every source in its own frame and clock, with its pairs
    points, values, times, rows_receiver, rows_look, rows_scale = [], [], [], [], [], []
    row_target, row_reference, row_item = [], [], []
    pair_parts = []
    point_offset = row_offset = 0
    for item_index, (frame, points_m, angular, times_ns, targets) in enumerate(items):
        targets = np.asarray(targets, np.int64)
        local = np.ascontiguousarray(angular, dtype=float)
        if not len(targets) or not len(local[0]):
            continue
        if local.shape[:2] != (bands, len(points_m)) or local.shape[2] != int(layout.starts[-1]):
            raise ValueError('incompatible point/spectral/angular shapes')
        centre = np.asarray(frame.centre_m)
        clock = np.asarray(times_ns, float)
        reference = float(clock.min())
        item = PointSystem(points=np.ascontiguousarray(frame.rotate(np.asarray(points_m, float) - centre)),
                           receivers=np.ascontiguousarray(frame.rotate(receivers_all[targets] - centre)),
                           looks=np.ascontiguousarray(frame.rotate(normals_all[targets])),
                           angular=local, times_ns=clock - reference,
                           out_scale=np.ascontiguousarray(scale_all[:, targets]),
                           emitting=np.ascontiguousarray(np.any(local != 0, axis=2)))
        pairs = supported_pairs(item, log_r=log_r, low=low, high=high, begin=0, end=len(item.points))
        if len(pairs):
            pair_parts.append(PointPairs(points=pairs.points + point_offset,
                                         receivers=pairs.receivers + row_offset,
                                         radius_m=pairs.radius_m, interval=pairs.interval,
                                         offset=pairs.offset))
        points.append(item.points)
        values.append(local)
        times.append(item.times_ns)
        rows_receiver.append(item.receivers)
        rows_look.append(item.looks)
        rows_scale.append(item.out_scale)
        row_target.append(targets)
        row_reference.append(np.full(len(targets), reference))
        row_item.append(np.full(len(targets), item_index))
        point_offset += len(item.points)
        row_offset += len(targets)
    out = (np.zeros((len(items), frequencies, len(receivers_all)), complex) if per_item
           else np.zeros((frequencies, len(receivers_all)), complex))
    if not pair_parts:
        return out
    values = np.ascontiguousarray(np.concatenate(values, axis=1))
    system = PointSystem(points=np.ascontiguousarray(np.concatenate(points)),
                         receivers=np.ascontiguousarray(np.concatenate(rows_receiver)),
                         looks=np.ascontiguousarray(np.concatenate(rows_look)), angular=values,
                         times_ns=np.ascontiguousarray(np.concatenate(times)),
                         out_scale=np.ascontiguousarray(np.concatenate(rows_scale, axis=1)),
                         emitting=np.ascontiguousarray(np.any(values != 0, axis=2)))
    row_target = np.concatenate(row_target)
    row_reference = np.concatenate(row_reference)
    row_item = np.concatenate(row_item)

    # 3-5. one pass over the intervals for the pairs of all sources
    result = np.zeros((len(system.receivers), frequencies), complex)
    contract_pairs(result, pairs=PointPairs.concatenate(pair_parts), system=system, layout=layout,
                   bundle=bundle, coefficients=coefficients, block_size=block_size,
                   precision=precision, local_cache=OrderedDict())
    result *= np.exp(1j * omega[None, :] * row_reference[:, None])
    if per_item:
        out[row_item, :, row_target] = result
        return out
    np.add.at(out.T, row_target, result)
    return out


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def operator_layout(bundle: dict, *, azimuthal_degree: int, alpha: np.ndarray) -> OperatorLayout:
    r"""Degrees, the kept channel layout and the detector pairs of the table.

    Parameters
    ----------
    bundle : dict
        ``degree``, ``acceptance_degree``, ``pair_lambda``, ``pair_mu``.
    azimuthal_degree : int
        :math:`M` of the sources.
    alpha : array
        Acceptance coefficients, at least :math:`L_A + 1`.

    Returns
    -------
    OperatorLayout

    Example
    -------
    >>> bundle = dict(degree=2, acceptance_degree=1, pair_lambda=np.array([0, 1, 1]),
    ...               pair_mu=np.array([0, 0, 1]))
    >>> operator_layout(bundle, azimuthal_degree=1, alpha=np.ones(2)).starts.tolist()
    [0, 1, 4, 7]
    """
    degree = int(bundle['degree'])
    max_m = min(degree, int(azimuthal_degree))
    max_out = int(bundle['acceptance_degree'])
    jmax = max(max_m, max_out)
    coefficients = np.ascontiguousarray(np.asarray(alpha, float)[:max_out + 1])
    if coefficients.shape != (max_out + 1,) or not np.isfinite(coefficients).all():
        raise ValueError('finite acceptance coefficients must cover the detector degree')
    return OperatorLayout(degree=degree, max_m=max_m, max_out=max_out,
                          starts=harmonic_layout(degree, max_m).degree_start, alpha=coefficients,
                          pair_lambda=np.asarray(bundle['pair_lambda']),
                          pair_mu=np.asarray(bundle['pair_mu']),
                          start_norm=wigner_start_norms(jmax), jmax=jmax)


def checked_window(bundle: dict, radial_window_m: tuple[float, float]) -> tuple[float, float]:
    r"""The radial window, refused outside the grid of the table.

    The grid ends are :math:`e^{\ln r_0}` and :math:`e^{\ln r_I}`; each
    differs from the radius the table was built for by the round-off of the
    logarithm and the exponential, :math:`(2 + |\ln r|)\,\epsilon` relative
    (the error :math:`\epsilon \ln r` of :math:`\ln r` grows by the factor
    :math:`r` in :math:`e^{\ln r}`), which the window may exceed.
    The window must also start above 0: :math:`r = 0` has no :math:`\ln r`,
    and a point on an OM would give a spectrum that is not a number. The
    grid alone does not exclude it when :math:`e^{\ln r_0}` underflows to 0.

    Parameters
    ----------
    bundle : dict
        ``log_r``.
    radial_window_m : (float, float)
        m.

    Returns
    -------
    (low, high) : floats
        m.

    Example
    -------
    >>> checked_window(dict(log_r=np.log([1.0, 10.0])), (2.0, 5.0))
    (2.0, 5.0)
    """
    low, high = map(float, radial_window_m)
    log_r = np.asarray(bundle['log_r'])
    ends = np.exp(log_r[[0, -1]])
    slack = (2 + np.abs(log_r[[0, -1]])) * np.finfo(float).eps * ends
    if (not np.isfinite([low, high]).all() or not low > 0 or low < ends[0] - slack[0]
            or high > ends[1] + slack[1] or not low < high):
        raise ValueError('radial window outside cache')
    return low, high


def checked_coefficients(bundle: dict, precision: str) -> np.ndarray:
    """The coefficient pack of the table; complex64 is required for ``'float32'``.

    Parameters
    ----------
    bundle : dict
        ``coefficients``.
    precision : str

    Returns
    -------
    array

    Example
    -------
    >>> checked_coefficients(dict(coefficients=np.zeros(2, np.complex64)), 'float32').dtype
    dtype('complex64')
    """
    coefficients = np.asarray(bundle['coefficients'])
    if precision == 'float32' and coefficients.dtype != np.complex64:
        raise ValueError('float32 precision requires complex64 coefficients')
    return coefficients


# ---------------------------------------------------------------------------
# Step 2: pairs
# ---------------------------------------------------------------------------

def supported_pairs(system: PointSystem, *, log_r: np.ndarray, low: float, high: float, begin: int,
                    end: int) -> PointPairs:
    r"""The pairs of the points ``begin:end`` with every OM inside the radial window that a band sees (step 2).

    Parameters
    ----------
    system : PointSystem
    log_r : (I + 1,) array
        :math:`\ln r_i` of the grid.
    low, high : float
        Radial window, m.
    begin, end : int
        Points taken.

    Returns
    -------
    PointPairs
        Ordered by OM, then point.

    Example
    -------
    >>> system = PointSystem(points=np.zeros((1, 3)), receivers=np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 50.0]]),
    ...     looks=np.zeros((2, 3)), angular=np.ones((1, 1, 1)), times_ns=np.zeros(1),
    ...     out_scale=np.ones((1, 2)), emitting=np.ones((1, 1), bool))
    >>> pairs = supported_pairs(system, log_r=np.log([1.0, 10.0, 100.0]), low=3.0, high=30.0, begin=0, end=1)
    >>> pairs.receivers.tolist(), pairs.interval.tolist()
    ([0], [0])
    """
    return PointPairs(*_supported_pairs(points=system.points, receivers=system.receivers,
                                        emitting=system.emitting, out_scale=system.out_scale, low=low,
                                        high=high, log_r=log_r, begin=begin, end=end))


@njit(cache=True, nogil=True)
def _supported_pairs(points, receivers, emitting, out_scale, low, high, log_r, begin, end):
    """Numba loop of :func:`supported_pairs`; the fields of :class:`PointPairs`."""
    capacity = (end - begin) * len(receivers)
    point_ids = np.empty(capacity, np.int64)
    receiver_ids = np.empty(capacity, np.int64)
    radii = np.empty(capacity, np.float64)
    intervals = np.empty(capacity, np.int64)
    offsets = np.empty(capacity, np.float64)
    count = 0
    for receiver in range(len(receivers)):
        for point in range(begin, end):
            dx = receivers[receiver, 0] - points[point, 0]
            dy = receivers[receiver, 1] - points[point, 1]
            dz = receivers[receiver, 2] - points[point, 2]
            radius = np.sqrt(dx * dx + dy * dy + dz * dz)
            if radius < low or radius > high:
                continue
            active = False
            for band in range(len(emitting)):
                active |= emitting[band, point] and out_scale[band, receiver] != 0.
            if not active:
                continue
            interval, offset = radial_interval(log_r, radius)
            point_ids[count] = point
            receiver_ids[count] = receiver
            radii[count] = radius
            intervals[count] = interval
            offsets[count] = offset
            count += 1
    return point_ids[:count], receiver_ids[:count], radii[:count], intervals[:count], offsets[:count]


# ---------------------------------------------------------------------------
# Step 3: angular weights
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, parallel=True)
def angular_weights(points: np.ndarray, receivers: np.ndarray, looks: np.ndarray,
                    angular: np.ndarray, point_ids: np.ndarray, receiver_ids: np.ndarray,
                    emitting: np.ndarray, out_scale: np.ndarray, starts: np.ndarray, degree: int,
                    max_m: int, max_out: int, alpha: np.ndarray, pair_lambda: np.ndarray,
                    pair_mu: np.ndarray, start_norm: np.ndarray, jmax: int) -> np.ndarray:
    r"""Angular weights :math:`W_{\ell\kappa}` of every pair and band: the rows of the design matrix without :math:`\tau` (step 3).

    Parameters
    ----------
    points, receivers, looks : arrays
        Of :class:`PointSystem`.
    angular : (bands, N, channels) array
        :math:`S_{b,p,\ell m}`.
    point_ids, receiver_ids : (P,) int arrays
        Point and OM of the pairs.
    emitting, out_scale : arrays
        Of :class:`PointSystem`; a band dark at the point or the OM gives 0.
    starts : (L + 2,) int array
        Kept layout.
    degree, max_m, max_out : int
        :math:`L`, :math:`M`, :math:`L_A`.
    alpha : (L_A + 1,) array
        :math:`\alpha_\lambda`.
    pair_lambda, pair_mu : (K,) int arrays
        Detector pairs.
    start_norm : 2-D array
        :func:`lighthit._directional_numba.wigner_start_norms` of ``jmax``.
    jmax : int

    Returns
    -------
    (bands, P, (L + 1) K) array
        :math:`W_{\ell\kappa}` at column :math:`\ell K + \kappa`.

    Notes
    -----
    Time: 4.9 and 6.0 us per point-OM pair in the full solve of the golden
    1 TeV and 300 GeV muons (31 and 15 s, ``scripts/muon_preview/selection.txt``).

    Example
    -------
    See ``tests/test_point_ge2_blas.py``.
    """
    bands = angular.shape[0]
    pairs = len(pair_lambda)
    width = 2 * max_out + 1
    weights = np.zeros((bands, len(point_ids), (degree + 1) * pairs), np.float64)
    tasks = max(1, min(len(point_ids), WEIGHT_TASKS))
    for task in prange(tasks):
        # scratch of one task
        wigner = np.empty((degree + 1, width, max_m + 1), np.float64)
        detector = np.empty((max_out + 1) * (max_out + 1), np.float64)
        rotation_rows = np.empty((width, 2 * max_m + 1), np.float64)
        rotated = np.empty((bands, width), np.float64)
        cosines = np.empty(max_m + 1, np.float64)
        sines = np.empty(max_m + 1, np.float64)
        active_bands = np.empty(bands, np.bool_)
        for index in range(task * len(point_ids) // tasks, (task + 1) * len(point_ids) // tasks):
            point = point_ids[index]
            receiver = receiver_ids[index]
            for band in range(bands):
                active_bands[band] = emitting[band, point] and out_scale[band, receiver] != 0.
            # geometry of r, the OM axis a in the frame of r, its harmonics Y(a)
            dx = receivers[receiver, 0] - points[point, 0]
            dy = receivers[receiver, 1] - points[point, 1]
            dz = receivers[receiver, 2] - points[point, 2]
            radius, cosine, sine, cos_phi, sin_phi = pair_geometry(dx, dy, dz)
            phi = np.arctan2(dy, dx)
            for n in range(max_m + 1):
                cosines[n] = np.cos(n * phi)
                sines[n] = np.sin(n * phi)
            axis_1, axis_2, axis_3 = axis_in_pair_frame(lx=looks[receiver, 0], ly=looks[receiver, 1],
                                                        lz=looks[receiver, 2], cosine=cosine, sine=sine,
                                                        cp=cos_phi, sp=sin_phi)
            real_harmonics_full_into(x=axis_1, y=axis_2, z=axis_3, degree=max_out, out=detector)
            wigner_d_into(degree=degree, max_out=max_out, max_in=max_m, cosine=cosine,
                          start_norm=start_norm, jmax=jmax, out=wigner)
            for ell in range(degree + 1):
                # S'_{l nu} = sum_m E^l_{nu m} S_{l m}, |nu| <= min(l, L_A)
                real_rotation_rows_into(erow=rotation_rows, wigner=wigner, ell=ell, max_out=max_out,
                                        max_m=max_m, cosines=cosines, sines=sines)
                top_nu = min(ell, max_out)
                keep = min(ell, max_m)
                centre = starts[ell] + min(ell, max_m)
                for band in range(bands):
                    if not active_bands[band]:
                        continue
                    for a in range(width):
                        rotated[band, a] = 0.0
                for a in range(max_out - top_nu, max_out + top_nu + 1):
                    for b in range(max_m - keep, max_m + keep + 1):
                        factor = rotation_rows[a, b]
                        if factor == 0.0:
                            continue
                        column = centre + (b - max_m)
                        for band in range(bands):
                            if not active_bands[band]:
                                continue
                            rotated[band, a] += factor * angular[band, point, column]
                # W_{l kappa} = alpha_lambda (Y_{lambda mu} S'_{l mu} + Y_{lambda,-mu} S'_{l,-mu})
                for band in range(bands):
                    if not active_bands[band]:
                        continue
                    for p in range(pairs):
                        out_degree = pair_lambda[p]
                        mu = pair_mu[p]
                        if mu > top_nu:
                            continue
                        detector_centre = out_degree * out_degree + out_degree
                        positive = alpha[out_degree] * detector[detector_centre + mu]
                        negative = alpha[out_degree] * detector[detector_centre - mu] if mu else 0.0
                        weights[band, index, ell * pairs + p] = (positive * rotated[band, max_out + mu]
                                                                 + negative * rotated[band, max_out - mu])
    return weights


# ---------------------------------------------------------------------------
# Steps 4-5: matrix product, scale and phase
# ---------------------------------------------------------------------------

def coefficient_matrix(coefficients: np.ndarray, band: int, interval: int,
                       local_cache: OrderedDict) -> np.ndarray:
    r"""The coefficients of one band and interval as a real matrix, rows :math:`(\ell\kappa q)`, columns :math:`(\omega, \text{re/im})` interleaved (step 4).

    A pack that is read-only through all its bases cannot change, so its
    matrices are kept between calls (least recently used first out, up to
    ``MATRIX_CACHE_BYTES``); the matrices of a writable pack are kept only
    in ``local_cache`` of one call. The cache key holds the address, shape,
    strides and type of the pack, and the entry the pack itself, so a reused
    address cannot return a stale matrix.

    Parameters
    ----------
    coefficients : (bands, intervals, L + 1, K, 4, W) complex array
    band, interval : int
    local_cache : OrderedDict
        Cache of one call.

    Returns
    -------
    (((L + 1) K 4), 2 W) array

    Example
    -------
    >>> pack = np.array([1 + 2j, 3 + 4j]).reshape(1, 1, 1, 1, 1, 2)
    >>> coefficient_matrix(coefficients=pack, band=0, interval=0, local_cache=OrderedDict()).tolist()
    [[1.0, 2.0, 3.0, 4.0]]
    """
    global _matrix_cache_bytes
    persistent = is_immutable(coefficients)
    key = (coefficients.__array_interface__['data'][0], coefficients.shape, coefficients.strides,
           coefficients.dtype.str, int(band), int(interval))
    cache = _matrix_cache if persistent else local_cache
    if key in cache:
        item = cache.pop(key)
        cache[key] = item
        return item[1]
    slab = coefficients[band, interval]
    matrix = np.empty((np.prod(slab.shape[:-1]), 2 * slab.shape[-1]), np.float64)
    flat = slab.reshape(-1, slab.shape[-1])
    matrix[:, 0::2] = flat.real
    matrix[:, 1::2] = flat.imag
    cache[key] = (coefficients, matrix)
    if persistent:
        _matrix_cache_bytes += matrix.nbytes
        while _matrix_cache_bytes > MATRIX_CACHE_BYTES and cache:
            _, (_, removed) = cache.popitem(last=False)
            _matrix_cache_bytes -= removed.nbytes
    else:
        while sum(item[1].nbytes for item in cache.values()) > MATRIX_CACHE_BYTES:
            cache.popitem(last=False)
    return matrix


def is_immutable(array: np.ndarray) -> bool:
    """True when the array and all its bases are read-only.

    A read-only view of a writable base can still change through that base.

    Parameters
    ----------
    array : ndarray

    Returns
    -------
    bool

    Example
    -------
    >>> base = np.zeros(2)
    >>> view = base.view()
    >>> view.flags.writeable = False
    >>> is_immutable(view)
    False
    """
    current = array
    while isinstance(current, np.ndarray):
        if current.flags.writeable:
            return False
        current = current.base
    return True


def contract_pairs(result: np.ndarray, *, pairs: PointPairs, system: PointSystem,
                   layout: OperatorLayout, bundle: dict, coefficients: np.ndarray, block_size: int,
                   precision: str, local_cache: OrderedDict) -> None:
    """Add the spectrum of the pairs to ``result``: weights, products per (band, interval), scale and phase (steps 3-5).

    Parameters
    ----------
    result : (R, W) complex array
        Spectrum per OM of ``system``, added to.
    pairs : PointPairs
    system : PointSystem
    layout : OperatorLayout
    bundle : dict
        ``absorption``, ``speed``, ``omega``, ``phase``.
    coefficients : array
        The pack.
    block_size : int
        Pairs per product.
    precision : str
        ``'float64'`` or ``'float32'``.
    local_cache : OrderedDict
        Matrices of writable packs in this call.

    Returns
    -------
    None

    Example
    -------
    See ``tests/test_point_ge2_blas.py``.
    """
    single = precision == 'float32'
    order = np.argsort(pairs.interval, kind='stable')
    boundaries = np.r_[0, np.flatnonzero(np.diff(pairs.interval[order])) + 1, len(order)]
    for low, high in zip(boundaries[:-1], boundaries[1:]):
        interval = int(pairs.interval[order[low]])
        for row in range(int(low), int(high), block_size):
            take = order[row:min(row + block_size, int(high))]
            block_points = np.ascontiguousarray(pairs.points[take])
            block_receivers = np.ascontiguousarray(pairs.receivers[take])
            block_radius = np.ascontiguousarray(pairs.radius_m[take])
            tau = pairs.offset[take]
            powers = np.column_stack((tau * tau * tau, tau * tau, tau, np.ones(len(tau))))
            # 3. W of every pair and band
            weights = angular_weights(points=system.points, receivers=system.receivers,
                                      looks=system.looks, angular=system.angular, point_ids=block_points,
                                      receiver_ids=block_receivers, emitting=system.emitting,
                                      out_scale=system.out_scale, starts=layout.starts,
                                      degree=layout.degree, max_m=layout.max_m, max_out=layout.max_out,
                                      alpha=layout.alpha, pair_lambda=layout.pair_lambda,
                                      pair_mu=layout.pair_mu, start_norm=layout.start_norm,
                                      jmax=layout.jmax)
            for band in range(len(weights)):
                if not np.any(weights[band]):
                    continue
                # 4. design row W tau^(3-q) times the coefficient matrix
                design = (weights[band, :, :, None] * powers[:, None, :]).reshape(len(take), -1)
                if single:
                    matrix = coefficients[band, interval].view(np.float32).reshape(design.shape[1], -1)
                    product = (design.astype(np.float32) @ matrix).astype(np.float64)
                else:
                    matrix = coefficient_matrix(coefficients=coefficients, band=band, interval=interval,
                                                local_cache=local_cache)
                    product = design @ matrix
                # 5. scale and phase, into the OMs
                accumulate_pairs(result=result, values=product, point_ids=block_points,
                                 receiver_ids=block_receivers, radius=block_radius,
                                 times=system.times_ns, out_scale=system.out_scale,
                                 absorption=bundle['absorption'], velocity=bundle['speed'],
                                 omega=bundle['omega'], flight=bundle['phase'] == 'flight', band=band)


@njit(cache=True, nogil=True)
def accumulate_pairs(result: np.ndarray, values: np.ndarray, point_ids: np.ndarray,
                     receiver_ids: np.ndarray, radius: np.ndarray, times: np.ndarray,
                     out_scale: np.ndarray, absorption: np.ndarray, velocity: np.ndarray,
                     omega: np.ndarray, flight: bool, band: int) -> None:
    r"""Add :math:`s_{bj} e^{-\mu_a r}/(4\pi r^2)\, e^{i\omega(t_p + r/v)}` times the product row of every pair to its OM (step 5).

    Parameters
    ----------
    result : (R, W) complex array
        Added to.
    values : (P, 2 W) array
        Product rows, real and imaginary parts interleaved.
    point_ids, receiver_ids : (P,) int arrays
        Point and OM of the pairs.
    radius : (P,) array
        :math:`r`, m.
    times : (N,) array
        :math:`t_p - t_0`, ns.
    out_scale : (bands, R) array
        :math:`s_{bj}`.
    absorption, velocity : (bands,) arrays
        :math:`\mu_a` (1/m), :math:`v` (m/ns).
    omega : (W,) array
        rad/ns.
    flight : bool
        The table has the flight phase :math:`e^{-i\omega r/v}` removed.
    band : int

    Returns
    -------
    None

    Notes
    -----
    Time: 386 and 368 ns per pair and band in the full solve of the golden
    1 TeV and 300 GeV muons (21 and 10 s, ``scripts/muon_preview/selection.txt``).

    Example
    -------
    >>> result = np.zeros((1, 1), complex)
    >>> accumulate_pairs(result=result, values=np.array([[4 * np.pi, 0.0]]), point_ids=np.array([0]),
    ...     receiver_ids=np.array([0]), radius=np.array([1.0]), times=np.zeros(1),
    ...     out_scale=np.ones((1, 1)), absorption=np.zeros(1), velocity=np.ones(1),
    ...     omega=np.zeros(1), flight=True, band=0)
    >>> result.round(12).tolist()
    [[(1+0j)]]
    """
    for row in range(len(point_ids)):
        receiver = receiver_ids[row]
        scale = (out_scale[band, receiver] * np.exp(-absorption[band] * radius[row])
                 / (4 * np.pi * radius[row] * radius[row]))
        for w in range(len(omega)):
            if flight:
                angle = omega[w] * (times[point_ids[row]] + radius[row] / velocity[band])
            else:
                angle = omega[w] * times[point_ids[row]]
            response = values[row, 2 * w] + 1j * values[row, 2 * w + 1]
            phase = scale * (np.cos(angle) + 1j * np.sin(angle))
            result[receiver, w] += response * phase
