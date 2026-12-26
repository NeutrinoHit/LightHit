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
=========================================  ==================================================  =====
symbol                                     name in the code                                    unit
=========================================  ==================================================  =====
:math:`\mathbf x_p,\ t_p`                  point position, emission time                       m, ns
                                           (``points_m``, ``times_ns``)
:math:`S_{b,p,\ell m}`                     real angular coefficients of point                  1
                                           :math:`p` in band :math:`b`,
                                           :math:`\ell \le L`, :math:`|m| \le M`
                                           (``angular``, the kept layout below)
:math:`\mathbf r_j,\ \hat n_j`             OM position and axis (``receivers``,                m, 1
                                           ``looks``)
:math:`\mathbf r,\ r`                      :math:`\mathbf r_j - \mathbf x_p` in                m
                                           the frame of the table, its length
:math:`\theta,\ \varphi`                   polar angles of :math:`\hat r`                      rad
:math:`E^\ell_{\nu m}`                     real rotation rows                                  1
                                           (:func:`lighthit.rotation.rotation_rows_explicit`)
:math:`Y_{\lambda\mu}(\hat a)`             real harmonics of the OM axis in                    1
                                           the frame of :math:`\hat r`
                                           (``axis_harmonics``)
:math:`\alpha_\lambda`                     Legendre coefficients of the                        1
                                           acceptance, :math:`\lambda \le L_A`
:math:`(\lambda, \mu)`                     detector pair, :math:`0 \le \mu                     1
                                           \le \lambda` (``pair_lambda``,
                                           ``pair_mu``)
:math:`i,\ \tau`                           interval of the radial grid and                     1
                                           :math:`\tau = \ln r - \ln r_i`
                                           (``interval``, ``tau``)
:math:`c^{(q)}_{b i \ell \kappa}(\omega)`  cubic coefficient of                                1
                                           :math:`\tau^{3-q}`, pair
                                           :math:`\kappa` (``coefficients``)
:math:`s_{bj}`                             OM factor of band :math:`b`                         m\ :sup:`2`
                                           (``out_scale``)
:math:`\mu_{a,b},\ v_b`                    absorption, light speed                             1/m, m/ns
:math:`\omega`                             frequencies (``omega``)                             rad/ns
:math:`t_0`                                earliest emission time of a source                  ns
                                           (``t0_ns``)
=========================================  ==================================================  =====

The *kept layout* of ``angular`` is the list of the channels
:math:`(\ell, m)` with :math:`0 \le \ell \le L` and
:math:`|m| \le \min(\ell, M)`, ordered by :math:`\ell` and then by :math:`m`
from :math:`-\min(\ell, M)` to :math:`\min(\ell, M)`; the channels of degree
:math:`\ell` start at ``starts[ell]``
(:func:`lighthit.axial_fast.harmonic_layout`). The channel
:math:`(\ell, m)` therefore sits at ``starts[ell] + min(ell, M) + m``.
``start_norm`` holds the normalisation of the starting values of the
recurrence of the Wigner :math:`d` matrices up to degree ``jmax``
:math:`= \max(M, L_A)`
(:func:`lighthit._directional_numba.wigner_start_norms`).

The table of order :math:`\ge 2` is the dict ``bundle`` of the route
(:func:`lighthit.muon.point_ge2.apply_point_spectral` takes the same dict):
``degree`` (:math:`L`), ``acceptance_degree`` (:math:`L_A`), ``omega``
(rad/ns), ``log_r`` (:math:`\ln r_i` of the grid), ``pair_lambda`` and
``pair_mu`` (the detector pairs), ``coefficients`` (band, interval, degree,
pair, 4, frequency) complex, ``absorption`` (1/m), ``speed`` (m/ns) and
``phase`` (``'flight'`` when the table has :math:`e^{-i\omega r/v}` removed,
otherwise absolute).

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

1. **Frame** (:func:`system_in_table_frame`): points, OMs and axes are
   rotated into the frame of the table (``frame``) about its centre; the
   clock is shifted by :math:`t_0`.
2. **Pairs** (:func:`supported_pairs`): every (point, OM) pair inside the
   radial window with :math:`r`, :math:`i` and :math:`\tau`
   (:func:`lighthit._directional_numba.radial_interval`).
3. **Angular weights** (:func:`angular_weights`): per pair and band,
   :math:`W_{\ell\kappa}` from the geometry
   (:func:`lighthit._directional_numba.pair_geometry`,
   :func:`~lighthit._directional_numba.axis_in_pair_frame`), the harmonics
   (:func:`~lighthit._directional_numba.real_harmonics_full_into`) and the
   rotation rows (:func:`~lighthit._directional_numba.wigner_d_into`,
   :func:`~lighthit._directional_numba.real_rotation_rows_into`). The three
   sub-steps are the jitted helpers :func:`pair_axis_harmonics`,
   :func:`rotate_coefficients` and :func:`add_degree_weights`.
4. **Matrix product** (:func:`contract_pairs`): the pairs are sorted by
   their interval :math:`i` and taken in blocks of ``block_size`` rows. The
   design matrix of a block and band has the row
   :math:`D_{(\ell\kappa q)} = W_{\ell\kappa}\,\tau^{3-q}`; the coefficient
   matrix (:func:`coefficient_matrix`) has the rows :math:`(\ell\kappa q)`
   and the columns :math:`(\omega, \text{re/im})`. :math:`D C` is
   :math:`\sum_{\ell\kappa q} W\,c^{(q)}\tau^{3-q}` for every frequency
   (:func:`product_with_coefficients`).
   The scalar operator sums the cubic by Horner's rule; this is the
   reassociation, of relative size :math:`10^{-16}` per term.
5. **Scale and phase** (:func:`accumulate_pairs`): each row times
   :math:`s_{bj} e^{-\mu_{a,b} r}/(4\pi r^2)\,e^{i\omega(t_p - t_0 +
   r/v_b)}`, added to its OM; at the end the factor
   :math:`e^{i\omega t_0}` (:func:`restore_clock`).

:func:`apply_point_spectral_blas_multi` does the same for several sources
with their own frames and clocks in one pass, so that one product covers
the pairs of all sources in an interval: each source goes through step 1
and 2 alone (:func:`frame_sources`), the sources are stacked into one
system (:func:`stack_sources`), and steps 3-5 run once on the stack.

Limits and special points. A source with no point, no target OM or no
band seen by any OM contributes zero. At :math:`\mu = 0` the pair has one
term in :math:`W`. The radial window has to lie inside the grid of the
table (:func:`checked_window`), so that :math:`r > 0` and :math:`\tau`
stays inside its interval; pairs at the window edges are kept.

Memory: the coefficient matrices of read-only packs are kept between calls
up to ``MATRIX_CACHE_BYTES``; a block holds
``8*block_size*((bands+4)*(degree+1)*pairs + 2*frequencies)`` bytes; no array
of shape (all points, all OMs, all frequencies) is formed. The thread count
of BLAS is set by the caller's environment. Documentation:
``docs/muon-route.md`` (secondaries, order :math:`\ge 2`).
"""
from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numba import get_num_threads
from .._jit import njit, prange

from .._directional_numba import (axis_in_pair_frame, pair_geometry, radial_interval,
                                  real_harmonics_full_into, real_rotation_rows_into,
                                  wigner_d_into, wigner_start_norms)
from ..axial_fast import harmonic_layout
from ..axial_source import AxisFrame

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

#: Bytes of coefficient matrices of read-only packs kept between calls (and,
#: per call, of writable packs). One (band, interval) matrix has
#: :math:`8 \cdot 4 (L+1) K \cdot 2 W` bytes (:math:`K` detector pairs,
#: :math:`W` frequencies), a small part of this bound for the pack of the
#: bundle. A setting of memory: it changes the speed only, never the result.
MATRIX_CACHE_BYTES = 64 * 2 ** 20
#: Most points of one source taken together by :func:`apply_point_spectral_blas`
#: (with ``pair_budget_bytes``). The chunk fixes which pairs share a product
#: and so the order of the floating-point additions; it is kept at this value
#: so that the outputs of the route stay bit for bit the same.
MAX_POINT_CHUNK = 8192
#: Bytes of the pair inventory counted per (point, OM) pair by
#: :func:`apply_point_spectral_blas`: five 8-byte arrays (point, OM,
#: :math:`r`, :math:`i`, :math:`\tau`) are 40 bytes, rounded up to the next
#: power of two (64). Counting 40 would change the chunks of points and so
#: the order of the additions, and the outputs of the route.
PAIR_BYTES = 2 ** int(np.ceil(np.log2(5 * 8)))
#: Parallel tasks of :func:`angular_weights` at most; pairs are independent,
#: so the value changes the speed only.
WEIGHT_TASKS = 64


@dataclass(frozen=True)
class PointOperatorSettings:
    """Defaults of the controls of the two entry functions.

    Attributes
    ----------
    azimuthal_degree : int
        :math:`M` of the angular coefficients: 4, the default of
        :attr:`lighthit.transport.KernelConfig.azimuthal_degree`.
    radial_window_m : (float, float)
        Pairs with :math:`r` outside are skipped: (3 m, 300 m), the default
        of :attr:`lighthit.transport.KernelConfig.radial_range_m`, the grid
        on which the table is built; the window may not leave that grid.
    block_size : int
        Pairs per matrix product. A larger block gives BLAS larger matrices
        and uses more memory (the formula of the module docstring); the
        block does not change the result beyond the order of the additions.
    pair_budget_bytes : int
        Memory of the pair inventory of one chunk of points, at least
        :data:`PAIR_BYTES`; ``None`` for the entry function that has no chunks.
    precision : str
        ``'float64'``, or ``'float32'`` for complex64 coefficients.
    """
    azimuthal_degree: int
    radial_window_m: tuple[float, float]
    block_size: int
    pair_budget_bytes: int | None
    precision: str


#: Defaults of :func:`apply_point_spectral_blas`: the scalar operator's
#: neighbour, small blocks, double precision.
SINGLE_SOURCE = PointOperatorSettings(azimuthal_degree=4, radial_window_m=(3., 300.), block_size=128,
                                      pair_budget_bytes=32 * 2 ** 20, precision='float64')
#: Defaults of :func:`apply_point_spectral_blas_multi`: the batched route
#: (:mod:`lighthit.muon.joint_muon`), large blocks, single-precision products
#: on a complex64 pack.
MULTI_SOURCE = PointOperatorSettings(azimuthal_degree=4, radial_window_m=(3., 300.), block_size=2048,
                                     pair_budget_bytes=None, precision='float32')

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
    tau : (P,) array
        :math:`\tau = \ln r - \ln r_i`.
    """
    points: np.ndarray
    receivers: np.ndarray
    radius_m: np.ndarray
    interval: np.ndarray
    tau: np.ndarray

    def __len__(self):
        return len(self.points)

    @classmethod
    def concatenate(cls, parts: list[PointPairs]) -> PointPairs:
        """One inventory from several, in their order.

        Example
        -------
        >>> one = PointPairs(points=np.array([0]), receivers=np.array([1]), radius_m=np.array([5.0]),
        ...                  interval=np.array([0]), tau=np.array([0.5]))
        >>> PointPairs.concatenate([one, one]).points.tolist()
        [0, 0]
        """
        return cls(*(np.concatenate([getattr(part, name) for part in parts])
                     for name in ('points', 'receivers', 'radius_m', 'interval', 'tau')))


@dataclass(frozen=True)
class PointSystem:
    r"""Points and OMs in the frame of the table (step 1).

    Attributes
    ----------
    points : (N, 3) array
        Point positions, m.
    receivers : (R, 3) array
        OM positions, m.
    looks : (R, 3) array
        OM axes.
    angular : (bands, N, channels) array
        :math:`S_{b,p,\ell m}`.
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
class FramedSystem:
    """A :class:`PointSystem` with the clock shift that was removed from it.

    Attributes
    ----------
    system : PointSystem
    t0_ns : float
        :math:`t_0`, ns; ``system.times_ns`` is :math:`t_p - t_0`.
    """
    system: PointSystem
    t0_ns: float


@dataclass(frozen=True)
class OperatorLayout:
    r"""Degrees and index tables of the operator.

    Attributes
    ----------
    degree : int
        :math:`L`.
    max_m : int
        :math:`M = \min(L, \text{azimuthal degree})`.
    max_out : int
        :math:`L_A`.
    starts : (L + 2,) int array
        First channel of every degree in the kept layout (module docstring).
    alpha : (L_A + 1,) array
        :math:`\alpha_\lambda`.
    pair_lambda, pair_mu : (K,) int arrays
        Detector pairs.
    start_norm : 2-D array
        Normalisation of the starting values of the Wigner :math:`d`
        recurrence up to ``jmax``
        (:func:`lighthit._directional_numba.wigner_start_norms`).
    jmax : int
        :math:`\max(M, L_A)`.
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


class PointSource(NamedTuple):
    """One source of :func:`apply_point_spectral_blas_multi` (a plain tuple of these five also works).

    Attributes
    ----------
    frame : AxisFrame
        Frame of the table for this source.
    points_m : (N, 3) array
        Point positions, m.
    angular : (bands, N, channels) array
        :math:`S_{b,p,\\ell m}` in the kept layout.
    times_ns : (N,) array
        Emission times, ns.
    targets : (T,) int array
        Rows of ``receivers_m``, ``looks`` and columns of ``out_scale`` that
        the source reaches.
    """
    frame: AxisFrame
    points_m: np.ndarray
    angular: np.ndarray
    times_ns: np.ndarray
    targets: np.ndarray


@dataclass(frozen=True)
class CheckedPointInputs:
    r"""The inputs of :func:`apply_point_spectral_blas`, converted and checked.

    Attributes
    ----------
    points_m : (N, 3) array
        m.
    angular : (bands, N, channels) array
        :math:`S_{b,p,\ell m}`, real.
    times_ns : (N,) array
        :math:`t_p`, ns.
    receivers_m, looks : (R, 3) arrays
        OM positions (m) and axes.
    out_scale : (bands, R) array
        :math:`s_{bj}`.
    """
    points_m: np.ndarray
    angular: np.ndarray
    times_ns: np.ndarray
    receivers_m: np.ndarray
    looks: np.ndarray
    out_scale: np.ndarray


@dataclass(frozen=True)
class FramedSource:
    """One source of the multi call, in its frame, with the OMs it reaches.

    Attributes
    ----------
    framed : FramedSystem
        Points and the OMs of ``targets`` in the frame of the table.
    targets : (T,) int array
        Rows of the OMs of the call that the source reaches.
    source_index : int
        Position of the source in the list of the call.
    """
    framed: FramedSystem
    targets: np.ndarray
    source_index: int


@dataclass(frozen=True)
class StackedSources:
    """The sources of the multi call as one system, steps 1-2 done.

    Attributes
    ----------
    system : PointSystem
        Points and OM rows of all sources one after the other; the OM row
        of a source is one row per target OM.
    pairs : PointPairs
        Pairs of all sources, with the indices of ``system``.
    row_target : (rows,) int array
        OM of the call that each OM row belongs to.
    row_t0_ns : (rows,) array
        :math:`t_0` of the source of the row, ns.
    row_source : (rows,) int array
        Source of the row.
    """
    system: PointSystem
    pairs: PointPairs
    row_target: np.ndarray
    row_t0_ns: np.ndarray
    row_source: np.ndarray


@dataclass(frozen=True)
class PairBlock:
    r"""Rows of one matrix product: pairs of one interval, at most ``block_size`` of them.

    Attributes
    ----------
    points, receivers : (P,) int arrays
        Point and OM of each pair.
    radius_m : (P,) array
        :math:`r`, m.
    interval : int
        :math:`i`, the same for the whole block.
    powers : (P, 4) array
        The row :math:`(\tau^3, \tau^2, \tau, 1)` of each pair, the column
        :math:`q` being :math:`\tau^{3-q}`.
    """
    points: np.ndarray
    receivers: np.ndarray
    radius_m: np.ndarray
    interval: int
    powers: np.ndarray


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def apply_point_spectral_blas(bundle: dict, frame: AxisFrame, points_m: np.ndarray,
                              angular: np.ndarray, times_ns: np.ndarray, receivers_m: np.ndarray,
                              looks: np.ndarray, alpha: np.ndarray, out_scale: np.ndarray, *,
                              azimuthal_degree: int = SINGLE_SOURCE.azimuthal_degree,
                              radial_window_m: tuple[float, float] = SINGLE_SOURCE.radial_window_m,
                              block_size: int = SINGLE_SOURCE.block_size,
                              pair_budget_bytes: int = SINGLE_SOURCE.pair_budget_bytes,
                              precision: str = SINGLE_SOURCE.precision) -> np.ndarray:
    r"""Order >=2 spectrum of point sources at OMs: the point operator by matrix products.

    .. math::
        G_j(\omega) = e^{i\omega t_0} \sum_{p,b} s_{bj}\,
        \frac{e^{-\mu_{a,b} r}}{4\pi r^2}\, e^{i\omega (t_p - t_0 + r/v_b)}
        \sum_{\ell,\kappa} W_{b p j,\ell\kappa}
        \sum_{q=0}^{3} c^{(q)}_{b i\ell\kappa}(\omega)\,\tau^{3-q},

    with :math:`r/v_b` present only for tables of the flight phase (the
    module docstring defines every symbol).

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
        :math:`M` of ``angular``; see :class:`PointOperatorSettings`.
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
    The defaults are :data:`SINGLE_SOURCE`. A point dark in every band, a
    pair outside the radial window and an OM with ``out_scale = 0`` give
    zero; no points give zeros.

    Example
    -------
    An isotropic point (:math:`S_{00} = \sqrt{4\pi}`) seen by an isotropic
    OM (:math:`\alpha_0 = \sqrt{4\pi}`) at :math:`r = 2` m, the table with the
    coefficient 1 of :math:`\tau^0`, no absorption, :math:`s = 1`,
    :math:`\omega = 0`: :math:`W = \alpha_0 Y_{00} S_{00} = \sqrt{4\pi}` and
    :math:`G = \sqrt{4\pi}/(4\pi \cdot 2^2) = 0.0705...`.

    >>> from lighthit.axial_source import AxisFrame
    >>> coefficients = np.zeros((1, 1, 1, 1, 4, 1), complex)
    >>> coefficients[..., 3, :] = 1.0
    >>> bundle = dict(degree=0, acceptance_degree=0, omega=np.zeros(1), log_r=np.log([1.0, 10.0]),
    ...               pair_lambda=np.array([0]), pair_mu=np.array([0]), coefficients=coefficients,
    ...               absorption=np.zeros(1), speed=np.array([0.2]), phase='absolute')
    >>> frame = AxisFrame(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]),
    ...                   np.array([0.0, 1.0, 0.0]))
    >>> root = np.sqrt(4 * np.pi)
    >>> spectrum = apply_point_spectral_blas(
    ...     bundle, frame, np.zeros((1, 3)), np.full((1, 1, 1), root), np.array([7.0]),
    ...     np.array([[2.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]), np.array([root]),
    ...     np.ones((1, 1)), azimuthal_degree=0, radial_window_m=(1.5, 5.0))
    >>> spectrum.shape, round(float(spectrum[0, 0].real), 4)
    ((1, 1), 0.0705)
    """
    inputs = checked_point_inputs(bundle, points_m=points_m, angular=angular, times_ns=times_ns,
                                  receivers_m=receivers_m, looks=looks, out_scale=out_scale,
                                  azimuthal_degree=azimuthal_degree, block_size=block_size,
                                  pair_budget_bytes=pair_budget_bytes, precision=precision)
    frequencies = len(bundle['omega'])
    if not len(inputs.points_m):
        return np.zeros((frequencies, len(inputs.receivers_m)), complex)
    window = checked_window(bundle, radial_window_m)
    layout = operator_layout(bundle, azimuthal_degree=azimuthal_degree, alpha=alpha)
    coefficients = checked_coefficients(bundle, precision)

    # 1. frame of the table, clock from the earliest point
    framed = system_in_table_frame(frame, points_m=inputs.points_m, angular=inputs.angular,
                                   times_ns=inputs.times_ns, receivers_m=inputs.receivers_m,
                                   looks=inputs.looks, out_scale=inputs.out_scale)
    result = np.zeros((len(inputs.receivers_m), frequencies), complex)
    local_cache = OrderedDict()

    # 2-5. pairs of one chunk of points; all OMs share the matrices of the chunk
    chunk = points_per_chunk(n_receivers=len(inputs.receivers_m), pair_budget_bytes=pair_budget_bytes)
    for begin in range(0, len(inputs.points_m), chunk):
        end = min(begin + chunk, len(inputs.points_m))
        pairs = supported_pairs(framed.system, log_r=np.asarray(bundle['log_r']), low=window[0],
                                high=window[1], begin=begin, end=end)
        if not len(pairs):
            continue
        contract_pairs(result, pairs=pairs, system=framed.system, layout=layout, bundle=bundle,
                       coefficients=coefficients, block_size=block_size, precision=precision,
                       local_cache=local_cache)
    return restore_clock(result.T, omega=np.asarray(bundle['omega']), t0_ns=framed.t0_ns)


def apply_point_spectral_blas_multi(bundle: dict, items: list[PointSource], receivers_m: np.ndarray,
                                    looks: np.ndarray, alpha: np.ndarray, out_scale: np.ndarray, *,
                                    azimuthal_degree: int = MULTI_SOURCE.azimuthal_degree,
                                    radial_window_m: tuple[float, float] = MULTI_SOURCE.radial_window_m,
                                    block_size: int = MULTI_SOURCE.block_size,
                                    precision: str = MULTI_SOURCE.precision,
                                    per_item: bool = False) -> np.ndarray:
    r"""Sum of :func:`apply_point_spectral_blas` over several sources in one pass.

    Each source keeps its own frame, clock and pairs; the pairs of all
    sources are sorted by radial interval together, so one product of a
    (band, interval) covers many sources. The result equals the sum of the
    single calls up to the order of the additions (and single precision when
    asked).

    Parameters
    ----------
    bundle : dict
        As :func:`apply_point_spectral_blas`.
    items : list of :class:`PointSource`
        ``(frame, points_m, angular, times_ns, targets)`` per source (plain
        tuples work); ``targets`` index the rows of ``receivers_m``,
        ``looks`` and the columns of ``out_scale`` that the source reaches.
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
    The defaults are :data:`MULTI_SOURCE`: larger blocks and single
    precision than the single call, for the batches of the muon route. A
    source with no point or no target is skipped.

    Example
    -------
    The isotropic case of :func:`apply_point_spectral_blas` with two
    identical sources, each reaching the one OM: the spectrum doubles,
    :math:`2 \sqrt{4\pi}/(4\pi \cdot 2^2) = 0.141...`.

    >>> from lighthit.axial_source import AxisFrame
    >>> coefficients = np.zeros((1, 1, 1, 1, 4, 1), np.complex64)
    >>> coefficients[..., 3, :] = 1.0
    >>> bundle = dict(degree=0, acceptance_degree=0, omega=np.zeros(1), log_r=np.log([1.0, 10.0]),
    ...               pair_lambda=np.array([0]), pair_mu=np.array([0]), coefficients=coefficients,
    ...               absorption=np.zeros(1), speed=np.array([0.2]), phase='absolute')
    >>> frame = AxisFrame(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]),
    ...                   np.array([0.0, 1.0, 0.0]))
    >>> root = np.sqrt(4 * np.pi)
    >>> source = PointSource(frame, np.zeros((1, 3)), np.full((1, 1, 1), root), np.array([7.0]),
    ...                      np.array([0]))
    >>> spectrum = apply_point_spectral_blas_multi(
    ...     bundle, [source, source], np.array([[2.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]),
    ...     np.array([root]), np.ones((1, 1)), azimuthal_degree=0, radial_window_m=(1.5, 5.0))
    >>> spectrum.shape, round(float(spectrum[0, 0].real), 3)
    ((1, 1), 0.141)
    """
    check_precision(precision)
    receivers_all = np.atleast_2d(np.asarray(receivers_m, float))
    looks_all = np.atleast_2d(np.asarray(looks, float))
    scale_all = np.ascontiguousarray(out_scale, dtype=float)
    layout = operator_layout(bundle, azimuthal_degree=azimuthal_degree, alpha=alpha)
    omega = np.asarray(bundle['omega'])
    window = checked_window(bundle, radial_window_m)
    coefficients = checked_coefficients(bundle, precision)
    spectrum = (np.zeros((len(items), len(omega), len(receivers_all)), complex) if per_item
                else np.zeros((len(omega), len(receivers_all)), complex))

    # 1-2. every source in its own frame and clock, with its pairs, stacked
    framed = frame_sources(items, bundle=bundle, layout=layout, receivers_m=receivers_all,
                           looks=looks_all, out_scale=scale_all)
    stacked = stack_sources(framed, log_r=np.asarray(bundle['log_r']), window=window)
    if not len(stacked.pairs):
        return spectrum

    # 3-5. one pass over the intervals for the pairs of all sources
    result = np.zeros((len(stacked.system.receivers), len(omega)), complex)
    contract_pairs(result, pairs=stacked.pairs, system=stacked.system, layout=layout, bundle=bundle,
                   coefficients=coefficients, block_size=block_size, precision=precision,
                   local_cache=OrderedDict())
    result *= np.exp(1j * omega[None, :] * stacked.row_t0_ns[:, None])
    return add_rows_to_receivers(spectrum, result, stacked=stacked, per_item=per_item)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def check_precision(precision: str) -> None:
    """Refuse a precision other than ``'float64'`` and ``'float32'``.

    Example
    -------
    >>> check_precision('float16')
    Traceback (most recent call last):
    ...
    ValueError: precision must be 'float64' or 'float32'
    """
    if precision not in ('float64', 'float32'):
        raise ValueError("precision must be 'float64' or 'float32'")


def check_count(value: int, name: str, minimum: int) -> None:
    """Refuse a control that is not an integer (a bool is not one) of at least ``minimum``.

    Example
    -------
    >>> check_count(128, 'block_size', 1)
    >>> check_count(0, 'block_size', 1)
    Traceback (most recent call last):
    ...
    ValueError: block_size must be an integer >= 1
    """
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < minimum):
        raise ValueError(f'{name} must be an integer >= {minimum}')


def checked_point_inputs(bundle: dict, *, points_m: np.ndarray, angular: np.ndarray,
                         times_ns: np.ndarray, receivers_m: np.ndarray, looks: np.ndarray,
                         out_scale: np.ndarray, azimuthal_degree: int, block_size: int,
                         pair_budget_bytes: int, precision: str) -> CheckedPointInputs:
    r"""The inputs of :func:`apply_point_spectral_blas` as float arrays, refused when they do not fit the table.

    Refused with a ``ValueError``: a precision other than the two,
    complex ``angular``, a ``azimuthal_degree``, ``block_size`` or
    ``pair_budget_bytes`` that is not an integer in range, points or OMs
    without three coordinates, clocks that are not one-dimensional, shapes
    that disagree with the table (``angular`` is
    ``(bands, N, channels)`` with ``channels`` of the kept layout of the
    degree of the table and ``azimuthal_degree``), and non-finite values.

    Parameters
    ----------
    bundle : dict
        ``degree``, ``absorption``.
    points_m, angular, times_ns, receivers_m, looks, out_scale
        As :func:`apply_point_spectral_blas`.
    azimuthal_degree, block_size, pair_budget_bytes, precision
        As :func:`apply_point_spectral_blas`.

    Returns
    -------
    CheckedPointInputs

    Example
    -------
    One band, one point, one channel, one OM:

    >>> bundle = dict(degree=0, absorption=np.zeros(1))
    >>> inputs = checked_point_inputs(bundle, points_m=np.zeros((1, 3)), angular=np.ones((1, 1, 1)),
    ...     times_ns=np.zeros(1), receivers_m=np.array([0.0, 0.0, 5.0]), looks=np.array([0.0, 0.0, 1.0]),
    ...     out_scale=np.ones((1, 1)), azimuthal_degree=0, block_size=1, pair_budget_bytes=PAIR_BYTES,
    ...     precision='float64')
    >>> inputs.receivers_m.shape
    (1, 3)
    """
    check_precision(precision)
    if np.iscomplexobj(angular):
        raise ValueError('point angular coefficients must be real')
    if (not isinstance(azimuthal_degree, (int, np.integer))
            or isinstance(azimuthal_degree, (bool, np.bool_)) or azimuthal_degree < 0):
        raise ValueError('azimuthal_degree must be a nonnegative integer')
    check_count(block_size, 'block_size', 1)
    check_count(pair_budget_bytes, 'pair_budget_bytes', PAIR_BYTES)
    inputs = CheckedPointInputs(points_m=np.asarray(points_m, float),
                         angular=np.ascontiguousarray(angular, dtype=float),
                         times_ns=np.asarray(times_ns, float),
                         receivers_m=np.atleast_2d(np.asarray(receivers_m, float)),
                         looks=np.atleast_2d(np.asarray(looks, float)),
                         out_scale=np.ascontiguousarray(out_scale, dtype=float))
    points, times, receivers = inputs.points_m, inputs.times_ns, inputs.receivers_m
    if (times.ndim != 1 or points.ndim != 2 or points.shape[1] != 3
            or receivers.ndim != 2 or receivers.shape[1] != 3):
        raise ValueError('points and receivers require three coordinates; clocks must be one-dimensional')
    degree = int(bundle['degree'])
    channels = int(harmonic_layout(degree, min(degree, int(azimuthal_degree))).degree_start[-1])
    bands = len(bundle['absorption'])
    if (inputs.angular.shape != (bands, len(points), channels)
            or points.shape != (len(times), 3) or inputs.looks.shape != receivers.shape
            or inputs.out_scale.shape != (bands, len(receivers))):
        raise ValueError('incompatible point/spectral/angular/detector shapes')
    if not all(np.isfinite(array).all() for array in [inputs.angular, points, times, receivers,
                                                       inputs.looks, inputs.out_scale]):
        raise ValueError('point contraction requires finite values')
    return inputs


def points_per_chunk(*, n_receivers: int, pair_budget_bytes: int) -> int:
    r"""Points of one source whose pair inventory fits ``pair_budget_bytes``.

    Every point forms at most ``n_receivers`` pairs of :data:`PAIR_BYTES`
    each, so the chunk is
    :math:`\min(\text{MAX\_POINT\_CHUNK},\ \max(1, \lfloor B / (P_B R) \rfloor))`
    with the budget :math:`B`, :math:`P_B` = ``PAIR_BYTES`` and the OMs
    :math:`R`.

    Parameters
    ----------
    n_receivers : int
        :math:`R`.
    pair_budget_bytes : int
        :math:`B`.

    Returns
    -------
    int

    Example
    -------
    A 32 MiB budget and 2000 OMs: :math:`33554432 / (64 \cdot 2000) = 262.1`.

    >>> points_per_chunk(n_receivers=2000, pair_budget_bytes=32 * 2 ** 20)
    262
    """
    return min(MAX_POINT_CHUNK, max(1, int(pair_budget_bytes) // max(PAIR_BYTES * n_receivers, 1)))


def system_in_table_frame(frame: AxisFrame, *, points_m: np.ndarray, angular: np.ndarray,
                          times_ns: np.ndarray, receivers_m: np.ndarray, looks: np.ndarray,
                          out_scale: np.ndarray) -> FramedSystem:
    r"""Points, OMs and OM axes in the frame of the table; the clock from the earliest point (step 1).

    Positions are taken about ``frame.centre_m`` and rotated by
    :meth:`lighthit.axial_source.AxisFrame.rotate`; the clock becomes
    :math:`t_p - t_0` with :math:`t_0 = \min_p t_p`; a point is emitting in a
    band when one of its channels there is nonzero.

    Parameters
    ----------
    frame : AxisFrame
    points_m : (N, 3) array
        m, N >= 1.
    angular : (bands, N, channels) array
    times_ns : (N,) array
    receivers_m, looks : (R, 3) arrays
    out_scale : (bands, R) array

    Returns
    -------
    FramedSystem

    Example
    -------
    The frame is centred at :math:`z = 1` m: the point at the origin goes
    to :math:`z = -1`, the OM at :math:`z = 3` to :math:`z = 2`, and the
    clock 5 ns is the zero of the shifted clock.

    >>> frame = AxisFrame(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0]),
    ...                   np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    >>> framed = system_in_table_frame(frame, points_m=np.zeros((1, 3)), angular=np.ones((1, 1, 1)),
    ...     times_ns=np.array([5.0]), receivers_m=np.array([[0.0, 0.0, 3.0]]),
    ...     looks=np.array([[0.0, 0.0, 1.0]]), out_scale=np.ones((1, 1)))
    >>> framed.system.points.tolist(), framed.system.receivers.tolist(), framed.t0_ns
    ([[0.0, 0.0, -1.0]], [[0.0, 0.0, 2.0]], 5.0)
    """
    centre = np.asarray(frame.centre_m)
    times = np.asarray(times_ns, float)
    t0_ns = float(times.min())
    angular = np.ascontiguousarray(angular, dtype=float)
    system = PointSystem(points=np.ascontiguousarray(frame.rotate(np.asarray(points_m, float) - centre)),
                         receivers=np.ascontiguousarray(frame.rotate(receivers_m - centre)),
                         looks=np.ascontiguousarray(frame.rotate(looks)),
                         angular=angular,
                         times_ns=np.ascontiguousarray(times - t0_ns),
                         out_scale=np.ascontiguousarray(out_scale, dtype=float),
                         emitting=np.ascontiguousarray(np.any(angular != 0, axis=2)))
    return FramedSystem(system=system, t0_ns=t0_ns)


def restore_clock(spectrum: np.ndarray, *, omega: np.ndarray, t0_ns: float) -> np.ndarray:
    r""":math:`e^{i\omega t_0}` times a spectrum computed on the clock :math:`t_p - t_0` (the end of step 5).

    Parameters
    ----------
    spectrum : (W, R) array
        Frequencies by OMs.
    omega : (W,) array
        rad/ns.
    t0_ns : float
        ns.

    Returns
    -------
    (W, R) complex array

    Example
    -------
    :math:`\omega t_0 = \pi` turns 1 into -1:

    >>> restore_clock(np.ones((1, 1)), omega=np.array([np.pi]), t0_ns=1.0).round(12).tolist()
    [[(-1+0j)]]
    """
    return spectrum * np.exp(1j * omega * t0_ns)[:, None]


def frame_sources(items: list[PointSource], *, bundle: dict, layout: OperatorLayout,
                  receivers_m: np.ndarray, looks: np.ndarray, out_scale: np.ndarray) -> list[FramedSource]:
    """Every source of the multi call in the frame of the table, with the OMs it reaches (step 1).

    A source with no target or no point is left out. The shape of the angular
    coefficients of the others is checked against the table.

    Parameters
    ----------
    items : list of :class:`PointSource` (or tuples)
    bundle : dict
        ``absorption``.
    layout : OperatorLayout
    receivers_m, looks : (R, 3) arrays
        All OMs.
    out_scale : (bands, R) array

    Returns
    -------
    list of FramedSource
        In the order of ``items``; ``source_index`` is the position in ``items``.

    Example
    -------
    One source of two points reaching OM 1 of two; the second source has no target:

    >>> frame = AxisFrame(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]),
    ...                   np.array([0.0, 1.0, 0.0]))
    >>> layout = operator_layout(dict(degree=0, acceptance_degree=0, pair_lambda=np.array([0]),
    ...                               pair_mu=np.array([0])), azimuthal_degree=0, alpha=np.ones(1))
    >>> reached = (frame, np.zeros((2, 3)), np.ones((1, 2, 1)), np.zeros(2), np.array([1]))
    >>> unreached = (frame, np.zeros((2, 3)), np.ones((1, 2, 1)), np.zeros(2), np.array([], int))
    >>> framed = frame_sources([unreached, reached], bundle=dict(absorption=np.zeros(1)), layout=layout,
    ...     receivers_m=np.zeros((2, 3)), looks=np.tile([0.0, 0.0, 1.0], (2, 1)), out_scale=np.ones((1, 2)))
    >>> [(source.source_index, source.targets.tolist()) for source in framed]
    [(1, [1])]
    """
    bands = len(bundle['absorption'])
    framed_sources = []
    for source_index, item in enumerate(items):
        source = PointSource(*item)
        targets = np.asarray(source.targets, np.int64)
        angular = np.ascontiguousarray(source.angular, dtype=float)
        if len(targets) == 0:
            continue
        if angular.shape[:2] != (bands, len(source.points_m)) or angular.shape[2] != int(layout.starts[-1]):
            raise ValueError('incompatible point/spectral/angular shapes')
        if len(source.points_m) == 0:
            continue
        framed = system_in_table_frame(source.frame, points_m=source.points_m, angular=angular,
                                       times_ns=source.times_ns, receivers_m=receivers_m[targets],
                                       looks=looks[targets], out_scale=out_scale[:, targets])
        framed_sources.append(FramedSource(framed=framed, targets=targets, source_index=source_index))
    return framed_sources


def stack_sources(framed_sources: list[FramedSource], *, log_r: np.ndarray,
                  window: tuple[float, float]) -> StackedSources:
    r"""The pairs of every source (step 2), and all sources as one system.

    The points of the sources follow one another, and so do their OM rows;
    the point and OM indices of the pairs of a source are shifted by the
    points and rows of the sources before it.

    Parameters
    ----------
    framed_sources : list of FramedSource
    log_r : (I + 1,) array
        :math:`\ln r_i` of the grid.
    window : (float, float)
        Radial window, m.

    Returns
    -------
    StackedSources
        With no pairs when no source has one (and for an empty list).

    Example
    -------
    One source of one point and one OM at 5 m; the pair is in interval 0:

    >>> frame = AxisFrame(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]),
    ...                   np.array([0.0, 1.0, 0.0]))
    >>> framed = system_in_table_frame(frame, points_m=np.zeros((1, 3)), angular=np.ones((1, 1, 1)),
    ...     times_ns=np.array([7.0]), receivers_m=np.array([[5.0, 0.0, 0.0]]),
    ...     looks=np.array([[0.0, 0.0, 1.0]]), out_scale=np.ones((1, 1)))
    >>> source = FramedSource(framed=framed, targets=np.array([3]), source_index=0)
    >>> stacked = stack_sources([source], log_r=np.log([1.0, 10.0]), window=(2.0, 8.0))
    >>> stacked.pairs.interval.tolist(), stacked.row_target.tolist(), stacked.row_t0_ns.tolist()
    ([0], [3], [7.0])
    """
    pair_parts, systems = [], []
    point_offset = row_offset = 0
    for source in framed_sources:
        system = source.framed.system
        pairs = supported_pairs(system, log_r=log_r, low=window[0], high=window[1],
                                begin=0, end=len(system.points))
        if len(pairs):
            pair_parts.append(PointPairs(points=pairs.points + point_offset,
                                         receivers=pairs.receivers + row_offset,
                                         radius_m=pairs.radius_m, interval=pairs.interval, tau=pairs.tau))
        systems.append(system)
        point_offset += len(system.points)
        row_offset += len(source.targets)
    if not pair_parts:
        return StackedSources(system=None, pairs=PointPairs(*(np.empty(0) for _ in range(5))),
                              row_target=np.empty(0, np.int64), row_t0_ns=np.empty(0),
                              row_source=np.empty(0, np.int64))
    angular = np.ascontiguousarray(np.concatenate([system.angular for system in systems], axis=1))
    stacked_system = PointSystem(
        points=np.ascontiguousarray(np.concatenate([system.points for system in systems])),
        receivers=np.ascontiguousarray(np.concatenate([system.receivers for system in systems])),
        looks=np.ascontiguousarray(np.concatenate([system.looks for system in systems])),
        angular=angular,
        times_ns=np.ascontiguousarray(np.concatenate([system.times_ns for system in systems])),
        out_scale=np.ascontiguousarray(np.concatenate([system.out_scale for system in systems], axis=1)),
        emitting=np.ascontiguousarray(np.any(angular != 0, axis=2)))
    return StackedSources(
        system=stacked_system, pairs=PointPairs.concatenate(pair_parts),
        row_target=np.concatenate([source.targets for source in framed_sources]),
        row_t0_ns=np.concatenate([np.full(len(source.targets), source.framed.t0_ns)
                                  for source in framed_sources]),
        row_source=np.concatenate([np.full(len(source.targets), source.source_index)
                                   for source in framed_sources]))


def add_rows_to_receivers(spectrum: np.ndarray, rows: np.ndarray, *, stacked: StackedSources,
                          per_item: bool) -> np.ndarray:
    """Put the spectra of the OM rows of the stack at the OMs of the call.

    Parameters
    ----------
    spectrum : (W, R) or (S, W, R) complex array
        Zeros; the result is written into it.
    rows : (rows, W) complex array
        Spectrum of every OM row of the stack.
    stacked : StackedSources
    per_item : bool
        ``spectrum`` has the source as its first axis: each row goes to its
        source; otherwise rows of the same OM add up.

    Returns
    -------
    array
        ``spectrum``.

    Example
    -------
    Two rows for OM 0, summed:

    >>> stacked = StackedSources(system=None, pairs=None, row_target=np.array([0, 0]),
    ...     row_t0_ns=np.zeros(2), row_source=np.array([0, 1]))
    >>> add_rows_to_receivers(np.zeros((1, 2), complex), np.array([[1.0], [2.0]]), stacked=stacked,
    ...                       per_item=False).real.tolist()
    [[3.0, 0.0]]
    """
    if per_item:
        spectrum[stacked.row_source, :, stacked.row_target] = rows
        return spectrum
    np.add.at(spectrum.T, stacked.row_target, rows)
    return spectrum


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
    :math:`L = 2`, :math:`M = 1`: degree 0 has one channel, degrees 1 and 2
    have three each (:math:`m = -1, 0, 1`), so the degrees start at 0, 1, 4
    and end at 7.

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

    A window that reaches beyond 10 m, the end of the grid, is refused:

    >>> checked_window(dict(log_r=np.log([1.0, 10.0])), (2.0, 12.0))
    Traceback (most recent call last):
    ...
    ValueError: radial window outside cache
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

    A pair is kept when :math:`\text{low} \le r \le \text{high}` (the edges
    are kept) and some band has both a nonzero channel at the point and
    :math:`s_{bj} \ne 0` at the OM.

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
    The OMs at 5 m and 50 m, the window 3 m to 30 m: only the first is kept,
    and 5 m lies in the interval :math:`[1, 10]` m of the grid.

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
    taus = np.empty(capacity, np.float64)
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
            interval, tau = radial_interval(log_r, radius)
            point_ids[count] = point
            receiver_ids[count] = receiver
            radii[count] = radius
            intervals[count] = interval
            taus[count] = tau
            count += 1
    return point_ids[:count], receiver_ids[:count], radii[:count], intervals[:count], taus[:count]


# ---------------------------------------------------------------------------
# Step 3: angular weights
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def pair_axis_harmonics(points, receivers, looks, point, receiver, degree, max_m, max_out,
                        start_norm, jmax, cosines, sines, axis_harmonics, wigner):
    r"""Geometry of one pair, the harmonics of the OM axis and the Wigner matrices (step 3, first part).

    With :math:`\mathbf r = \mathbf r_j - \mathbf x_p`, the polar angles
    :math:`\theta, \varphi` of :math:`\hat r`, the OM axis :math:`\hat a`
    expressed in the frame of :math:`\hat r`, this fills

    * ``cosines[n]``, ``sines[n]`` :math:`= \cos n\varphi,\ \sin n\varphi`,
      :math:`0 \le n \le M`;
    * ``axis_harmonics`` :math:`= Y_{\lambda\mu}(\hat a)` for
      :math:`\lambda \le L_A`, at index :math:`\lambda^2 + \lambda + \mu`;
    * ``wigner``: the Wigner :math:`d` matrices at :math:`\cos\theta`
      (:func:`lighthit._directional_numba.wigner_d_into`).

    The arrays are the scratch of one task; nothing is returned.

    Parameters
    ----------
    points, receivers, looks : arrays
        Of :class:`PointSystem`.
    point, receiver : int
        The pair.
    degree, max_m, max_out : int
        :math:`L`, :math:`M`, :math:`L_A`.
    start_norm : 2-D array
    jmax : int
    cosines, sines : (M + 1,) arrays
        Written.
    axis_harmonics : ((L_A + 1)^2,) array
        Written.
    wigner : (L + 1, 2 L_A + 1, M + 1) array
        Written.
    """
    dx = receivers[receiver, 0] - points[point, 0]
    dy = receivers[receiver, 1] - points[point, 1]
    dz = receivers[receiver, 2] - points[point, 2]
    _, cosine, sine, cos_phi, sin_phi = pair_geometry(dx, dy, dz)
    phi = np.arctan2(dy, dx)
    for n in range(max_m + 1):
        cosines[n] = np.cos(n * phi)
        sines[n] = np.sin(n * phi)
    axis_1, axis_2, axis_3 = axis_in_pair_frame(lx=looks[receiver, 0], ly=looks[receiver, 1],
                                                lz=looks[receiver, 2], cosine=cosine, sine=sine,
                                                cp=cos_phi, sp=sin_phi)
    real_harmonics_full_into(x=axis_1, y=axis_2, z=axis_3, degree=max_out, out=axis_harmonics)
    wigner_d_into(degree=degree, max_out=max_out, max_in=max_m, cosine=cosine,
                  start_norm=start_norm, jmax=jmax, out=wigner)


@njit(cache=True, nogil=True)
def rotate_coefficients(rotation_rows, angular, point, ell, centre, max_out, max_m, active_bands,
                        rotated):
    r"""Rotate the angular coefficients of degree :math:`\ell` into the frame of the pair (step 3, second part).

    .. math::
        S'_{\ell\nu} = \sum_m E^\ell_{\nu m}\, S_{\ell m},
        \qquad |\nu| \le \min(\ell, L_A),\ |m| \le \min(\ell, M),

    for every band that is active. Row :math:`\nu` of ``rotated`` is
    :math:`\nu + L_A` and the column :math:`m` of ``rotation_rows`` is
    :math:`m + M`; the channel :math:`(\ell, m)` of ``angular`` is at
    ``centre + m``, ``centre`` being the channel :math:`m = 0` of degree
    :math:`\ell`.

    Parameters
    ----------
    rotation_rows : (2 L_A + 1, 2 M + 1) array
        :math:`E^\ell_{\nu m}`.
    angular : (bands, N, channels) array
        :math:`S_{b,p,\ell m}`.
    point : int
    ell : int
        :math:`\ell`.
    centre : int
        Channel of :math:`m = 0` of degree :math:`\ell`.
    max_out, max_m : int
        :math:`L_A`, :math:`M`.
    active_bands : (bands,) bool array
    rotated : (bands, 2 L_A + 1) array
        :math:`S'_{\ell\nu}`, written (zero for inactive bands is not set:
        they are not read).
    """
    nu_max = min(ell, max_out)
    m_max = min(ell, max_m)
    for band in range(len(active_bands)):
        if not active_bands[band]:
            continue
        for row_nu in range(2 * max_out + 1):
            rotated[band, row_nu] = 0.0
    for row_nu in range(max_out - nu_max, max_out + nu_max + 1):
        for col_m in range(max_m - m_max, max_m + m_max + 1):
            factor = rotation_rows[row_nu, col_m]
            if factor == 0.0:
                continue
            column = centre + (col_m - max_m)
            for band in range(len(active_bands)):
                if not active_bands[band]:
                    continue
                rotated[band, row_nu] += factor * angular[band, point, column]


@njit(cache=True, nogil=True)
def add_degree_weights(weights, index, ell, rotated, axis_harmonics, alpha, pair_lambda, pair_mu,
                       max_out, active_bands):
    r"""The weights :math:`W_{\ell\kappa}` of one degree of one pair (step 3, third part).

    .. math::
        W_{\ell\kappa} = \alpha_\lambda\big(Y_{\lambda\mu}(\hat a)\,S'_{\ell\mu}
        + Y_{\lambda,-\mu}(\hat a)\,S'_{\ell,-\mu}\big),

    the second term absent at :math:`\mu = 0`; pairs with
    :math:`\mu > \min(\ell, L_A)` stay 0 because :math:`S'_{\ell\nu}` vanishes
    there. The weight of pair :math:`\kappa` is written at column
    :math:`\ell K + \kappa` of ``weights``.

    Parameters
    ----------
    weights : (bands, P, (L + 1) K) array
        Written at row ``index``.
    index : int
        The pair.
    ell : int
    rotated : (bands, 2 L_A + 1) array
        :math:`S'_{\ell\nu}`, row :math:`\nu + L_A`.
    axis_harmonics : ((L_A + 1)^2,) array
        :math:`Y_{\lambda\mu}(\hat a)` at :math:`\lambda^2 + \lambda + \mu`.
    alpha : (L_A + 1,) array
    pair_lambda, pair_mu : (K,) int arrays
    max_out : int
        :math:`L_A`.
    active_bands : (bands,) bool array
    """
    nu_max = min(ell, max_out)
    pairs = len(pair_lambda)
    for band in range(len(active_bands)):
        if not active_bands[band]:
            continue
        for kappa in range(pairs):
            out_degree = pair_lambda[kappa]
            mu = pair_mu[kappa]
            if mu > nu_max:
                continue
            harmonics_centre = out_degree * out_degree + out_degree
            alpha_y_plus = alpha[out_degree] * axis_harmonics[harmonics_centre + mu]
            alpha_y_minus = alpha[out_degree] * axis_harmonics[harmonics_centre - mu] if mu else 0.0
            weights[band, index, ell * pairs + kappa] = (alpha_y_plus * rotated[band, max_out + mu]
                                                        + alpha_y_minus * rotated[band, max_out - mu])


@njit(cache=True, nogil=True, parallel=True)
def angular_weights(points: np.ndarray, receivers: np.ndarray, looks: np.ndarray,
                    angular: np.ndarray, point_ids: np.ndarray, receiver_ids: np.ndarray,
                    emitting: np.ndarray, out_scale: np.ndarray, starts: np.ndarray, degree: int,
                    max_m: int, max_out: int, alpha: np.ndarray, pair_lambda: np.ndarray,
                    pair_mu: np.ndarray, start_norm: np.ndarray, jmax: int) -> np.ndarray:
    r"""Angular weights :math:`W_{\ell\kappa}` of every pair and band: the rows of the design matrix without :math:`\tau` (step 3).

    .. math::
        W_{\ell\kappa} = \alpha_\lambda\big(Y_{\lambda\mu}(\hat a)\,S'_{\ell\mu}
        + Y_{\lambda,-\mu}(\hat a)\,S'_{\ell,-\mu}\big), \qquad
        S'_{\ell\nu} = \sum_m E^\ell_{\nu m}(\theta, \varphi)\,S_{\ell m},

    for :math:`\kappa = (\lambda, \mu)`, in three sub-steps per pair:
    :func:`pair_axis_harmonics` (:math:`\theta, \varphi, Y(\hat a)`, Wigner
    :math:`d`), then for every degree :math:`\ell`
    :func:`rotate_coefficients` (:math:`S'`) and :func:`add_degree_weights`
    (:math:`W`). The pairs are cut into at most ``WEIGHT_TASKS`` runs that
    are computed in parallel.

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
    1 TeV and 300 GeV muons (31 and 15 s), measured by
    ``LIGHTHIT_DATA=<glass bundle> PYTHONPATH=src:experiments python
    scripts/muon_preview/selection.py`` (output in
    ``scripts/muon_preview/selection.txt``).

    Example
    -------
    One point at the origin and one OM on the :math:`x` axis, :math:`L = L_A
    = M = 0`, one pair :math:`(0, 0)`: :math:`W = \alpha_0 Y_{00} S_{00}`
    with :math:`Y_{00} = 1/\sqrt{4\pi}`. With :math:`\alpha_0 =
    \sqrt{4\pi}` and :math:`S_{00} = 3` the weight is 3.

    >>> from lighthit._directional_numba import wigner_start_norms
    >>> weights = angular_weights(
    ...     points=np.zeros((1, 3)), receivers=np.array([[5.0, 0.0, 0.0]]),
    ...     looks=np.array([[0.0, 0.0, 1.0]]), angular=np.full((1, 1, 1), 3.0),
    ...     point_ids=np.array([0]), receiver_ids=np.array([0]), emitting=np.ones((1, 1), np.bool_),
    ...     out_scale=np.ones((1, 1)), starts=np.array([0, 1]), degree=0, max_m=0, max_out=0,
    ...     alpha=np.array([np.sqrt(4 * np.pi)]), pair_lambda=np.array([0]), pair_mu=np.array([0]),
    ...     start_norm=wigner_start_norms(0), jmax=0)
    >>> weights.round(12).tolist()
    [[[3.0]]]
    """
    bands = angular.shape[0]
    weights = np.zeros((bands, len(point_ids), (degree + 1) * len(pair_lambda)), np.float64)
    tasks = max(1, min(len(point_ids), WEIGHT_TASKS))
    for task in prange(tasks):
        _angular_rows(weights, task * len(point_ids) // tasks, (task + 1) * len(point_ids) // tasks,
                      points, receivers, looks, angular, point_ids, receiver_ids, emitting, out_scale, starts,
                      degree, max_m, max_out, alpha, pair_lambda, pair_mu, start_norm, jmax)
    return weights


@njit(cache=True, nogil=True)
def _angular_rows(weights, begin, end, points, receivers, looks, angular, point_ids, receiver_ids,
                  emitting, out_scale, starts, degree, max_m, max_out, alpha, pair_lambda, pair_mu,
                  start_norm, jmax):
    """Rotate the point moments and apply the OM harmonics for rows in [begin, end).

    Points and receivers are in m. The dimensionless angular factors,
    index arrays and an isotropic example are given in angular_weights.
    """
    bands = angular.shape[0]
    width = 2 * max_out + 1
    wigner = np.empty((degree + 1, width, max_m + 1), np.float64)
    axis_harmonics = np.empty((max_out + 1) * (max_out + 1), np.float64)
    rotation_rows = np.empty((width, 2 * max_m + 1), np.float64)
    rotated = np.empty((bands, width), np.float64)
    cosines = np.empty(max_m + 1, np.float64)
    sines = np.empty(max_m + 1, np.float64)
    active_bands = np.empty(bands, np.bool_)
    for index in range(begin, end):
        point = point_ids[index]
        receiver = receiver_ids[index]
        for band in range(bands):
            active_bands[band] = emitting[band, point] and out_scale[band, receiver] != 0.
        pair_axis_harmonics(points, receivers, looks, point, receiver, degree, max_m, max_out,
                            start_norm, jmax, cosines, sines, axis_harmonics, wigner)
        for ell in range(degree + 1):
            real_rotation_rows_into(erow=rotation_rows, wigner=wigner, ell=ell, max_out=max_out,
                                    max_m=max_m, cosines=cosines, sines=sines)
            centre = starts[ell] + min(ell, max_m)
            rotate_coefficients(rotation_rows, angular, point, ell, centre, max_out, max_m,
                                active_bands, rotated)
            add_degree_weights(weights, index, ell, rotated, axis_harmonics, alpha, pair_lambda,
                               pair_mu, max_out, active_bands)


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
    A pack of one band, one interval and two frequencies; the values
    :math:`1 + 2i` and :math:`3 + 4i` become the row ``[1, 2, 3, 4]``:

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


def pair_blocks(pairs: PointPairs, *, block_size: int) -> Iterator[PairBlock]:
    r"""The pairs sorted by interval and cut into blocks of one interval (the rows of step 4).

    A block holds at most ``block_size`` pairs and never two intervals. The
    sort is stable, so pairs of an interval keep the order of ``pairs``.

    Parameters
    ----------
    pairs : PointPairs
    block_size : int

    Yields
    ------
    PairBlock

    Example
    -------
    Three pairs, two in interval 0 and one in interval 1, blocks of 1:

    >>> pairs = PointPairs(points=np.array([0, 1, 2]), receivers=np.zeros(3, int),
    ...     radius_m=np.array([5.0, 20.0, 6.0]), interval=np.array([0, 1, 0]), tau=np.zeros(3))
    >>> [(block.interval, block.points.tolist()) for block in pair_blocks(pairs, block_size=1)]
    [(0, [0]), (0, [2]), (1, [1])]
    """
    order = np.argsort(pairs.interval, kind='stable')
    boundaries = np.r_[0, np.flatnonzero(np.diff(pairs.interval[order])) + 1, len(order)]
    for run_start, run_end in zip(boundaries[:-1], boundaries[1:]):
        interval = int(pairs.interval[order[run_start]])
        for row in range(int(run_start), int(run_end), block_size):
            take = order[row:min(row + block_size, int(run_end))]
            tau = pairs.tau[take]
            yield PairBlock(points=np.ascontiguousarray(pairs.points[take]),
                            receivers=np.ascontiguousarray(pairs.receivers[take]),
                            radius_m=np.ascontiguousarray(pairs.radius_m[take]), interval=interval,
                            powers=np.column_stack((tau * tau * tau, tau * tau, tau, np.ones(len(tau)))))


def block_weights(block: PairBlock, *, system: PointSystem, layout: OperatorLayout,
                  parallel: bool = True) -> np.ndarray:
    r""":func:`angular_weights` of the pairs of a block, with the arguments taken from ``system`` and ``layout`` (step 3).

    Parameters
    ----------
    block : PairBlock
    system : PointSystem
    layout : OperatorLayout
    parallel : bool
        Divide one block among threads when no other blocks run concurrently.

    Returns
    -------
    (bands, P, (L + 1) K) array
        :math:`W_{\ell\kappa}`.

    Example
    -------
    One pair of an isotropic point and OM (:math:`L = L_A = M = 0`,
    :math:`\alpha_0 = \sqrt{4\pi}`, :math:`S_{00} = 2`): :math:`W = 2`.

    >>> system = PointSystem(points=np.zeros((1, 3)), receivers=np.array([[5.0, 0.0, 0.0]]),
    ...     looks=np.array([[0.0, 0.0, 1.0]]), angular=np.full((1, 1, 1), 2.0), times_ns=np.zeros(1),
    ...     out_scale=np.ones((1, 1)), emitting=np.ones((1, 1), bool))
    >>> layout = operator_layout(dict(degree=0, acceptance_degree=0, pair_lambda=np.array([0]),
    ...     pair_mu=np.array([0])), azimuthal_degree=0, alpha=np.array([np.sqrt(4 * np.pi)]))
    >>> pairs = supported_pairs(system, log_r=np.log([1.0, 10.0]), low=2.0, high=8.0, begin=0, end=1)
    >>> block = next(pair_blocks(pairs, block_size=1))
    >>> block_weights(block, system=system, layout=layout).round(12).tolist()
    [[[2.0]]]
    """
    args = (system.points, system.receivers, system.looks, system.angular, block.points, block.receivers,
            system.emitting, system.out_scale, layout.starts, layout.degree, layout.max_m, layout.max_out,
            layout.alpha, layout.pair_lambda, layout.pair_mu, layout.start_norm, layout.jmax)
    if parallel:
        return angular_weights(*args)
    weights = np.zeros((len(system.angular), len(block.points), (layout.degree + 1) * len(layout.pair_lambda)))
    _angular_rows(weights, 0, len(block.points), *args)
    return weights


@njit(cache=True, nogil=True)
def _design(weights, powers, design):
    """Write each angular weight times the four dimensionless powers of the radial coordinate.

    The multiplication is in double precision. The destination fixes the
    precision of the matrix product.

    >>> rows = np.empty((1, 4), np.float32)
    >>> _design(np.array([[2.]]), np.array([[.125, .25, .5, 1.]]), rows)
    >>> rows.tolist()
    [[0.25, 0.5, 1.0, 2.0]]
    """
    for i in range(len(weights)):
        for j in range(weights.shape[1]):
            for q in range(4):
                design[i, 4 * j + q] = weights[i, j] * powers[i, q]


@njit(cache=True, nogil=True)
def _lit_bands(weights):
    """Indices of bands with at least one nonzero angular weight, in input order.

    >>> _lit_bands(np.array([[[0.]], [[1.]]])).tolist()
    [1]
    """
    lit = np.empty(len(weights), np.int64)
    count = 0
    for band in range(len(weights)):
        for value in weights[band].flat:
            if value != 0.:
                lit[count] = band
                count += 1
                break
    return lit[:count]


def product_with_coefficients(weights_band: np.ndarray, powers: np.ndarray, *, coefficients: np.ndarray,
                              band: int, interval: int, precision: str,
                              local_cache: OrderedDict, out: np.ndarray | None = None) -> np.ndarray:
    r"""The design matrix of a block and band times the coefficient matrix (step 4).

    The design row of a pair is :math:`D_{(\ell\kappa q)} = W_{\ell\kappa}\,\tau^{3-q}`;
    the product with the coefficient matrix of the band and interval gives
    :math:`\sum_{\ell\kappa q} W\,c^{(q)}\tau^{3-q}` for every frequency,
    real and imaginary parts interleaved.

    ``'float64'`` multiplies by the cached matrix of
    :func:`coefficient_matrix`; ``'float32'`` multiplies the design matrix
    cast to single precision by a zero-copy float32 view of the complex64
    pack. With no output buffer the result is returned in double precision.

    Parameters
    ----------
    weights_band : (P, (L + 1) K) array
        :math:`W_{\ell\kappa}` of one band.
    powers : (P, 4) array
        :math:`(\tau^3, \tau^2, \tau, 1)` of each pair.
    coefficients : (bands, intervals, L + 1, K, 4, W) complex array
    band, interval : int
    precision : str
    local_cache : OrderedDict
        As :func:`coefficient_matrix`.
    out : array, optional
        Product rows in the precision of the matrix.

    Returns
    -------
    (P, 2 W) array
        Real and imaginary parts interleaved.

    Example
    -------
    One pair, weight 2, :math:`\tau = 0` (powers 0, 0, 0, 1), one frequency,
    the coefficient :math:`1 + 3i` for :math:`q = 3`: the row is :math:`2(1 + 3i)`.

    >>> pack = np.zeros((1, 1, 1, 1, 4, 1), complex)
    >>> pack[..., 3, :] = 1 + 3j
    >>> product_with_coefficients(np.array([[2.0]]), np.array([[0.0, 0.0, 0.0, 1.0]]), coefficients=pack,
    ...     band=0, interval=0, precision='float64', local_cache=OrderedDict()).tolist()
    [[2.0, 6.0]]
    """
    design = np.empty((len(weights_band), 4 * weights_band.shape[1]), dtype=precision)
    _design(weights_band, powers, design)
    if precision == 'float32':
        matrix = coefficients[band, interval].view(np.float32).reshape(design.shape[1], -1)
    else:
        matrix = coefficient_matrix(coefficients=coefficients, band=band, interval=interval,
                                    local_cache=local_cache)
    product = np.matmul(design, matrix, out=out)
    return product.astype(np.float64, copy=False) if out is None else product


def block_products(pairs: PointPairs, *, system: PointSystem, layout: OperatorLayout,
                   coefficients: np.ndarray, block_size: int, precision: str, local_cache: OrderedDict,
                   ) -> Iterator[tuple[PairBlock, tuple[np.ndarray, np.ndarray]]]:
    r"""The product rows of every block and band, in the order of the blocks (steps 3 and 4).

    The angular weights and matrix products of each block share one worker.
    In single precision independent blocks run on
    ``numba.get_num_threads()`` threads, with at most two blocks per thread
    in memory. The caller receives the blocks in their order, so its sums do
    not depend on the number of threads. In double precision the products
    share the matrices of ``local_cache`` and run one after another.

    Every product should use one thread of the matrix library. On Linux set
    ``OPENBLAS_NUM_THREADS=1`` before Python starts; OpenBLAS otherwise
    splits each product over all CPUs and the products wait for each other.

    Parameters
    ----------
    pairs, system, layout, coefficients, block_size, precision, local_cache
        As :func:`contract_pairs`.

    Yields
    ------
    (PairBlock, (band indices, (B, P, 2 W) array))
        The bands with a nonzero weight and their products.
    """
    def products(block: PairBlock, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bands = _lit_bands(weights)
        values = np.empty((len(bands), len(block.points), 2 * coefficients.shape[-1]), dtype=precision)
        for b, band in enumerate(bands):
            product_with_coefficients(weights[band], block.powers, coefficients=coefficients,
                                      band=band, interval=block.interval, precision=precision,
                                      local_cache=local_cache, out=values[b])
        return bands, values

    def solve(block: PairBlock) -> tuple[np.ndarray, np.ndarray]:
        weights = block_weights(block, system=system, layout=layout, parallel=False)
        return products(block, weights)

    blocks = pair_blocks(pairs, block_size=block_size)
    threads = get_num_threads() if precision == 'float32' else 1
    if threads == 1:
        for block in blocks:
            yield block, products(block, block_weights(block, system=system, layout=layout))
        return
    with ThreadPoolExecutor(threads) as pool:
        pending = deque()
        for block in blocks:
            pending.append((block, pool.submit(solve, block)))
            if len(pending) == 2 * threads:
                first, done = pending.popleft()
                yield first, done.result()
        for block, done in pending:
            yield block, done.result()


def contract_pairs(result: np.ndarray, *, pairs: PointPairs, system: PointSystem,
                   layout: OperatorLayout, bundle: dict, coefficients: np.ndarray, block_size: int,
                   precision: str, local_cache: OrderedDict) -> None:
    r"""Add the spectrum of the pairs to ``result``: weights, products per (band, interval), scale and phase (steps 3-5).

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
    The isotropic case of :func:`apply_point_spectral_blas`, one pair at
    :math:`r = 2` m with :math:`S_{00} = \sqrt{4\pi}`, :math:`\alpha_0 =
    \sqrt{4\pi}`, the coefficient 1 of :math:`\tau^0`, :math:`\omega = 0`,
    no absorption: the OM gets :math:`\sqrt{4\pi}/(4\pi \cdot 2^2) = 0.0705...`.

    >>> root = np.sqrt(4 * np.pi)
    >>> system = PointSystem(points=np.zeros((1, 3)), receivers=np.array([[2.0, 0.0, 0.0]]),
    ...     looks=np.array([[0.0, 0.0, 1.0]]), angular=np.full((1, 1, 1), root), times_ns=np.zeros(1),
    ...     out_scale=np.ones((1, 1)), emitting=np.ones((1, 1), bool))
    >>> bundle = dict(degree=0, acceptance_degree=0, pair_lambda=np.array([0]), pair_mu=np.array([0]),
    ...     absorption=np.zeros(1), speed=np.array([0.2]), omega=np.zeros(1), phase='absolute')
    >>> layout = operator_layout(bundle, azimuthal_degree=0, alpha=np.array([root]))
    >>> pairs = supported_pairs(system, log_r=np.log([1.0, 10.0]), low=1.5, high=5.0, begin=0, end=1)
    >>> pack = np.zeros((1, 1, 1, 1, 4, 1), complex)
    >>> pack[..., 3, :] = 1.0
    >>> result = np.zeros((1, 1), complex)
    >>> contract_pairs(result, pairs=pairs, system=system, layout=layout, bundle=bundle,
    ...                coefficients=pack, block_size=8, precision='float64', local_cache=OrderedDict())
    >>> round(float(result[0, 0].real), 4)
    0.0705
    """
    flight = bundle['phase'] == 'flight'
    for block, (bands, values) in block_products(pairs, system=system, layout=layout, coefficients=coefficients,
                                          block_size=block_size, precision=precision, local_cache=local_cache):
        if not len(bands):
            continue
        accumulate_pairs(result=result, values=values, point_ids=block.points,
                         receiver_ids=block.receivers, radius=block.radius_m,
                         times=system.times_ns, out_scale=system.out_scale,
                         absorption=bundle['absorption'], velocity=bundle['speed'],
                         omega=bundle['omega'], flight=flight, band=bands)


@njit(cache=True)
def _receiver_rows(receivers, receiver_ids):
    """Link rows of each receiver in input order and return the nonempty receivers.

    Both the receiver count and the row indices are dimensionless.

    >>> active, first, following = _receiver_rows(4, np.array([3, 1, 3]))
    >>> first.tolist(), following.tolist()
    ([-1, 1, -1, 0], [2, -1, -1])
    """
    first = np.full(receivers, -1, np.int64)
    active = np.empty(len(receiver_ids), np.int64)
    following = np.empty_like(active)
    used = 0
    for row in range(len(receiver_ids) - 1, -1, -1):
        receiver = receiver_ids[row]
        if first[receiver] == -1:
            active[used] = receiver
            used += 1
        following[row] = first[receiver]
        first[receiver] = row
    return active[:used], first, following


@njit(cache=True, nogil=True, parallel=True)
def _accumulate_receivers(result, values, point_ids, receiver_ids, radius, times, out_scale,
                          absorption, velocity, omega, flight, bands):
    """Add the phased rows by receiver in band order, then in pair order.

    The formula, units and a single-band example are in accumulate_pairs.
    """
    active, first, following = _receiver_rows(len(result), receiver_ids)
    for j in prange(len(active)):
        receiver = active[j]
        for b in range(len(bands)):
            band = bands[b]
            row = first[receiver]
            while row != -1:
                scale = (out_scale[band, receiver] * np.exp(-absorption[band] * radius[row])
                         / (4 * np.pi * radius[row] * radius[row]))
                clock = times[point_ids[row]]
                if flight:
                    clock += radius[row] / velocity[band]
                for w in range(len(omega)):
                    angle = omega[w] * clock
                    response = np.float64(values[b, row, 2 * w]) + 1j * np.float64(values[b, row, 2 * w + 1])
                    phase = scale * (np.cos(angle) + 1j * np.sin(angle))
                    result[receiver, w] += response * phase
                row = following[row]


def accumulate_pairs(result: np.ndarray, values: np.ndarray, point_ids: np.ndarray,
                     receiver_ids: np.ndarray, radius: np.ndarray, times: np.ndarray,
                     out_scale: np.ndarray, absorption: np.ndarray, velocity: np.ndarray,
                     omega: np.ndarray, flight: bool, band: int | np.ndarray) -> None:
    r"""Add :math:`s_{bj} e^{-\mu_a r}/(4\pi r^2)\, e^{i\omega(t_p - t_0 + [r/v])}` times the product row of every pair to its OM (step 5).

    ``times`` is :math:`t_p - t_0`, so the phase is
    :math:`\omega(t_p - t_0 + r/v_b)` for a table with the flight phase
    removed (``flight``) and :math:`\omega(t_p - t_0)` for a table of
    absolute phase, which already holds :math:`e^{i\omega r/v}`.

    Parameters
    ----------
    result : (R, W) complex array
        Added to.
    values : (P, 2 W) or (B, P, 2 W) array
        Product rows, real and imaginary parts interleaved, for one band or a block of B bands.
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
    band : int or (B,) array
        Band indices in the order of the products. Each OM receives its rows
        in band order and in input order within each band.

    Example
    -------
    :math:`r = 1` m, no absorption, :math:`\omega = 0`, :math:`s = 1`: the
    factor is :math:`1/(4\pi)`, so the product row :math:`4\pi` gives 1.

    >>> result = np.zeros((1, 1), complex)
    >>> accumulate_pairs(result=result, values=np.array([[4 * np.pi, 0.0]]), point_ids=np.array([0]),
    ...     receiver_ids=np.array([0]), radius=np.array([1.0]), times=np.zeros(1),
    ...     out_scale=np.ones((1, 1)), absorption=np.zeros(1), velocity=np.ones(1),
    ...     omega=np.zeros(1), flight=True, band=0)
    >>> result.round(12).tolist()
    [[(1+0j)]]
    """
    bands = np.atleast_1d(band)
    products = values[None] if values.ndim == 2 else values
    _accumulate_receivers(result, products, point_ids, receiver_ids, radius, times, out_scale,
                          absorption, velocity, omega, flight, bands)
