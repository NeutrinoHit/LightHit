r"""Compiled free moments of the angular system, one :math:`k` node at a time.

Why
---
The free moments :math:`b_\ell` and ratios :math:`R_\ell` of
:func:`lighthit.angular.free_moments_and_ratios` are a recurrence over the
degree for every wave number. Compiled, each node runs its own scalar
recurrence without the batch bookkeeping of the NumPy version. The gain is
modest: at the settings of the table builds of the routes
(:class:`lighthit.transport.KernelConfig`, whose ``angular_backend="auto"``
selects this module: 2000 nodes in :math:`k`, :math:`N = 96`) one call takes
4.9 ms against 6.2 ms with NumPy at :math:`\omega = 0` and 3.9 against 5.9 ms
at 1.2 rad/ns; at the defaults of the point solver (1200 nodes,
:math:`N = 160`) the two are equal at :math:`\omega = 0`
(``PYTHONPATH=src python scripts/time_green_kernels.py``, on a loaded 14-core
Mac, 2026-12-12). The formulas,
branch rule and start degrees are those of :mod:`lighthit.angular` (step 4 of
its docstring); ``tests/test_angular_numba.py`` checks this kernel against
the NumPy version (:func:`lighthit.angular.free_moments_numpy`).

This module is imported only when the ``numba`` backend is selected.

Notation
--------
==========================  ==================  =========  ====================================
symbol                      code                unit       meaning
==========================  ==================  =========  ====================================
:math:`k`                   ``k_per_m``         1/m        wave number of the node, :math:`k > 0`
:math:`d_0`                 ``d0_per_m``        1/m        complex extinction, Re :math:`d_0 > 0`
:math:`z`                   ``z``               1          :math:`z = i d_0/k`, argument of the
                                                           recurrence
:math:`\rho`                ``rho``             1          decaying root of
                                                           :math:`\rho^2 - 2z\rho + 1 = 0`,
                                                           :math:`|\rho| < 1`
:math:`\eta`                ``eta``             1          decay rate :math:`\eta = -\ln|\rho|`;
                                                           selects the branch
:math:`F_\ell`              ``previous``,       1/m        :math:`\int_{-1}^{1}
                            ``current``                    P_\ell(\mu)\,d\mu/(d_0 + ik\mu)`
:math:`F_0`                 ``f0``              1/m        :math:`2\arctan(k/d_0)/k`
:math:`r_\ell`              ``ratio``           1          raw ratio :math:`F_{\ell+1}/F_\ell`
:math:`b_\ell`              ``moments``         1/m        :math:`\sqrt{(2\ell+1)/2}\,F_\ell`
:math:`R_\ell`              ``ratios``          1          :math:`\sqrt{(2\ell+3)/(2\ell+1)}\,r_\ell`
:math:`N`                   ``N``               1          highest degree
:math:`L`                   ``start_degree``    1          start degree of the backward
                                                           recurrence
==========================  ==================  =========  ====================================

:math:`z`, :math:`\rho`, :math:`\eta`, :math:`F_0` and the start degree
:math:`L` are derived in :func:`lighthit.angular.free_recurrence`,
:func:`lighthit.angular.minimal_solution_decay` and
:func:`lighthit.angular.miller_start_degree`.

Method
------
For every node with :math:`k > 0`:

1. If :math:`\eta\,(N+3) <` :data:`~lighthit.angular.FORWARD_DECAY_LIMIT`:
   forward recurrence
   :math:`F_{\ell+1} = ((2\ell+1)\, z F_\ell - \ell F_{\ell-1})/(\ell+1)`
   from :math:`F_0` and :math:`F_1 = z F_0 + 2/(ik)`.
2. Otherwise: backward recurrence of the ratio
   :math:`r_{\ell-1} = F_\ell/F_{\ell-1} = \ell/((2\ell+1) z - (\ell+1)\, r_\ell)`
   from the start degree :math:`L = N + 1 + \max(32, \lceil 28/\eta\rceil)`
   (:func:`lighthit.angular.miller_start_degree`), with the start value
   :math:`r_L = \rho\,(1 - \tfrac{1}{2(L+1)})` of the minimal solution
   :math:`F_\ell \propto \rho^\ell/\sqrt\ell` (see
   :func:`lighthit.angular.miller_ratios`); then
   :math:`F_\ell = F_0 \prod_{j=0}^{\ell-1} r_j`.
3. Normalisation, in both branches: :math:`b_\ell = \sqrt{(2\ell+1)/2}\,F_\ell`,
   :math:`R_\ell = \sqrt{(2\ell+3)/(2\ell+1)}\,r_\ell`.

At :math:`k = 0` the caller (:func:`lighthit.angular.free_recurrence`) has
already set :math:`b_0 = \sqrt2/d_0` and :math:`R = 0`; the kernel does not
see those nodes.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .angular import (FORWARD_DECAY_LIMIT, FreeMoments, free_recurrence, legendre_norms,
                      miller_start_degree)


@njit(cache=True, fastmath=False, inline="always")
def _forward_recurrence_node(k_per_m, z, f0, norm, ratio_norm, N, moments, ratios):
    r"""Steps 1 and 3 for one node: forward recurrence of :math:`F_\ell`, then normalisation.

    Parameters
    ----------
    k_per_m : float
        :math:`k`, 1/m.
    z, f0 : complex
        :math:`z = i d_0/k` and :math:`F_0`.
    norm, ratio_norm : (N + 1,) arrays
        :math:`\sqrt{(2\ell+1)/2}` and :math:`\sqrt{(2\ell+3)/(2\ell+1)}`,
        from :func:`lighthit.angular.legendre_norms`.
    N : int
        Highest degree.
    moments, ratios : (N + 1,) complex arrays
        Rows of the output; overwritten with :math:`b_\ell` and :math:`R_\ell`.
    """
    previous = f0
    current = z * previous + 2 / (1j * k_per_m)
    moments[0] = previous * norm[0]
    ratios[0] = (current / previous) * ratio_norm[0]
    for ell in range(1, N + 1):
        following = ((2 * ell + 1) * z * current - ell * previous) / (ell + 1)
        moments[ell] = current * norm[ell]
        ratios[ell] = (following / current) * ratio_norm[ell]
        previous, current = current, following


@njit(cache=True, fastmath=False, inline="always")
def _backward_recurrence_node(z, rho, f0, start_degree, norm, ratio_norm, N, moments, ratios):
    r"""Steps 2 and 3 for one node: Miller recurrence of the ratios :math:`r_\ell`, then normalisation.

    Parameters
    ----------
    z, rho, f0 : complex
        :math:`z`, :math:`\rho` and :math:`F_0` of the node.
    start_degree : int
        :math:`L`, the degree where the backward run starts.
    norm, ratio_norm : (N + 1,) arrays
        As in :func:`_forward_recurrence_node`.
    N : int
        Highest degree.
    moments, ratios : (N + 1,) complex arrays
        Rows of the output; overwritten with :math:`b_\ell` and :math:`R_\ell`.
    """
    # 2. r_(l-1) = l / ((2l+1) z - (l+1) r_l), from r_L = rho (1 - 1/(2 (L+1)))
    ratio = rho * (1 - 0.5 / (start_degree + 1))
    for ell in range(start_degree, 0, -1):
        ratio = ell / ((2 * ell + 1) * z - (ell + 1) * ratio)
        if ell <= N + 1:
            ratios[ell - 1] = ratio
    # 2. F_l = F_0 prod_{j<l} r_j; 3. normalisation of b_l and R_l
    product = 1.0 + 0.0j
    for ell in range(N + 1):
        moments[ell] = f0 * product * norm[ell]
        product *= ratios[ell]
        ratios[ell] *= ratio_norm[ell]


# Hot loop: 2000 nodes at N = 96 (table builds) take 3.9-4.9 ms, 1.3-1.5 times
# less than free_moments_numpy (PYTHONPATH=src python scripts/time_green_kernels.py,
# on a loaded 14-core Mac, 2026-12-12).
@njit(cache=True, fastmath=False)
def _free_moments_per_node(k_per_m, z, rho, f0, backward, start_degree, norm, ratio_norm, N):
    r"""Steps 1-3 for every node with :math:`k > 0`. No thread pool.

    Parameters
    ----------
    k_per_m : (K,) array
        :math:`k`, 1/m.
    z, rho, f0 : (K,) complex arrays
        :math:`z`, :math:`\rho` and :math:`F_0` of the nodes.
    backward : (K,) bool array
        True where step 2 is used, False where step 1 is used.
    start_degree : (K,) int array
        :math:`L` of the backward nodes; not read for the forward nodes.
    norm, ratio_norm : (N + 1,) arrays
        :math:`\sqrt{(2\ell+1)/2}` and :math:`\sqrt{(2\ell+3)/(2\ell+1)}`.
    N : int
        Highest degree.

    Returns
    -------
    moments, ratios : (K, N + 1) complex arrays
        :math:`b_\ell` and :math:`R_\ell`.
    """
    count = len(k_per_m)
    moments = np.empty((count, N + 1), np.complex128)
    ratios = np.empty((count, N + 1), np.complex128)
    for i in range(count):
        if backward[i]:
            _backward_recurrence_node(z[i], rho[i], f0[i], start_degree[i], norm, ratio_norm, N,
                                      moments[i], ratios[i])
        else:
            _forward_recurrence_node(k_per_m[i], z[i], f0[i], norm, ratio_norm, N,
                                     moments[i], ratios[i])
    return moments, ratios


def free_moments_numba(k_per_m: np.ndarray, d0_per_m: complex, N: int) -> FreeMoments:
    r"""Free moments :math:`b_\ell` and ratios :math:`R_\ell`, :math:`\ell = 0..N`.

    Parameters
    ----------
    k_per_m : (K,) array
        Wave numbers :math:`k \ge 0`, 1/m, already checked by
        :func:`lighthit.angular.free_moments_and_ratios`.
    d0_per_m : complex
        :math:`d_0`, Re :math:`d_0 > 0`, 1/m.
    N : int
        Highest degree.

    Returns
    -------
    lighthit.angular.FreeMoments
        ``moments`` and ``ratios``, (K, N + 1) complex arrays in Fortran
        order. At :math:`k = 0` only :math:`b_0 = \sqrt2/d_0` is nonzero.

    Example
    -------
    :math:`b_0 = \sqrt2/d_0` at :math:`k = 0` and
    :math:`\sqrt2\arctan(k/d_0)/k` at :math:`k > 0`:

    >>> free = free_moments_numba(np.array([0.0, 0.5]), 0.1 + 0j, 3)
    >>> free.moments[:, 0].real.round(6).tolist()
    [14.142136, 3.884564]
    >>> float(2 ** 0.5 * np.arctan(5.0) / 0.5)
    3.884563982374504
    """
    start = free_recurrence(k_per_m, d0_per_m, N)
    moments, ratios, positive = start.moments, start.ratios, start.positive
    if not np.any(positive):
        return FreeMoments(moments, ratios)
    # the branch rule of step 1, evaluated once for the start degrees and the kernel
    backward = start.eta * (N + 3) >= FORWARD_DECAY_LIMIT
    start_degree = np.zeros(len(start.eta), dtype=np.int64)
    start_degree[backward] = miller_start_degree(start.eta[backward], N).astype(np.int64)
    norms = legendre_norms(N)
    moments[positive], ratios[positive] = _free_moments_per_node(
        k_per_m=start.k_per_m, z=start.z, rho=start.rho, f0=start.f0, backward=backward,
        start_degree=start_degree, norm=norms.moment, ratio_norm=norms.ratio, N=N)
    return FreeMoments(moments, ratios)
