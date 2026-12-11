r"""Compiled free moments of the angular system, one :math:`k` node at a time.

Why
---
The free moments :math:`b_\ell` and ratios :math:`R_\ell` of
:func:`lighthit.angular.free_moments_and_ratios` are a recurrence over the
degree for every wave number. Compiled, each node runs its own scalar
recurrence without the batch bookkeeping of the NumPy version. The formulas,
branch rule and start depths are those of :mod:`lighthit.angular` (steps 4 of
its docstring); ``tests/test_angular_numba.py`` checks this kernel against
the NumPy version (:func:`lighthit.angular.free_moments_numpy`).

This module is imported only when the ``numba`` backend is selected.

Method
------
For every node with :math:`k > 0`:

1. If :math:`\eta\,(N+3) <` :data:`~lighthit.angular.FORWARD_DECAY_LIMIT`:
   forward recurrence
   :math:`F_{\ell+1} = ((2\ell+1)\, z F_\ell - \ell F_{\ell-1})/(\ell+1)`
   from :math:`F_0` and :math:`F_1 = z F_0 + 2/(ik)`.
2. Otherwise: backward recurrence of the ratio
   :math:`F_\ell/F_{\ell-1} = \ell/((2\ell+1) z - (\ell+1) F_{\ell+1}/F_\ell)`
   from :math:`N + 1 + \max(32, \lceil 28/\eta\rceil)`, then
   :math:`F_\ell = F_0 \prod R`.
3. Normalisation :math:`b_\ell = \sqrt{(2\ell+1)/2}\,F_\ell`,
   :math:`R_\ell = \sqrt{(2\ell+3)/(2\ell+1)}\,F_{\ell+1}/F_\ell`.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .angular import (FORWARD_DECAY_LIMIT, MILLER_DAMPING, MILLER_MIN_EXTRA, FreeMoments,
                      minimal_solution_decay)


# Hot loop: 1200 nodes of the default point solver at N = 160 take about 10 ms,
# as long as free_moments_numpy
# (timeit of free_moments_numba on a loaded 14-core Mac, 2026-12-12).
@njit(cache=True, fastmath=False)
def _nodewise(k_per_m, z, rho, eta, f0, norm, ratio_norm, N):
    """Steps 1-3 for every node; arrays of shape (K, N + 1). No thread pool."""
    count = len(k_per_m)
    moments = np.empty((count, N + 1), np.complex128)
    ratios = np.empty((count, N + 1), np.complex128)
    for i in range(count):
        if eta[i] * (N + 3) < FORWARD_DECAY_LIMIT:
            # 1. forward recurrence
            previous = f0[i]
            current = z[i] * previous + 2 / (1j * k_per_m[i])
            moments[i, 0] = previous * norm[0]
            ratios[i, 0] = (current / previous) * ratio_norm[0]
            for ell in range(1, N + 1):
                following = ((2 * ell + 1) * z[i] * current - ell * previous) / (ell + 1)
                moments[i, ell] = current * norm[ell]
                ratios[i, ell] = (following / current) * ratio_norm[ell]
                previous, current = current, following
        else:
            # 2. backward recurrence of the ratios from the node's own start
            top = N + 1 + max(MILLER_MIN_EXTRA, int(np.ceil(MILLER_DAMPING / eta[i])))
            ratio = rho[i] * (1 - 0.5 / (top + 1))
            for ell in range(top, 0, -1):
                ratio = ell / ((2 * ell + 1) * z[i] - (ell + 1) * ratio)
                if ell <= N + 1:
                    ratios[i, ell - 1] = ratio
            # 3. moments as products of the ratios, then normalised ratios
            product = 1.0 + 0.0j
            for ell in range(N + 1):
                moments[i, ell] = f0[i] * product * norm[ell]
                product *= ratios[i, ell]
                ratios[i, ell] *= ratio_norm[ell]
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
    moments = np.zeros((len(k_per_m), N + 1), dtype=complex, order="F")
    ratios = np.zeros_like(moments, order="F")
    positive = k_per_m > 0
    moments[~positive, 0] = np.sqrt(2) / d0_per_m
    if not np.any(positive):
        return FreeMoments(moments, ratios)
    k_positive_per_m = k_per_m[positive]
    z = 1j * d0_per_m / k_positive_per_m
    rho, eta = minimal_solution_decay(z)
    f0 = 2 * np.arctan(k_positive_per_m / d0_per_m) / k_positive_per_m
    ell = np.arange(N + 1)
    norm = np.sqrt((2 * ell + 1) / 2)
    ratio_norm = np.sqrt((2 * ell + 3) / (2 * ell + 1))
    # the compiled kernel takes positional arguments (its fastest dispatch)
    moments[positive], ratios[positive] = _nodewise(k_positive_per_m, z, rho, eta, f0,
                                                    norm, ratio_norm, N)
    return FreeMoments(moments, ratios)
