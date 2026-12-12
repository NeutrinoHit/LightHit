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
   from :math:`N + 1 + \max(32, \lceil 28/\eta\rceil)`
   (:func:`lighthit.angular.miller_start_degree`), then
   :math:`F_\ell = F_0 \prod R`.
3. Normalisation :math:`b_\ell = \sqrt{(2\ell+1)/2}\,F_\ell`,
   :math:`R_\ell = \sqrt{(2\ell+3)/(2\ell+1)}\,F_{\ell+1}/F_\ell`.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .angular import (FORWARD_DECAY_LIMIT, FreeMoments, free_recurrence, legendre_norms,
                      miller_start_degree)


# Hot loop: 2000 nodes at N = 96 (table builds) take 3.9-4.9 ms, 1.3-1.5 times
# less than free_moments_numpy (PYTHONPATH=src python scripts/time_green_kernels.py,
# on a loaded 14-core Mac, 2026-12-12).
@njit(cache=True, fastmath=False)
def _nodewise(k_per_m, z, rho, eta, f0, start_degree, norm, ratio_norm, N):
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
            top = start_degree[i]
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
    start = free_recurrence(k_per_m, d0_per_m, N)
    moments, ratios, positive = start.moments, start.ratios, start.positive
    if not np.any(positive):
        return FreeMoments(moments, ratios)
    backward = start.eta * (N + 3) >= FORWARD_DECAY_LIMIT
    start_degree = np.zeros(len(start.eta), dtype=np.int64)
    start_degree[backward] = miller_start_degree(start.eta[backward], N).astype(np.int64)
    norms = legendre_norms(N)
    # the compiled kernel takes positional arguments (its fastest dispatch)
    moments[positive], ratios[positive] = _nodewise(start.k_per_m, start.z, start.rho, start.eta,
                                                    start.f0, start_degree, norms.moment,
                                                    norms.ratio, N)
    return FreeMoments(moments, ratios)
