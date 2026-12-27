r"""The prepared band fold of the point kernels, checked against the kernel that reads it.

Why
---
The point kernels of orders :math:`\ge 2` are tabulated at every wavelength
node. A *band fold* (:mod:`lighthit.band_fold`) represents their sum over the
nodes by a few node bands, so an element whose velocity the fold represents
costs three bands instead of 32. The fold is prepared once for one receiver
boundary, frequency grid, wavelength quadrature and medium; with any other it
would give a wrong charge. This module decides whether a prepared fold may be
used. The muon's own track and its secondaries share the decision.

Notation
--------
=====================  ==================================  =====================================
symbol                 name in the code                    meaning, unit
=====================  ==================================  =====================================
:math:`\beta`          ``beta``                            velocity divided by :math:`c`
:math:`\rho(\beta)`    :meth:`PreparedFold.residual`       relative column residual of the fold
:math:`\omega`         ``bundle["omega"]``                 angular frequency, rad/ns
=====================  ==================================  =====================================

Method
------
1. Load the folded kernels (:func:`lighthit.band_fold.load_folded`).
2. Accept them (:func:`prepared_fold`) when they were made for the receiver
   boundary of the kernel, for the frequencies, angular degree and
   subdivision of its full-band kernels and for its wavelength nodes.
3. Recompute the fold for the medium and the detector of the kernel; the same
   optics give the same worst residual over the design range of velocities.
4. An element uses the fold when :math:`\rho(\beta)`, linear between the
   velocities of the fold, is within the tolerance of the caller.

A fold that fails a check is left aside, every wavelength node is applied and
``PreparedFold.reason`` says why. See docs/computation.md, "the band fold
contract".
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..band_fold import BandFold
    from ..transport import TransportKernel

FREQUENCY_ATOL_PER_NS = 1e-12
"""Agreement of the frequency grid of the fold with the full-band kernels, rad/ns.

It absorbs the float64 round-off of values written to and read from the fold
file; a grid that differs by more is another grid.
"""

RESIDUAL_RTOL = 1e-9
"""Relative agreement of the recomputed worst residual with the stored one: round-off of the stored value."""


@dataclass(frozen=True)
class PreparedFold:
    """The folded kernels and their band fold, or the reason they are not used.

    Attributes
    ----------
    bundle : dict or None
        Folded point kernels; None when the fold cannot be used.
    fold : BandFold or None
        Node bands and residual; None exactly when ``bundle`` is None.
    reason : str or None
        Why the fold is not used; None when it is, or when it was not asked for.
    """

    bundle: dict | None = None
    fold: BandFold | None = None
    reason: str | None = None

    def residual(self, beta: np.ndarray) -> np.ndarray:
        r"""Residual :math:`\rho(\beta)` of the fold, linear between its velocities.

        Parameters
        ----------
        beta : array_like
            Velocities divided by :math:`c`.

        Returns
        -------
        ndarray
            Relative residual, the shape of ``beta``; infinite without a fold.

        Example
        -------
        >>> from types import SimpleNamespace
        >>> fold = SimpleNamespace(residual_beta=np.array([1., .8]), residual=np.array([0., .02]))
        >>> PreparedFold(bundle={}, fold=fold).residual(np.array([.9])).round(12).tolist()
        [0.01]
        >>> PreparedFold().residual(np.array([.9])).tolist()
        [inf]
        """
        if self.fold is None:
            return np.full(np.shape(beta), np.inf)
        order = np.argsort(self.fold.residual_beta)
        return np.interp(beta, self.fold.residual_beta[order], self.fold.residual[order])

    def node_rows(self, values: np.ndarray) -> np.ndarray | None:
        """Rows of ``values`` (one per wavelength node) at the node bands of the fold, None without a fold."""
        if self.fold is None:
            return None
        return np.ascontiguousarray(values[list(self.fold.bands)])


def prepared_fold(kernel: TransportKernel, directory: str | Path | None, bundle: dict) -> PreparedFold:
    """The fold of ``directory`` if it was made for these kernels, else the reason against it.

    Parameters
    ----------
    kernel : TransportKernel
        Receiver boundary, medium, detector and wavelength nodes.
    directory : str, Path or None
        Prepared band fold, when there is one.
    bundle : dict
        Full-band kernels: frequencies, angular degree and subdivision.

    Returns
    -------
    PreparedFold

    Example
    -------
    >>> prepared_fold(None, None, {}).reason
    'no prepared band fold'
    """
    from ..band_fold import BandFold, load_folded

    if directory is None:
        return PreparedFold(reason='no prepared band fold')

    # 1. Folded kernels, mapped from the file.
    prepared = load_folded(directory)
    bands = [int(band) for band in prepared['band_fold']['bands']]

    # 2. The same boundary, frequencies, angular grid and wavelength nodes.
    if not kernel.bundle_matches(prepared):
        return PreparedFold(reason='folded for another receiver boundary')
    if not _same_grid(prepared, bundle):
        return PreparedFold(reason='folded for other frequencies, degree or subdivision')
    if max(bands) >= len(kernel.wavelength.wavelength_nm):
        return PreparedFold(reason='folded for other wavelength nodes')

    # 3. The same optics give the same worst residual.
    fold = BandFold.of(kernel, rank=len(bands), bands=bands)
    stored = prepared['band_fold']['worst_residual_design']
    if not np.isclose(fold.metadata()['worst_residual_design'], stored, rtol=RESIDUAL_RTOL, atol=0):
        return PreparedFold(reason='folded for another medium or detector')
    return PreparedFold(bundle=prepared, fold=fold)


def _same_grid(prepared: dict, bundle: dict) -> bool:
    """Whether the fold has the frequencies and the angular degree of the full kernels, without subdivision."""
    return (prepared['omega'].shape == bundle['omega'].shape
            and np.allclose(prepared['omega'], bundle['omega'], rtol=0, atol=FREQUENCY_ATOL_PER_NS)
            and int(prepared['degree']) == int(bundle['degree'])
            and int(prepared.get('subdivide', 1)) == 1)
