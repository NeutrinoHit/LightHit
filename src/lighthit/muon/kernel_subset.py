"""The transport kernel of some of the optical modules (OMs).

Why
---
The OMs of an event are computed in batches, and a direct integral runs at one
OM. Both need the same medium and settings with fewer OMs.

Notation
--------
=================  ==================  ==========================
quantity           name in the code    meaning
=================  ==================  ==========================
OM numbers         ``ids``             positions in the detector
=================  ==================  ==========================

Method
------
:func:`subset_kernel` makes a shallow copy of the kernel, which shares the
medium and the tables, and gives it the subset of the detector. See docs/muon-route.md.
"""
from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..transport import TransportKernel


def subset_kernel(kernel: TransportKernel, ids: Sequence[int] | np.ndarray) -> TransportKernel:
    """Restrict a shallow kernel copy to the specified OMs; the optical tables are shared.

    Parameters
    ----------
    kernel : TransportKernel
        Shared medium and solver settings.
    ids : (M,) integers
        Receiver indices in output order.

    Returns
    -------
    TransportKernel
        The same optical model on M receivers.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[1., 0., 0.], [2., 0., 0.]])
    >>> subset_kernel(kernel, [1]).detector.positions_m.tolist()
    [[2.0, 0.0, 0.0]]
    """
    local = copy(kernel)
    local.detector = kernel.detector.subset(np.asarray(ids, int))
    return local
