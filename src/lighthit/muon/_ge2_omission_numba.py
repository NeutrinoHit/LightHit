r"""Compiled choice of the packet-OM pairs that spend the omission budget.

Why
---
A 10 TeV muon has thousands of secondary packets and every OM has its own
budget, so the choice is a loop over all packet-OM pairs. The method is in
:mod:`lighthit.muon.ge2_omission`; here is its step 4.

Notation
--------
============================  ==================  =====================================================
symbol                        name in the code    meaning, unit
============================  ==================  =====================================================
:math:`\widehat Q_{pd}`       ``charge_pe``       predicted charge of packet :math:`p` at OM :math:`d`
:math:`C_p`                   ``cost``            points of the source of packet :math:`p`
:math:`B_d`                   ``budget_pe``       charge that OM :math:`d` may omit, with the safety
                                                  factor, pe
:math:`s`                     ``safety``          safety factor of the prediction
============================  ==================  =====================================================

Method
------
At each OM the candidate packets are visited in decreasing order of
:math:`C_p/(s|\widehat Q_{pd}|)`, the work saved per charge spent. A packet is
omitted when :math:`u + s|\widehat Q_{pd}| \le B_d`, with :math:`u` the charge
spent so far; one that does not fit is passed over and the next one is tried.

See docs/muon-secondaries.md.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .._jit import njit

CHARGE_FLOOR_PE = 1e-300
r"""Floor of :math:`s|\widehat Q_{pd}|` in the order of the packets, pe.

A packet with zero predicted charge gets the largest ratio (omitted first, at
no cost to the budget) instead of a division by zero. The floor is far above
the smallest normal float64 number, :math:`2.2\times10^{-308}`.
"""


class PredictedPairs(NamedTuple):
    """Predicted charge of the packets and what their omission saves, one row per packet (``P``)."""

    charge_pe: np.ndarray      #: :math:`\widehat Q_{pd}`, (P, D), pe
    candidate: np.ndarray      #: pairs that may be omitted, (P, D), bool
    cost: np.ndarray           #: :math:`C_p`, (P,)


class OmittedPairs(NamedTuple):
    """The pairs left out of the calculation."""

    omitted: np.ndarray        #: omitted pairs, (P, D), bool
    charge_pe: np.ndarray      #: their predicted charge :math:`\sum_p|\widehat Q_{pd}|`, (D,), pe


@njit(cache=True)
def cheapest_omission(pairs: PredictedPairs, budget_pe: np.ndarray, safety: float) -> OmittedPairs:
    r"""Omit candidates in decreasing order of work saved per predicted charge.

    Parameters
    ----------
    pairs : PredictedPairs
        Prediction, candidates and cost.
    budget_pe : (D,) array
        :math:`B_d`, pe; an OM with :math:`B_d \le 0` omits nothing.
    safety : float
        :math:`s`.

    Returns
    -------
    OmittedPairs

    Example
    -------
    Two packets at one OM, :math:`s = 1`. Packet 0 carries 1 pe at cost 10
    (ratio 10), packet 1 carries 2 pe at cost 10 (ratio 5). With a budget of
    2.5 pe packet 0 is omitted first and packet 1 does not fit
    (:math:`1 + 2 > 2.5`):

    >>> pairs = PredictedPairs(np.array([[1.], [2.]]), np.ones((2, 1), np.bool_), np.array([10., 10.]))
    >>> result = cheapest_omission.py_func(pairs, np.array([2.5]), 1.)
    >>> result.omitted.tolist(), result.charge_pe.tolist()
    ([[True], [False]], [1.0])
    """
    packets, oms = pairs.charge_pe.shape
    omitted = np.zeros((packets, oms), np.bool_)
    omitted_pe = np.zeros(oms)
    for d in range(oms):
        if not budget_pe[d] > 0:
            continue
        rows = np.flatnonzero(pairs.candidate[:, d])

        # Work saved per charge spent; equal ratios keep the order of the packets.
        ratio = np.empty(len(rows))
        for k in range(len(rows)):
            charge_pe = safety * abs(pairs.charge_pe[rows[k], d])
            ratio[k] = pairs.cost[rows[k]] / max(charge_pe, CHARGE_FLOOR_PE)

        # Spend the budget of the OM.
        spent_pe = 0.
        for k in np.argsort(-ratio, kind='mergesort'):
            charge_pe = safety * abs(pairs.charge_pe[rows[k], d])
            if spent_pe + charge_pe <= budget_pe[d]:
                spent_pe += charge_pe
                omitted[rows[k], d] = True
        omitted_pe[d] = spent_pe / safety
    return OmittedPairs(omitted, omitted_pe)
