r"""Earliest arrival of the Cherenkov light of a straight track at a receiver.

Why
---
The time bins of a receiver start at the earliest time any light of a source
can reach it; for a straight track of constant velocity (a muon,
:class:`lighthit.sources.CherenkovTrack`) this time has a closed form. It is
a time origin, not a detector timing response.

Notation
--------
=================  ========================  ============================================
symbol             name in the code          meaning, unit
=================  ========================  ============================================
:math:`t_0`        ``time_ns``               time at the start of the track, ns
:math:`L`          ``length_m``              length of the track, m
:math:`\beta`      ``beta``                  velocity v/c
:math:`n_g`        ``group_index``           group index
:math:`a`          ``along``                 receiver coordinate along the track, m
:math:`b`          ``impact``                receiver distance from the track line, m
:math:`r`          ``ratio``                 :math:`1/(\beta n_g)`
:math:`\ell^*`     ``emission_distance``     emission point of the earliest light, m
:math:`c`          ``C_VACUUM_M_PER_NS``     speed of light, m/ns
=================  ========================  ============================================

Method
------
1. **Receiver in the frame of the track.** :math:`a` along the track from
   its start and :math:`b` from its line.
2. **Stationary point.** Light emitted at the distance :math:`\ell` along
   the track reaches the receiver at

   .. math::
       T(\ell) = t_0 + \frac{\ell}{\beta c}
           + \frac{n_g}{c}\sqrt{b^2 + (a - \ell)^2} .

   :math:`T'(\ell) = 0` gives
   :math:`(a - \ell)/\sqrt{b^2 + (a - \ell)^2} = r`, so

   .. math::
       \ell^* = a - \frac{b\, r}{\sqrt{1 - r^2}},

   clipped to :math:`[0, L]`. For :math:`r \ge 1` (:math:`\beta n_g \le 1`)
   :math:`T'(\ell) \ge (1/\beta - n_g)/c \ge 0`: the earliest light leaves
   the start, :math:`\ell^* = 0`.
3. **Arrival.** :math:`T(\ell^*)`.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .constants import C_VACUUM_M_PER_NS

__all__ = ["earliest_arrival_ns"]


def earliest_arrival_ns(*, start_m: ArrayLike, direction: ArrayLike, length_m: float,
                        beta: float, time_ns: float, receiver_positions_m: ArrayLike,
                        group_index: float) -> np.ndarray:
    r"""Earliest time :math:`T(\ell^*)` at which light of a track can reach each receiver.

    Steps 1-3 of the module docstring.

    Parameters
    ----------
    start_m : (3,) array
        Start of the track, m.
    direction : (3,) array
        Unit direction of the track.
    length_m : float
        :math:`L`, m.
    beta : float
        :math:`\beta`, finite and positive.
    time_ns : float
        :math:`t_0`, ns.
    receiver_positions_m : (R, 3) array
        Receivers, m.
    group_index : float
        :math:`n_g`, finite and positive.

    Returns
    -------
    (R,) array
        :math:`T(\ell^*)`, ns.

    Example
    -------
    A receiver on the line of a track of 1 m, 10 m after its end: the light
    leaves the end, :math:`T = 1/c + 10/c`:

    >>> earliest_arrival_ns(start_m=[0.0, 0.0, 0.0], direction=[0.0, 0.0, 1.0], length_m=1.0,
    ...                     beta=1.0, time_ns=0.0, receiver_positions_m=[[0.0, 0.0, 11.0]],
    ...                     group_index=1.0).round(6).tolist()
    [36.69205]
    """
    receivers = np.atleast_2d(np.asarray(receiver_positions_m, float))
    if (receivers.ndim != 2 or receivers.shape[1] != 3
            or not np.isfinite(receivers).all()):
        raise ValueError("receiver_positions_m must be finite (N,3)")
    if (not np.isfinite(group_index) or group_index <= 0
            or not np.isfinite(beta) or beta <= 0):
        raise ValueError("group_index and beta must be finite and positive")
    direction = np.asarray(direction, float)
    start = np.asarray(start_m, float)

    # 1. coordinate a along the track and distance b from its line
    relative = receivers - start[None, :]
    along = relative @ direction
    transverse = relative - along[:, None] * direction
    impact = np.linalg.norm(transverse, axis=1)

    # 2. stationary point l* = a - b r / sqrt(1 - r^2), r = 1/(beta n_g), clipped to the track
    ratio = 1.0 / (beta * float(group_index))
    if ratio >= 1.0:
        emission_distance = np.zeros(len(receivers))
    else:
        stationary = along - impact * ratio / np.sqrt(1.0 - ratio ** 2)
        emission_distance = np.clip(stationary, 0.0, float(length_m))

    # 3. T(l*) = t0 + l*/(beta c) + n_g |y - x(l*)| / c
    distance = np.sqrt(impact ** 2 + (along - emission_distance) ** 2)
    return (time_ns + emission_distance / (beta * C_VACUUM_M_PER_NS)
            + distance * float(group_index) / C_VACUUM_M_PER_NS)
