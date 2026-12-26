r"""Compiled loop of the cone line: the light of one wavelength band at every OM.

Why
---
The nodes of :mod:`lighthit.muon.cone_line` serve all optical modules (OMs) of
a band. For every OM and node the loop finds the piece of the track at the
node and adds its light.

Notation
--------
The symbols are those of :mod:`lighthit.muon.cone_line`. In the code:

===============================  =============================  ==========
symbol                           name in the code               unit
===============================  =============================  ==========
:math:`\rho_\perp`               ``across_m``                   m
:math:`z - z_{OM}`               ``z_m``, the point of the      m
                                 track from the OM
:math:`r,\ s,\ \rho`             ``r_m``, ``s_m``, ``rho_m``    m
:math:`L`                        ``path_m``, path in the water  m
:math:`N'_b`                     ``photons_per_m``              1/m
:math:`\mu_{s,b},\ \mu_{t,b}`    ``mus_per_m``, ``mut_per_m``   1/m
===============================  =============================  ==========

Method
------
:func:`add_band`, for every OM on its own thread and every node:

1. the point of the track, :math:`z - z_{OM} = -\rho_\perp\cot\theta`, and
   the piece that shines there, if there is one;
2. the triangle source - scattering point - OM; a node hidden by the glass or
   deeper than :data:`LARGEST_DEPTH` is left out;
3. the light :math:`N'_b\,w\,a(c)\,\kappa(\rho)\,e^{-\mu_{t,b}L}`, with the
   weight :math:`w` of the node;
4. the time bin of :math:`t(z) + L/v_b`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from .._jit import njit, prange

from .line_light import (LineOrder1, LineReceivers, glass_solid_angle, hidden_by_glass, path_in_water,
                         polynomial_acceptance)

if TYPE_CHECKING:
    from .._ring_light_numba import Clock

#: Optical depth beyond which the light of a node is left out, e\ :sup:`-40`.
LARGEST_DEPTH = 40.


class ConeNodes(NamedTuple):
    """Nodes of the two charts for one Cherenkov angle (steps 2-4).

    Distances are in units of :math:`\\rho_\\perp` or :math:`r`; the frame is
    (from the track to the OM, normal, along the track).
    """

    distance: np.ndarray     #: r / rho_perp = 1 / sin(theta), (K,)
    behind: np.ndarray       #: (z_OM - z) / rho_perp = cot(theta), (K,)
    before: np.ndarray       #: s / r, (K,)
    after: np.ndarray        #: rho / r, (K,)
    cos_gamma: np.ndarray    #: (K,)
    sin_gamma: np.ndarray    #: (K,)
    arrival: np.ndarray      #: direction of the photon at the OM, (K, 3)
    weight: np.ndarray       #: weight without the light, the extinction and the OM, (K,)


class TracksAtOMs(NamedTuple):
    """The line of every OM and the P pieces of all lines, those of OM j at ``first[j]:first[j + 1]``."""

    across_m: np.ndarray         #: distance of the OM from its line, (J,), m
    look: np.ndarray             #: look of the OM in the frame of the nodes, (J, 3)
    first: np.ndarray            #: offsets of the pieces, (J + 1,)
    low_m: np.ndarray            #: start of a piece along the line from the OM, increasing for one OM, (P,), m
    high_m: np.ndarray           #: its end, (P,), m
    c0_per_m: np.ndarray         #: light coefficient c0 per metre of the line, (P,)
    c2_per_m: np.ndarray         #: light coefficient c2 per metre of the line, (P,)
    start_ns: np.ndarray         #: time at the start from the clock origin of the OM, (P,), ns
    pace_ns_per_m: np.ndarray    #: time per metre of the line, (P,)


class ConeBand(NamedTuple):
    """Spectrum and optics of one wavelength band."""

    s0w: float               #: weight of c0, 1/nm (:func:`lighthit.prompt.spectral_tables`)
    s2w: float               #: weight of c2, 1/nm
    mus_per_m: float         #: scattering, 1/m
    mut_per_m: float         #: extinction, 1/m
    speed_m_per_ns: float    #: group speed, m/ns


@njit(cache=True, nogil=True, parallel=True)
def add_band(light: LineOrder1, tracks: TracksAtOMs, nodes: ConeNodes, receivers: LineReceivers, band: ConeBand,
             clock: Clock) -> None:
    """Add the charge and the time bins of one band to ``light``, one OM per thread.

    Parameters
    ----------
    light : lighthit.muon.line_light.LineOrder1
        Sums over the bands, changed in place.
    tracks, nodes, receivers, band, clock
        The lines of the OMs, the nodes of the band, the OMs, the band and
        the time bins. The origins of the clock are already in
        ``tracks.start_ns``.

    Example
    -------
    :func:`lighthit.muon.cone_line.cone_line_order1` prepares the arguments and shows a call.
    """
    # numba loses in-place sums to a field of a named tuple inside prange
    charge_pe = light.charge_pe
    bins_pe = light.bins_pe
    for j in prange(len(tracks.across_m)):
        first = tracks.first[j]
        starts_m = tracks.low_m[first:tracks.first[j + 1]]
        total = 0.
        for k in range(len(nodes.weight)):
            # the point of the track from the OM along the line and its piece
            z_m = -tracks.across_m[j] * nodes.behind[k]
            piece = np.searchsorted(starts_m, z_m, side="right") - 1
            if piece < 0 or z_m >= tracks.high_m[first + piece]:
                continue
            piece += first

            # the triangle
            r_m = tracks.across_m[j] * nodes.distance[k]
            s_m = r_m * nodes.before[k]
            rho_m = r_m * nodes.after[k]
            path_m = path_in_water(s_m, rho_m, receivers.radius_m)
            if band.mut_per_m * path_m > LARGEST_DEPTH:
                continue
            if hidden_by_glass(r_m=r_m, s_m=s_m, rho_m=rho_m, cos_gamma=nodes.cos_gamma[k],
                               sin_gamma=nodes.sin_gamma[k], radius_m=receivers.radius_m):
                continue

            # the light of the node at the OM
            cosine = (tracks.look[j, 0] * nodes.arrival[k, 0] + tracks.look[j, 1] * nodes.arrival[k, 1]
                      + tracks.look[j, 2] * nodes.arrival[k, 2])
            photons_per_m = max(band.s0w * tracks.c0_per_m[piece] + band.s2w * tracks.c2_per_m[piece], 0.)
            value = (photons_per_m * nodes.weight[k] * polynomial_acceptance(receivers.acceptance, cosine)
                     * glass_solid_angle(rho_m, receivers.radius_m) * np.exp(-band.mut_per_m * path_m))
            total += value

            # its time bin
            emitted_ns = tracks.start_ns[piece] + tracks.pace_ns_per_m[piece] * (z_m - tracks.low_m[piece])
            time_ns = emitted_ns + path_m / band.speed_m_per_ns
            column = int(np.floor((time_ns - clock.first_edge_ns) / clock.bin_width_ns))
            if 0 <= column < clock.bins:
                bins_pe[j, column] += value * receivers.area_m2[j] * band.mus_per_m
        charge_pe[j] += total * receivers.area_m2[j] * band.mus_per_m
