r"""Straight pieces of a muon track, seen from an optical module (OM).

Why
---
The response of a straight piece depends on the OM only through the axial
distance, the impact and the direction in which the OM looks in the frame of the
piece. This module cuts the pieces, keeps their light and clock, and gives those
coordinates.

Notation
--------
========================  ===========================  ================================================
symbol                    name in the code             meaning, unit
========================  ===========================  ================================================
:math:`\hat a,\ L`        ``direction``, ``length_m``  direction and length of a piece, m
:math:`\vec r_0`          ``start_m``                  start of a piece, m
:math:`z,\ \rho`          ``z_m``, ``rho_m``           axial projection and impact of the OM, m
:math:`s`                 ``low_m``, ``high_m``        distance from the start of the piece, m
:math:`u = z - s`         ``low_m``, ``high_m``        distance before the closest point, m
:math:`\alpha`            ``clock_ns_per_m``           clock :math:`(t_{end} - t_{start})/L`, ns/m
:math:`c_0'`              ``density``                  :math:`c_0/L`, photons nm/m
:math:`\Delta\theta`      ``cone_rad``                 largest change of the Cherenkov angle from
                                                       :math:`\beta = 1` over the spectrum, rad
========================  ===========================  ================================================

Method
------
1. :class:`TrackPieces` holds what no OM changes: the clock, the light per metre
   and how far the cone is from that of :math:`\beta = 1`.
2. :func:`piece_frame` resolves the OM at :math:`\vec r` along and across the axis,

   .. math::
       z = (\vec r - \vec r_0)\cdot\hat a, \qquad
       \rho = |\vec r - \vec r_0 - z\hat a| .

3. :func:`split_source` cuts a piece to :math:`[s_1, s_2]` and keeps its clock and
   its light per metre.

See docs/muon-primary-transport.md.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..sources import SpectralLightElements
from .first_time_beta import PHYSICAL_RTOL
from .primary_limits import LIMITS


@dataclass(frozen=True)
class TrackPieces:
    r"""The straight pieces of the track and their properties that no OM changes, arrays of length N.

    Attributes
    ----------
    elements : SpectralLightElements
        The pieces.
    clock_ns_per_m, density : (N,) arrays
        :math:`\alpha`, ns/m, and :math:`c_0'`, photons nm/m.
    cone_rad : (N,) array
        :math:`\Delta\theta`, rad; infinite when the cone is closed at some node.
    one_particle : (N,) bool array
        :func:`of_one_particle`.
    relativistic : (N,) bool array
        :math:`|1 - \beta| \le` ``LIMITS.beta_gap``.
    """
    elements: SpectralLightElements
    clock_ns_per_m: np.ndarray
    density: np.ndarray
    cone_rad: np.ndarray
    one_particle: np.ndarray
    relativistic: np.ndarray

    def __len__(self) -> int:
        """Number of pieces."""
        return len(self.elements)

    @classmethod
    def of(cls, elements: SpectralLightElements, phase_index: np.ndarray) -> TrackPieces:
        r"""Properties of the pieces for the phase indices :math:`n` of the medium.

        .. math::
            \alpha = \frac{t_{end} - t_{start}}{L}, \quad c_0' = \frac{c_0}{L}, \quad
            \Delta\theta = \max_n\left|\arccos\frac{1}{\beta n} - \arccos\frac{1}{n}\right| .

        Example
        -------
        >>> from lighthit.muon.primary_polyline import example_track
        >>> track = TrackPieces.of(example_track(), np.array([1.35]))
        >>> track.relativistic.tolist(), track.cone_rad.tolist()
        ([True, True, True, True], [0.0, 0.0, 0.0, 0.0])
        """
        product = elements.beta[:, None] * phase_index[None, :]
        angles = np.arccos(np.clip(1 / product, -1, 1))
        cone_rad = np.max(abs(angles - np.arccos(1 / phase_index)[None, :]), axis=1)
        cone_rad[~np.all(product > 1, axis=1)] = np.inf
        return cls(elements=elements, clock_ns_per_m=(elements.end_ns - elements.start_ns) / elements.length_m,
                   density=elements.coefficient0 / elements.length_m, cone_rad=cone_rad,
                   one_particle=of_one_particle(elements),
                   relativistic=abs(elements.beta - 1) <= LIMITS.beta_gap)


def of_one_particle(pieces: SpectralLightElements) -> np.ndarray:
    r"""True for pieces of one particle at one speed: :math:`-c_2\beta^2 = c_0` (the beta modes need it).

    The Frank-Tamm yield of a charge-one particle is
    :math:`dN/dx \propto 1 - 1/(\beta^2 n^2) = c_0 + c_2/n^2` with
    :math:`c_0 = K` and :math:`c_2 = -K/\beta^2`, so
    :math:`-c_2\beta^2 = c_0` holds for one particle of speed :math:`\beta`
    and fails for merged or rescaled pieces. Compared with the relative
    tolerance :data:`~lighthit.muon.first_time_beta.PHYSICAL_RTOL`.
    """
    return np.isclose(-pieces.coefficient2 * pieces.beta**2, pieces.coefficient0, rtol=PHYSICAL_RTOL, atol=0.)


@dataclass(frozen=True)
class PieceIntervals:
    """Intervals of pieces: piece indices and increasing endpoints in m.

    The endpoints are distances ``s`` from the start of the piece, or signed
    distances ``u = z - s`` in the frame of an OM, as the caller says.

    Attributes
    ----------
    index : (M,) int array
        Piece of each interval.
    low_m, high_m : (M,) arrays
        Endpoints, ``low_m <= high_m``.
    """
    index: np.ndarray
    low_m: np.ndarray
    high_m: np.ndarray

    def __len__(self) -> int:
        """Number of intervals."""
        return len(self.index)

    @classmethod
    def from_rows(cls, rows: Sequence[tuple[int, float, float]]) -> PieceIntervals:
        """Intervals of rows ``(piece, low, high)``.

        Example
        -------
        >>> len(PieceIntervals.from_rows([(0, .25, .75), (1, 0., 2.)])), len(PieceIntervals.from_rows([]))
        (2, 0)
        """
        return cls.from_columns(tuple(zip(*rows)) or ([], [], []))

    @classmethod
    def from_columns(cls, columns: Sequence) -> PieceIntervals:
        """Intervals of the three columns ``(piece, low, high)``.

        Example
        -------
        >>> len(PieceIntervals.from_columns(([0, 1], [.25, 0.], [.75, 2.])))
        2
        """
        return cls(np.asarray(columns[0], int), np.asarray(columns[1], float), np.asarray(columns[2], float))


def ordered_intervals(*groups: PieceIntervals) -> PieceIntervals:
    """Concatenate the intervals of ``groups`` sorted by piece (stable).

    A stable sort keeps the two sides of each cut and the order of summation.
    """
    index = np.concatenate([part.index for part in groups])
    order = np.argsort(index, kind="stable")
    return PieceIntervals(index[order], np.concatenate([part.low_m for part in groups])[order],
                          np.concatenate([part.high_m for part in groups])[order])


def split_source(source: SpectralLightElements,
                 parts: PieceIntervals | Sequence[tuple[int, float, float]]) -> SpectralLightElements:
    r"""Cut uniform chords without changing either spectral density.

    The piece :math:`i` cut to :math:`[s_1, s_2]` has length :math:`s_2 - s_1`,
    both coefficients multiplied by :math:`(s_2 - s_1)/L` and the times
    interpolated linearly at the new ends, :math:`t = t_{start} + (s/L)
    (t_{end} - t_{start})`, which keeps the emission clock
    :math:`\alpha` and the density :math:`c_0' = c_0/L`.

    Parameters
    ----------
    source : SpectralLightElements
        Fitted pieces.
    parts : PieceIntervals or sequence of (piece, low, high)
        Intervals of the pieces, in distances ``s`` in m from the piece
        start.

    Returns
    -------
    SpectralLightElements
        One element per interval, in the order of ``parts``.

    Example
    -------
    The half of a piece keeps half of each coefficient:

    >>> from lighthit.muon.primary_polyline import example_track
    >>> part = split_source(example_track(), [(0, .25, .75)])
    >>> part.coefficient0.tolist(), part.coefficient2.tolist()
    ([0.5], [-0.5])
    """
    if not isinstance(parts, PieceIntervals):
        parts = PieceIntervals.from_rows(parts)
    index, low, high = parts.index, parts.low_m, parts.high_m
    fraction = (high - low) / source.length_m[index]
    duration_ns = source.end_ns[index] - source.start_ns[index]
    return SpectralLightElements(
        start_m=source.start_m[index] + low[:, None] * source.direction[index],
        direction=source.direction[index], length_m=high - low,
        coefficient0=source.coefficient0[index] * fraction, coefficient2=source.coefficient2[index] * fraction,
        beta=source.beta[index], start_ns=source.start_ns[index] + low / source.length_m[index] * duration_ns,
        end_ns=source.start_ns[index] + high / source.length_m[index] * duration_ns,
        row_index=np.arange(len(index)), uid=source.uid[index], cone_model="spectral")


@dataclass(frozen=True)
class PieceFrame:
    """Axial distance, transverse displacement and impact of one OM for N pieces, in m."""
    z_m: np.ndarray
    radial_m: np.ndarray
    rho_m: np.ndarray


def piece_frame(pieces: SpectralLightElements, position_m: np.ndarray) -> PieceFrame:
    r"""Resolve the OM displacement along and across each track axis.

    Parameters
    ----------
    pieces : SpectralLightElements
        N straight pieces with unit directions a.
    position_m : (3,) array
        OM centre, m.

    Returns
    -------
    PieceFrame
        For displacement D from the start, z = D dot a, transverse vector
        D - z a, and its length rho. Shapes (N,), (N, 3), (N,).

    Example
    -------
    >>> from lighthit.muon.primary_polyline import example_track
    >>> frame = piece_frame(example_track(), np.array([3., 4., 1.]))
    >>> frame.z_m.tolist(), frame.rho_m.tolist()
    ([1.0, 0.0, -1.0, -2.0], [5.0, 5.0, 5.0, 5.0])
    """
    delta = position_m[None, :] - pieces.start_m
    z_m = np.einsum("ij,ij->i", delta, pieces.direction)
    radial_m = delta - z_m[:, None] * pieces.direction
    return PieceFrame(z_m, radial_m, np.linalg.norm(radial_m, axis=1))


def om_normals(frame: PieceFrame, axes: np.ndarray, normal: np.ndarray, *,
               rows: np.ndarray | slice = slice(None)) -> np.ndarray:
    r"""OM normal :math:`\hat n` in the right-handed basis of the piece.

    With :math:`\hat e_\rho` the unit transverse vector from the axis to the
    OM (zero if :math:`\rho = 0`) and :math:`\hat a` the axis, the basis is
    :math:`(\hat e_\rho,\ \hat a\times\hat e_\rho,\ \hat a)` and the result
    :math:`(\hat n\cdot\hat e_\rho,\ \hat n\cdot(\hat a\times\hat e_\rho),\
    \hat n\cdot\hat a)`, shape ``(N, 3)``.
    """
    radial = frame.radial_m[rows]
    rho = frame.rho_m[rows, None]
    transverse = np.divide(radial, rho, out=np.zeros_like(radial), where=rho > 0)
    perpendicular = np.cross(axes[rows], transverse)
    return np.column_stack((transverse @ normal, perpendicular @ normal, axes[rows] @ normal))
