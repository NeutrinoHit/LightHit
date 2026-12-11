r"""Emission cells: the steps of a shower merged into cells for orders 1 and >= 2.

Why
---
The cost of orders 1 and :math:`\ge 2` grows with the number of light
elements, and a Geant4 shower of 10 TeV has 4.2 million steps. The transport
is linear in the source, so steps that emit from nearly the same place, in
nearly the same direction, at nearly the same time and with nearly the same
spectrum can be summed into one element. With the default cells the e- of
10 TeV becomes 108,022 elements, and its route takes 136 s in place of
1527 s; the cells change the charge of order 1 by +0.02 % and its OM L1 by
0.41 % (experiments/ideas/emission-cells.toml). Below about 1 TeV the cells
do not halve the number of elements and the steps are used.

Order 0 is not computed from cells: at one OM it depends on the step
directions on the scale of the OM's angular size; the shower route uses
:mod:`lighthit.direct_ring` on the steps.

Notation
--------
==========================  ==================================  ===========================================================================
symbol                      name in the code                    meaning, unit
==========================  ==================================  ===========================================================================
:math:`\bar{\mathbf{x}}`    ``centre_m``                        centre of the frame, m
:math:`\hat a`              ``axis``                            axis of the frame
:math:`\hat u, \hat v`      ``u``, ``v``                        transverse unit vectors
:math:`z, x_u, x_v`         ``z_m``, ``u_m``, ``v_m``           step midpoint in the frame, m
:math:`\theta, \varphi`     ``theta``, ``phi``                  polar and azimuthal angle of the step direction about :math:`\hat a`
:math:`\tau`                ``delay_ns``                        emission delay :math:`t - z/c - \tau_0`, ns
:math:`\tau_0`              ``delay_origin_ns``                 origin of the delay, ns
:math:`w_i`                 ``coefficient0``                    :math:`c_0` of step :math:`i`
:math:`W`                   ``light``                           :math:`\sum_{i \in \text{cell}} w_i`
:math:`r'_i, b_i`           ``mean_resultant``, ``transverse``  vMF mean resultant and transverse second moment of step :math:`i`
:math:`\hat d_i`            ``direction``                       direction of step :math:`i`
:math:`\hat m`              ``direction``                       mean direction of a cell
:math:`\hat e_1, \hat e_2`  ``e1``, ``e2``                      unit vectors normal to :math:`\hat m`
:math:`S`                   ``s11``, ``s22``, ``s12``           second moments of the directions in the plane of :math:`\hat e_1, \hat e_2`
:math:`\lambda_{1,2}`       ``lambda1``, ``lambda2``            eigenvalues of :math:`S`
==========================  ==================================  ===========================================================================

Method
------
1. **Frame** (:class:`CellFrame`, :func:`frame_of_steps`): the light-weighted
   centroid and principal axis of the steps
   (:func:`lighthit.sources.light_axis`), two transverse unit vectors
   (:func:`transverse_basis`), and the earliest delay
   :math:`\tau_0 = \min_i (t_i - z_i/c)` as the origin of the delay.
2. **Coordinates** (:func:`cell_coordinates`): of every step, the midpoint
   :math:`(z, x_u, x_v)`, the angles :math:`\theta, \varphi` of its direction,
   :math:`1/\beta` and the delay :math:`\tau = t - z/c - \tau_0` (the time
   behind a front moving along the axis at :math:`c`).
3. **Keys** (:func:`cell_keys`): integer bins of these seven coordinates
   at one :class:`CellLevel`; steps with equal keys form a cell.
4. **Levels** (:func:`assign_cells`): from fine to coarse. A cell of a
   level with less than ``min_fraction`` of the light :math:`\sum w` passes
   its steps to the next level; the last level keeps everything. The number
   of cells is then at most :math:`(\text{levels} - 1)/\text{min\_fraction}`
   plus the occupied cells of the coarsest level, whatever the number of
   steps.
5. **Sums** (:func:`step_sum_columns`, :func:`cell_means`). A cell keeps
   :math:`W = \sum w_i` and :math:`C_2 = \sum c_{2,i}` exactly: its spectrum
   :math:`\lambda^{-2}(W + C_2/n^2)` is the sum of those of its steps at
   every wavelength, so the light is conserved band by band, and its
   effective velocity is :math:`\beta = (-C_2/W)^{-1/2}`. Position, emission
   time, length and duration are :math:`w`-weighted means; the direction is
   that of :math:`\sum w_i r'_i \hat d_i`.
6. **Stencil** (:func:`tangent_moments_of_steps`, :func:`direction_stencil`).
   A step spread as a vMF about :math:`\hat d_i` (``direction_kappa``,
   :class:`lighthit.g4_source.StepSpread`) has the mean direction
   :math:`r'_i\hat d_i` and the second moments
   :math:`\langle\hat d\hat d^T\rangle = (1 - 3b_i)\,\hat d_i\hat d_i^T + b_i I`,
   :math:`b_i = r'_i/\kappa_i` (:func:`lighthit.vmf.moments`). The
   light-weighted second moments of a cell in the plane normal to
   :math:`\hat m` are

   .. math::
       S_{ab} = \frac{1}{W}\sum_i w_i \left[(1 - 3b_i)
           (\hat d_i\cdot\hat e_a)(\hat d_i\cdot\hat e_b) + b_i\delta_{ab}\right].

   The cell becomes four elements at
   :math:`\hat m \pm \sqrt{2\lambda_k}\,\hat a_k` (normalised), with
   :math:`\lambda_k, \hat a_k` the eigenvalues and eigenvectors of
   :math:`S`, each with a quarter of the light. Their mean
   :math:`\sum_\pm (\hat m \pm \sqrt{2\lambda}\hat a)/4` is :math:`\hat m`
   and their second moment along :math:`\hat a_k` is
   :math:`\tfrac12 \cdot 2\lambda_k = \lambda_k`, before the
   normalisation. A cell without spread stays one element.
7. **Elements** (:func:`cell_elements`): straight elements centred at the
   mean midpoint and the mean time.

:func:`merge` runs steps 1-7 on stored steps. A step generator that does
not keep the steps (the light sink of lighthit-g4) fills the sums of the
finest level (:class:`CellSums`, :func:`cell_sums` is the same from stored
steps); :func:`merge_sums` runs steps 4-7 on them, passing whole finest cells
in place of steps.

Families (the streamed muons of :mod:`lighthit.streamed`): a family number per
step is a last key column at every level, so a cell never holds steps of two
families; the elements of the cells then carry their family as ``uid``.
Family 0 everywhere is the shower case and leaves the cells as they were.

Measurements and settings: docs/direct-ring.md, "Emission cells".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numba import njit

from .constants import C_VACUUM_M_PER_NS
from . import vmf
from .sources import SpectralLightElements, light_axis


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CellLevel:
    """Sizes of the cells of one level.

    Attributes
    ----------
    axial_m : float
        Length of a cell along the axis, m.
    transverse_m : float
        Side of the transverse square, m.
    angle_deg : float
        Polar bin of the direction about the axis, degrees; the azimuthal bins
        have about the same arc.
    inverse_beta : float
        Bin of :math:`1/\\beta`.
    delay_ns : float
        Bin of the emission delay, ns.
    """
    axial_m: float
    transverse_m: float
    angle_deg: float
    inverse_beta: float
    delay_ns: float


#: The default levels, fine to coarse. With them and ``min_fraction = 1e-5``
#: the cells reproduce orders 1 and >= 2 of e- 1 TeV, pi+ 1 TeV and e- 10 TeV
#: within the numbers of experiments/ideas/emission-cells.toml.
DEFAULT_LEVELS = (CellLevel(0.25, 0.10, 2.0, 0.005, 0.1),
                  CellLevel(0.50, 0.25, 5.0, 0.02, 0.5),
                  CellLevel(1.00, 0.50, 10.0, 0.05, 2.0),
                  CellLevel(2.00, 1.00, 20.0, 0.10, 10.0))


@dataclass(frozen=True)
class EmissionCells:
    """Settings of the emission cells.

    Attributes
    ----------
    levels : tuple of CellLevel
        Levels from fine to coarse, :data:`DEFAULT_LEVELS` by default.
    min_fraction : float
        Least share of the light of all steps that a cell of a level other
        than the last must hold to be kept. 1e-5: order 1 bias -0.41 to
        +0.02 % and OM L1 0.37-0.55 % on e- 1 TeV, pi+ 1 TeV and e- 10 TeV
        (experiments/ideas/emission-cells.toml).
    stencil : bool
        Split a cell with spread directions into four elements (step 6), so
        that the cell keeps the mean and the covariance of the directions.
    min_reduction : float
        The routes use the cells only when they have at most
        ``1/min_reduction`` as many elements as there are steps; 2, so the
        cells are used where they at least halve the work
        (docs/direct-ring.md, "Emission cells").
    """
    levels: tuple = DEFAULT_LEVELS
    min_fraction: float = 1e-5
    stencil: bool = True
    min_reduction: float = 2.0

    def __post_init__(self):
        if not self.levels or not 0 < self.min_fraction < 1 or self.min_reduction < 1:
            raise ValueError("levels, 0 < min_fraction < 1 and min_reduction >= 1 required")
        for level in self.levels:
            if min(level.axial_m, level.transverse_m, level.angle_deg,
                   level.inverse_beta, level.delay_ns) <= 0:
                raise ValueError("cell sizes must be positive")


# ---------------------------------------------------------------------------
# 1. Frame
# ---------------------------------------------------------------------------

#: :func:`transverse_basis` builds :math:`\hat u` from :math:`\hat a\times\hat x`
#: unless :math:`|a_x|` reaches this value, then from :math:`\hat a\times\hat y`;
#: so :math:`|\hat a\times\hat h| \ge \sqrt{1 - 0.9^2} = 0.44` and the
#: normalisation is well conditioned.
PARALLEL_COSINE = 0.9


def transverse_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Two unit vectors :math:`\hat u, \hat v` that make a right-handed frame with ``axis``.

    :math:`\hat u = \hat a \times \hat h / |\hat a \times \hat h|`,
    :math:`\hat v = \hat a \times \hat u`, with :math:`\hat h = \hat x`, or
    :math:`\hat y` when :math:`|a_x| \ge` :data:`PARALLEL_COSINE`.

    Parameters
    ----------
    axis : (3,) array
        Unit vector :math:`\hat a`.

    Returns
    -------
    (3,) array, (3,) array
        :math:`\hat u, \hat v`.

    Example
    -------
    >>> u, v = transverse_basis(np.array([0.0, 0.0, 1.0]))
    >>> u.tolist(), v.tolist()
    ([0.0, 1.0, 0.0], [-1.0, 0.0, 0.0])
    """
    helper = np.array([1.0, 0, 0]) if abs(axis[0]) < PARALLEL_COSINE else np.array([0, 1.0, 0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


@dataclass(frozen=True)
class FrameVectors:
    """The frame of the cell keys as arrays (step 1 of the method).

    Attributes
    ----------
    centre_m : (3,) array
        :math:`\\bar{\\mathbf{x}}`, m.
    axis, u, v : (3,) arrays
        :math:`\\hat a, \\hat u, \\hat v`.
    delay_origin_ns : float
        :math:`\\tau_0`, ns.
    """
    centre_m: np.ndarray
    axis: np.ndarray
    u: np.ndarray
    v: np.ndarray
    delay_origin_ns: float


def frame_of_steps(elements: SpectralLightElements) -> FrameVectors:
    r"""The frame of a set of steps: their light axis and their earliest delay.

    :math:`\bar{\mathbf{x}}, \hat a` from :func:`lighthit.sources.light_axis`,
    :math:`\hat u, \hat v` from :func:`transverse_basis` and
    :math:`\tau_0 = \min_i\,(t_i - z_i/c)` with :math:`t_i` the midpoint time.

    Parameters
    ----------
    elements : SpectralLightElements
        The steps.

    Returns
    -------
    FrameVectors

    Example
    -------
    >>> from lighthit.sources import CherenkovTrack
    >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0)
    >>> frame_of_steps(track.to_elements(step_m=1.0)).axis.tolist()
    [0.0, 0.0, 1.0]
    """
    axis = light_axis(elements)
    u, v = transverse_basis(axis.direction)
    z_m = (elements.midpoints_m - axis.centre_m) @ axis.direction
    delay_ns = 0.5 * (elements.start_ns + elements.end_ns) - z_m / C_VACUUM_M_PER_NS
    return FrameVectors(centre_m=axis.centre_m, axis=axis.direction, u=u, v=v,
                        delay_origin_ns=float(delay_ns.min()))


@dataclass(frozen=True)
class CellFrame:
    """The frame of the cell keys as plain numbers, fixed before the steps exist.

    :func:`merge` uses the frame of the steps (:func:`frame_of_steps`). Steps
    that are not kept (:func:`cell_sums` filled by a step generator) need a
    frame fixed beforehand, for example the vertex and the direction of the
    primaries: the centre and the delay origin only shift the bin boundaries.

    Attributes
    ----------
    centre_m : tuple of 3 floats
        Centre, m.
    axis : tuple of 3 floats
        Axis; normalised on construction.
    delay_origin_ns : float
        :math:`\\tau_0`, ns.
    """
    centre_m: tuple
    axis: tuple
    delay_origin_ns: float = 0.0

    def __post_init__(self):
        centre = np.asarray(self.centre_m, float)
        axis = np.asarray(self.axis, float)
        if centre.shape != (3,) or axis.shape != (3,) or not np.isfinite(centre).all() \
                or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0 \
                or not np.isfinite(self.delay_origin_ns):
            raise ValueError("a finite centre, a nonzero axis and a finite delay origin required")
        object.__setattr__(self, "centre_m", tuple(float(x) for x in centre))
        object.__setattr__(self, "axis", tuple(float(x) for x in axis / np.linalg.norm(axis)))
        object.__setattr__(self, "delay_origin_ns", float(self.delay_origin_ns))

    @classmethod
    def of(cls, elements: SpectralLightElements) -> CellFrame:
        """The frame of the steps, :func:`frame_of_steps`.

        Returns
        -------
        CellFrame

        Example
        -------
        >>> from lighthit.sources import CherenkovTrack
        >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0)
        >>> CellFrame.of(track.to_elements(step_m=1.0)).axis
        (0.0, 0.0, 1.0)
        """
        frame = frame_of_steps(elements)
        return cls(tuple(frame.centre_m), tuple(frame.axis), frame.delay_origin_ns)

    def vectors(self) -> FrameVectors:
        """The frame as arrays, with the transverse vectors of :func:`transverse_basis`.

        Returns
        -------
        FrameVectors

        Example
        -------
        >>> CellFrame((0.0, 0.0, 0.0), (0.0, 0.0, 2.0)).vectors().u.tolist()
        [0.0, 1.0, 0.0]
        """
        axis = np.asarray(self.axis)
        u, v = transverse_basis(axis)
        return FrameVectors(centre_m=np.asarray(self.centre_m), axis=axis, u=u, v=v,
                            delay_origin_ns=self.delay_origin_ns)


# ---------------------------------------------------------------------------
# 2-3. Coordinates and keys
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CellCoordinates:
    """The seven coordinates of the cell keys, one value per step (step 2).

    Attributes
    ----------
    z_m, u_m, v_m : (N,) arrays
        Midpoint along :math:`\\hat a, \\hat u, \\hat v` from the centre, m.
    theta, phi : (N,) arrays
        Polar angle of the direction about :math:`\\hat a`, in [0, pi], and
        its azimuth from :math:`\\hat u` towards :math:`\\hat v`, in
        [-pi, pi], rad.
    inverse_beta : (N,) array
        :math:`1/\\beta`.
    delay_ns : (N,) array
        :math:`\\tau`, ns.
    """
    z_m: np.ndarray
    u_m: np.ndarray
    v_m: np.ndarray
    theta: np.ndarray
    phi: np.ndarray
    inverse_beta: np.ndarray
    delay_ns: np.ndarray

    def take(self, rows: np.ndarray) -> CellCoordinates:
        """The coordinates of the steps ``rows``.

        Returns
        -------
        CellCoordinates

        Example
        -------
        >>> point = CellCoordinates(*[np.array([0.1, 0.2]) for _ in range(7)])
        >>> point.take(np.array([1])).z_m.tolist()
        [0.2]
        """
        return CellCoordinates(z_m=self.z_m[rows], u_m=self.u_m[rows], v_m=self.v_m[rows],
                               theta=self.theta[rows], phi=self.phi[rows],
                               inverse_beta=self.inverse_beta[rows], delay_ns=self.delay_ns[rows])


def cell_coordinates(midpoint_m: np.ndarray, direction: np.ndarray, time_ns: np.ndarray,
                     inverse_beta: np.ndarray, frame: FrameVectors) -> CellCoordinates:
    r"""The coordinates of steps (or of finest cells) in a frame.

    .. math::
        z = (\mathbf{x} - \bar{\mathbf{x}})\cdot\hat a, \quad
        \cos\theta = \hat d\cdot\hat a, \quad
        \varphi = \operatorname{atan2}(\hat d\cdot\hat v,\ \hat d\cdot\hat u), \quad
        \tau = t - z/c - \tau_0 .

    Parameters
    ----------
    midpoint_m : (N, 3) array
        Midpoints, m.
    direction : (N, 3) array
        Unit directions.
    time_ns : (N,) array
        Emission times at the midpoints, ns.
    inverse_beta : (N,) array
        :math:`1/\beta`.
    frame : FrameVectors
        The frame.

    Returns
    -------
    CellCoordinates

    Example
    -------
    >>> frame = CellFrame((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)).vectors()
    >>> point = cell_coordinates(np.array([[0.0, 0.0, 0.3]]), np.array([[0.0, 0.0, 1.0]]),
    ...                          time_ns=np.array([1.0]), inverse_beta=np.array([1.0]),
    ...                          frame=frame)
    >>> point.z_m.tolist(), point.theta.tolist(), point.delay_ns.round(6).tolist()
    ([0.3], [0.0], [-0.000692])
    """
    relative_m = midpoint_m - frame.centre_m
    z_m = relative_m @ frame.axis
    return CellCoordinates(
        z_m=z_m,
        u_m=relative_m @ frame.u,
        v_m=relative_m @ frame.v,
        theta=np.arccos(np.clip(direction @ frame.axis, -1, 1)),
        phi=np.arctan2(direction @ frame.v, direction @ frame.u),
        inverse_beta=inverse_beta,
        delay_ns=time_ns - z_m / C_VACUUM_M_PER_NS - frame.delay_origin_ns,
    )


def step_coordinates(elements: SpectralLightElements, frame: FrameVectors) -> CellCoordinates:
    """The coordinates of steps: :func:`cell_coordinates` of their midpoints and midpoint times.

    Returns
    -------
    CellCoordinates

    Example
    -------
    >>> from lighthit.sources import CherenkovTrack
    >>> steps = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0).to_elements(step_m=1.0)
    >>> step_coordinates(steps, frame_of_steps(steps)).z_m.tolist()
    [-0.5, 0.5]
    """
    return cell_coordinates(elements.midpoints_m, elements.direction,
                            time_ns=0.5 * (elements.start_ns + elements.end_ns),
                            inverse_beta=1.0 / elements.beta, frame=frame)


def cell_keys(coordinates: CellCoordinates, level: CellLevel) -> np.ndarray:
    r"""The seven integer keys of every step at one level.

    With :math:`\Delta_z, \Delta_\perp, \Delta_\theta, \Delta_{1/\beta},
    \Delta_\tau` the sizes of the level:

    .. math::
        \lfloor z/\Delta_z \rfloor, \quad
        \lfloor x_u/\Delta_\perp + \tfrac12 \rfloor, \quad
        \lfloor x_v/\Delta_\perp + \tfrac12 \rfloor, \quad
        p = \lfloor \theta/\Delta_\theta \rfloor, \quad
        \left\lfloor \frac{\varphi + \pi}{2\pi}\, R_p \right\rfloor \bmod R_p, \quad
        \lfloor \beta^{-1}/\Delta_{1/\beta} \rfloor, \quad
        \lfloor \tau/\Delta_\tau \rfloor,

    with :math:`R_p = \max(1, \mathrm{round}(2\pi\sin((p + \tfrac12)\Delta_\theta)/\Delta_\theta))`
    azimuthal bins in the polar ring :math:`p`, so that a bin spans about
    :math:`\Delta_\theta` of arc in both angles. The transverse squares are
    centred on the axis. The C++ light sink of lighthit-g4 computes the same
    keys (``cpp/light_sink.cpp``).

    Parameters
    ----------
    coordinates : CellCoordinates
        The steps.
    level : CellLevel
        The sizes.

    Returns
    -------
    (N, 7) int64 array

    Example
    -------
    >>> point = CellCoordinates(*[np.array([value]) for value in (0.3, 0.04, -0.06, 0.0, 0.0, 1.0, 0.25)])
    >>> cell_keys(point, DEFAULT_LEVELS[0]).tolist()
    [[1, 0, -1, 0, 1, 200, 2]]
    """
    step = np.radians(level.angle_deg)
    polar = np.floor(coordinates.theta / step).astype(np.int64)
    rings = np.maximum(1, np.round(2 * np.pi * np.sin((polar + 0.5) * step) / step)).astype(np.int64)
    azimuth = np.floor((coordinates.phi + np.pi) / (2 * np.pi) * rings).astype(np.int64) % rings
    return np.stack([np.floor(coordinates.z_m / level.axial_m).astype(np.int64),
                     np.floor(coordinates.u_m / level.transverse_m + 0.5).astype(np.int64),
                     np.floor(coordinates.v_m / level.transverse_m + 0.5).astype(np.int64),
                     polar, azimuth,
                     np.floor(coordinates.inverse_beta / level.inverse_beta).astype(np.int64),
                     np.floor(coordinates.delay_ns / level.delay_ns).astype(np.int64)], axis=1)


#: Mixing constants of the SplitMix64 generator of S. Vigna (the golden-ratio
#: increment and its first multiplier) for the hash of a key in :func:`_first_seen`.
HASH_START = 0x9E3779B97F4A7C15
HASH_MULTIPLIER = 0xBF58476D1CE4E5B9
HASH_SHIFT = 31


@njit(cache=True)
def _first_seen(key):
    """Number of the distinct row of every row of ``key``, in order of first appearance.

    Open addressing in a table of at least twice the rows: the hash of a row
    mixes its columns, a collision moves to the next slot.

    Returns ``ids`` (N,), the number of the distinct key of every row, and
    ``first`` (K,), the first row of every distinct key.
    """
    rows, columns = key.shape
    size = 1
    while size < 2 * rows + 2:
        size *= 2
    table = np.full(size, -1, np.int64)
    first = np.empty(rows, np.int64)
    ids = np.empty(rows, np.int64)
    used = 0
    for i in range(rows):
        # hash of the row: code = (code ^ key) * M, code ^= code >> 31, column by column
        code = np.uint64(HASH_START)
        for j in range(columns):
            code = (code ^ np.uint64(key[i, j])) * np.uint64(HASH_MULTIPLIER)
            code ^= code >> np.uint64(HASH_SHIFT)
        slot = np.int64(code & np.uint64(size - 1))
        while True:
            known = table[slot]
            if known < 0:
                table[slot] = used
                first[used] = i
                ids[i] = used
                used += 1
                break
            same = True
            row = first[known]
            for j in range(columns):
                if key[row, j] != key[i, j]:
                    same = False
                    break
            if same:
                ids[i] = known
                break
            slot = (slot + 1) & (size - 1)
    return ids, first[:used]


def cell_index(key: np.ndarray) -> np.ndarray:
    """Number of the cell of every row of ``key``, cells in lexicographic order of their keys.

    The order is that of ``np.unique(key, axis=0)``; the hash of
    :func:`_first_seen` finds the cells, and only the distinct keys are
    sorted. 3.6 s for the 4.2 million steps of e- 10 TeV against 14.6 s with
    ``np.unique`` (Mac, one thread; experiments/ideas/emission-cells.toml,
    "how-to-run").

    Parameters
    ----------
    key : (N, C) int array

    Returns
    -------
    (N,) int64 array

    Example
    -------
    >>> cell_index(np.array([[2, 0], [1, 5], [2, 0]])).tolist()
    [1, 0, 1]
    """
    key = np.ascontiguousarray(key, np.int64)
    ids, first = _first_seen(key)
    distinct = key[first]
    order = np.lexsort(distinct.T[::-1])
    rank = np.empty(len(first), np.int64)
    rank[order] = np.arange(len(first))
    return rank[ids]


def cell_order_of_appearance(key: np.ndarray) -> np.ndarray:
    """Number of the cell of every row of ``key``, cells in the order in which they first appear.

    Parameters
    ----------
    key : (N, C) int array

    Returns
    -------
    (N,) int64 array

    Example
    -------
    >>> cell_order_of_appearance(np.array([[2, 0], [1, 5], [2, 0]])).tolist()
    [0, 1, 0]
    """
    return _first_seen(np.ascontiguousarray(key, np.int64))[0]


# ---------------------------------------------------------------------------
# 4. Levels
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CellAssignment:
    """The cell of every step (step 4 of the method).

    Attributes
    ----------
    cell : (N,) int array
        Cell of every step, ``0 .. count - 1``; cells of a finer level first.
    count : int
        Number of cells.
    per_level : list of int
        Number of cells kept at every level.
    """
    cell: np.ndarray
    count: int
    per_level: list


def assign_cells(light: np.ndarray, keys_of_level: Callable[[int, CellLevel, np.ndarray], np.ndarray],
                 *, cells: EmissionCells,
                 numbering: Callable[[np.ndarray], np.ndarray]) -> CellAssignment:
    r"""Cells of the steps, from the finest level to the coarsest.

    At every level the steps not yet in a cell are keyed; a cell with at
    least :math:`w_{min} = \text{min\_fraction}\sum_i w_i` of the light is
    kept, the steps of the others pass to the next level. The last level keeps
    all its cells.

    Parameters
    ----------
    light : (N,) array
        Light :math:`w_i` of the steps.
    keys_of_level : callable
        ``keys_of_level(index, level, rows)`` gives the ``(len(rows), C)``
        keys of the steps ``rows`` at level number ``index``.
    cells : EmissionCells
        The levels and ``min_fraction``.
    numbering : callable
        Numbers the distinct rows of a key array: :func:`cell_index` or
        :func:`cell_order_of_appearance`.

    Returns
    -------
    CellAssignment

    Example
    -------
    Four steps; the first level puts every step in its own cell, the second
    all in one. The step with 1e-6 of the light passes to the second level:

    >>> light = np.array([1.0, 1.0, 1.0, 3e-6])
    >>> keys = lambda index, level, rows: np.c_[rows] if index == 0 else np.zeros((len(rows), 1))
    >>> two_levels = EmissionCells(levels=DEFAULT_LEVELS[:2])
    >>> assigned = assign_cells(light, keys, cells=two_levels, numbering=cell_index)
    >>> assigned.cell.tolist(), assigned.per_level
    ([0, 1, 2, 3], [3, 1])
    """
    smallest_light = float(cells.min_fraction) * float(light.sum())
    cell = np.full(len(light), -1, np.int64)
    count = 0
    pending = np.arange(len(light))
    per_level = []
    for index, level in enumerate(cells.levels):
        if not len(pending):
            per_level.append(0)
            continue
        # cells of the pending steps at this level and their light
        of_step = numbering(keys_of_level(index, level, pending))
        light_of_cell = np.bincount(of_step, weights=light[pending])

        # keep the cells with enough light (all of them at the last level)
        last = index == len(cells.levels) - 1
        keep = np.ones(len(light_of_cell), bool) if last else light_of_cell >= smallest_light
        accepted = keep[of_step]
        number = np.cumsum(keep) - 1 + count
        cell[pending[accepted]] = number[of_step[accepted]]
        count += int(keep.sum())
        per_level.append(int(keep.sum()))
        pending = pending[~accepted]
    return CellAssignment(cell=cell, count=count, per_level=per_level)


# ---------------------------------------------------------------------------
# 5. Sums and means
# ---------------------------------------------------------------------------

#: Columns of the sums of a cell (:class:`CellSums`): the light ``c0`` and
#: ``c2``, the ``c0``-weighted midpoint, direction (times :math:`r'`), mid
#: time, length and duration, and the six second moments of the directions
#: ``xx yy zz xy xz yz``.
SUM_COLUMNS = ("c0", "c2", "x", "y", "z", "dx", "dy", "dz", "t", "length", "duration",
               "dxx", "dyy", "dzz", "dxy", "dxz", "dyz")
#: Number of columns without the second moments.
FIRST_MOMENT_COLUMNS = 11


@dataclass(frozen=True)
class SpreadMoments:
    """Moments of the vMF spread of the direction of every step.

    Attributes
    ----------
    mean_resultant : (N,) array
        :math:`r' = \\langle\\hat d\\cdot\\hat d_i\\rangle`; 1 for a sharp step.
    transverse : (N,) array
        :math:`b = r'/\\kappa` per transverse axis; 0 for a sharp step.
    """
    mean_resultant: np.ndarray
    transverse: np.ndarray


def spread_moments(elements: SpectralLightElements) -> SpreadMoments:
    r"""Mean resultant :math:`r'` and transverse second moment :math:`b` of the direction of every step.

    From ``direction_kappa`` (:func:`lighthit.vmf.moments`); :math:`r' = 1`
    and :math:`b = 0` for sharp steps.

    Returns
    -------
    SpreadMoments

    Example
    -------
    >>> from lighthit.sources import CherenkovTrack
    >>> steps = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0).to_elements(step_m=1.0)
    >>> spread_moments(steps).mean_resultant.tolist()
    [1.0]
    """
    if elements.direction_kappa is None:
        size = len(elements)
        return SpreadMoments(mean_resultant=np.ones(size), transverse=np.zeros(size))
    resultant, transverse = vmf.moments(elements.direction_kappa)
    return SpreadMoments(mean_resultant=resultant, transverse=transverse)


def step_sum_columns(elements: SpectralLightElements, *,
                     second_moments: bool = True) -> list[np.ndarray]:
    r"""The contribution of every step to the columns :data:`SUM_COLUMNS`.

    .. math::
        w,\ c_2,\ w\mathbf{x},\ w r'\hat d,\ w t,\ w\ell,\ w(t_{end} - t_{start}),\
        w\left[(1 - 3b)\, d_a d_b + b\,\delta_{ab}\right].

    Parameters
    ----------
    elements : SpectralLightElements
        The steps.
    second_moments : bool
        With the six second moments (all 17 columns) or without them (the
        first :data:`FIRST_MOMENT_COLUMNS`).

    Returns
    -------
    list of (N,) arrays

    Example
    -------
    >>> from lighthit.sources import CherenkovTrack
    >>> steps = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0).to_elements(step_m=1.0)
    >>> len(step_sum_columns(steps)), len(step_sum_columns(steps, second_moments=False))
    (17, 11)
    """
    w = elements.coefficient0
    midpoint, d = elements.midpoints_m, elements.direction
    spread = spread_moments(elements)
    w_resultant = w * spread.mean_resultant
    columns = [w, elements.coefficient2, w * midpoint[:, 0], w * midpoint[:, 1], w * midpoint[:, 2],
               w_resultant * d[:, 0], w_resultant * d[:, 1], w_resultant * d[:, 2],
               w * 0.5 * (elements.start_ns + elements.end_ns),
               w * elements.length_m, w * (elements.end_ns - elements.start_ns)]
    if second_moments:
        w_along = w * (1.0 - 3.0 * spread.transverse)
        w_transverse = w * spread.transverse
        columns += [w_along * d[:, 0] * d[:, 0] + w_transverse,
                    w_along * d[:, 1] * d[:, 1] + w_transverse,
                    w_along * d[:, 2] * d[:, 2] + w_transverse,
                    w_along * d[:, 0] * d[:, 1], w_along * d[:, 0] * d[:, 2],
                    w_along * d[:, 1] * d[:, 2]]
    return columns


def sums_by_cell(columns: np.ndarray, cell: np.ndarray, count: int) -> np.ndarray:
    """Sums of the columns over the rows of every cell.

    Parameters
    ----------
    columns : sequence of (N,) arrays, or (N, C) array
        Values of every row.
    cell : (N,) int array
        Cell of every row.
    count : int
        Number of cells.

    Returns
    -------
    (count, C) array

    Example
    -------
    >>> sums_by_cell([np.array([1.0, 2.0, 4.0])], np.array([0, 1, 0]), 2).tolist()
    [[5.0], [2.0]]
    """
    if isinstance(columns, np.ndarray):
        columns = [columns[:, j] for j in range(columns.shape[1])]
    return np.stack([np.bincount(cell, weights=values, minlength=count) for values in columns],
                    axis=1)


@dataclass(frozen=True)
class CellMeans:
    """The cells as light-weighted means (step 5 of the method).

    Attributes
    ----------
    light : (M,) array
        :math:`W = \\sum c_0`.
    coefficient2 : (M,) array
        :math:`C_2 = \\sum c_2`.
    midpoint_m : (M, 3) array
        Mean midpoint, m.
    direction : (M, 3) array
        Unit vector along :math:`\\sum w r' \\hat d`.
    time_ns, length_m, duration_ns : (M,) arrays
        Mean midpoint time (ns), length (m) and duration (ns).
    beta : (M,) array
        :math:`(-C_2/W)^{-1/2}`.
    """
    light: np.ndarray
    coefficient2: np.ndarray
    midpoint_m: np.ndarray
    direction: np.ndarray
    time_ns: np.ndarray
    length_m: np.ndarray
    duration_ns: np.ndarray
    beta: np.ndarray


def cell_means(sums: np.ndarray) -> CellMeans:
    r"""Means of the cells from their sums of the columns :data:`SUM_COLUMNS`.

    .. math::
        \bar{\mathbf{x}} = \frac{\sum w\mathbf{x}}{W}, \quad
        \hat m = \frac{\sum w r'\hat d}{|\sum w r'\hat d|}, \quad
        \bar t = \frac{\sum w t}{W}, \quad
        \beta = \left(-\frac{C_2}{W}\right)^{-1/2} .

    Parameters
    ----------
    sums : (M, >= 11) array
        Sums of the cells.

    Returns
    -------
    CellMeans

    Example
    -------
    Two steps of beta 1 and 0.5 with equal light, c2 = -c0/beta^2:

    >>> sums = np.array([[2.0, -5.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 2.0, 0.2, 0.002]])
    >>> means = cell_means(sums)
    >>> means.midpoint_m.tolist(), means.beta.round(6).tolist()
    ([[0.0, 0.0, 1.0]], [0.632456])
    """
    light, coefficient2 = sums[:, 0], sums[:, 1]
    return CellMeans(
        light=light,
        coefficient2=coefficient2,
        midpoint_m=sums[:, 2:5] / light[:, None],
        direction=sums[:, 5:8] / np.linalg.norm(sums[:, 5:8], axis=1)[:, None],
        time_ns=sums[:, 8] / light,
        length_m=sums[:, 9] / light,
        duration_ns=sums[:, 10] / light,
        beta=1.0 / np.sqrt(-coefficient2 / light),
    )


# ---------------------------------------------------------------------------
# 6. Stencil
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TangentMoments:
    """Second moments of the step directions of every cell in the plane normal to its mean.

    Attributes
    ----------
    e1, e2 : (M, 3) arrays
        Unit vectors normal to the mean direction (:func:`tangent_basis`).
    s11, s22, s12 : (M,) arrays
        :math:`S_{11}, S_{22}, S_{12}` of the module docstring, step 6.
    """
    e1: np.ndarray
    e2: np.ndarray
    s11: np.ndarray
    s22: np.ndarray
    s12: np.ndarray


def tangent_basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Two unit vectors normal to every row of ``direction``.

    As :func:`transverse_basis`, row by row:
    :math:`\hat e_1 = \hat m\times\hat h/|\hat m\times\hat h|`,
    :math:`\hat e_2 = \hat m\times\hat e_1`.

    Parameters
    ----------
    direction : (M, 3) array
        Unit vectors :math:`\hat m`.

    Returns
    -------
    (M, 3) array, (M, 3) array

    Example
    -------
    >>> e1, e2 = tangent_basis(np.array([[0.0, 0.0, 1.0]]))
    >>> e1.tolist(), e2.tolist()
    ([[0.0, 1.0, 0.0]], [[-1.0, 0.0, 0.0]])
    """
    helper = np.where(np.abs(direction[:, :1]) < PARALLEL_COSINE, [[1.0, 0, 0]], [[0, 1.0, 0]])
    e1 = np.cross(direction, helper)
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    return e1, np.cross(direction, e1)


def tangent_moments_of_steps(elements: SpectralLightElements, assignment: CellAssignment,
                             means: CellMeans) -> TangentMoments:
    r"""Second moments :math:`S` of the cells, projected step by step.

    For each step the projections :math:`p_a = \hat d_i\cdot\hat e_a` on the
    basis of its cell, then

    .. math::
        S_{ab} = \frac{1}{W}\sum_i w_i\left[(1 - 3b_i)\, p_a p_b + b_i\delta_{ab}\right].

    Parameters
    ----------
    elements : SpectralLightElements
        The steps.
    assignment : CellAssignment
        Their cells.
    means : CellMeans
        Light and mean direction of the cells.

    Returns
    -------
    TangentMoments

    Example
    -------
    Two sharp steps at +-0.1 rad about z in the plane x-z, equal light:
    :math:`S` along x is :math:`\sin^2 0.1`.

    >>> from lighthit.sources import CherenkovTrack
    >>> steps = SpectralLightElements.joined(*[CherenkovTrack.centered(
    ...     [0.0, 0.0, 0.0], [np.sin(angle), 0.0, np.cos(angle)], 0.01).to_elements()
    ...     for angle in (0.1, -0.1)])
    >>> assigned = CellAssignment(cell=np.zeros(2, np.int64), count=1, per_level=[1])
    >>> means = cell_means(sums_by_cell(step_sum_columns(steps), assigned.cell, 1))
    >>> tangent = tangent_moments_of_steps(steps, assigned, means)
    >>> float(tangent.s22[0].round(12)), float(np.round(np.sin(0.1) ** 2, 12))
    (0.009966711079, 0.009966711079)
    """
    e1, e2 = tangent_basis(means.direction)
    spread = spread_moments(elements)
    cell = assignment.cell
    p1 = np.einsum("ij,ij->i", elements.direction, e1[cell])
    p2 = np.einsum("ij,ij->i", elements.direction, e2[cell])
    w = elements.coefficient0
    along = 1.0 - 3.0 * spread.transverse
    transverse = spread.transverse

    def mean_of_cell(values):
        return np.bincount(cell, weights=values, minlength=assignment.count) / means.light

    return TangentMoments(e1=e1, e2=e2,
                          s11=mean_of_cell(w * (along * p1 * p1 + transverse)),
                          s22=mean_of_cell(w * (along * p2 * p2 + transverse)),
                          s12=mean_of_cell(w * along * p1 * p2))


def tangent_moments_of_sums(sums: np.ndarray, means: CellMeans) -> TangentMoments:
    r"""Second moments :math:`S` of the cells from their summed 3x3 moments.

    :math:`M = \frac{1}{W}\sum_i w_i[(1 - 3b_i)\hat d_i\hat d_i^T + b_i I]`
    from the columns ``dxx .. dyz``, then
    :math:`S_{ab} = \hat e_a^T M \hat e_b`; the same :math:`S` as
    :func:`tangent_moments_of_steps` up to round-off.

    Parameters
    ----------
    sums : (M, 17) array
        Sums of the columns :data:`SUM_COLUMNS`.
    means : CellMeans
        Light and mean direction of the cells.

    Returns
    -------
    TangentMoments

    Example
    -------
    The steps of :func:`tangent_moments_of_steps`, from their sums:

    >>> from lighthit.sources import CherenkovTrack
    >>> steps = SpectralLightElements.joined(*[CherenkovTrack.centered(
    ...     [0.0, 0.0, 0.0], [np.sin(angle), 0.0, np.cos(angle)], 0.01).to_elements()
    ...     for angle in (0.1, -0.1)])
    >>> sums = sums_by_cell(step_sum_columns(steps), np.zeros(2, np.int64), 1)
    >>> float(tangent_moments_of_sums(sums, cell_means(sums)).s22[0].round(12))
    0.009966711079
    """
    count = len(sums)
    second = np.empty((count, 3, 3))
    second[:, 0, 0], second[:, 1, 1], second[:, 2, 2] = sums[:, 11], sums[:, 12], sums[:, 13]
    second[:, 0, 1] = second[:, 1, 0] = sums[:, 14]
    second[:, 0, 2] = second[:, 2, 0] = sums[:, 15]
    second[:, 1, 2] = second[:, 2, 1] = sums[:, 16]
    second /= means.light[:, None, None]
    e1, e2 = tangent_basis(means.direction)
    return TangentMoments(e1=e1, e2=e2,
                          s11=np.einsum("ni,nij,nj->n", e1, second, e1),
                          s22=np.einsum("ni,nij,nj->n", e2, second, e2),
                          s12=np.einsum("ni,nij,nj->n", e1, second, e2))


#: A cell is split into four elements when the larger eigenvalue of
#: :math:`S` exceeds this value, :math:`(10^{-6}` rad)^2: below it the four
#: directions differ from :math:`\hat m` by less than
#: :math:`\sqrt{2}\cdot 10^{-6}` rad.
SMALLEST_SPREAD = 1e-12


@dataclass(frozen=True)
class Stencil:
    """The elements of the cells: their directions and the cell and share of light of each.

    Attributes
    ----------
    direction : (K, 3) array
        Unit directions of the elements.
    cell : (K,) int array
        Cell of every element.
    share : (K,) array
        Share of the light of its cell: 1, or 1/4 for the four elements of a
        split cell.
    """
    direction: np.ndarray
    cell: np.ndarray
    share: np.ndarray


def direction_stencil(direction: np.ndarray, tangent: TangentMoments) -> Stencil:
    r"""Four directions per cell that keep the mean and the covariance of its directions.

    The eigenvalues and the angle of the eigenvectors of the symmetric
    :math:`2\times 2` matrix :math:`S`:

    .. math::
        \lambda_{1,2} = \frac{S_{11} + S_{22}}{2} \pm
            \sqrt{\left(\frac{S_{11} + S_{22}}{2}\right)^2 - (S_{11}S_{22} - S_{12}^2)},
        \qquad \psi = \tfrac12 \operatorname{atan2}(2S_{12},\ S_{11} - S_{22}),

    :math:`\hat a_1 = \cos\psi\,\hat e_1 + \sin\psi\,\hat e_2`,
    :math:`\hat a_2 = -\sin\psi\,\hat e_1 + \cos\psi\,\hat e_2`. A cell with
    :math:`\lambda_1 >` :data:`SMALLEST_SPREAD` becomes the four directions
    :math:`\hat m \pm \sqrt{2\lambda_1}\hat a_1`,
    :math:`\hat m \pm \sqrt{2\lambda_2}\hat a_2`, normalised, each with a
    quarter of the light; the other cells keep :math:`\hat m`. The elements
    come in the order: unsplit cells, then the four groups of split cells.

    Parameters
    ----------
    direction : (M, 3) array
        Mean directions :math:`\hat m` of the cells.
    tangent : TangentMoments
        :math:`S` of the cells.

    Returns
    -------
    Stencil

    Example
    -------
    A cell along z with the variance 0.01 along x and none along y: the
    directions :math:`(\pm\sqrt{0.02}, 0, 1)/\sqrt{1.02}`, and two along z
    with no spread along y:

    >>> tangent = TangentMoments(e1=np.array([[0.0, 1.0, 0.0]]), e2=np.array([[-1.0, 0.0, 0.0]]),
    ...                          s11=np.array([0.0]), s22=np.array([0.01]), s12=np.array([0.0]))
    >>> stencil = direction_stencil(np.array([[0.0, 0.0, 1.0]]), tangent)
    >>> stencil.direction[:, 0].round(4).tolist(), stencil.share.tolist()
    ([-0.14, 0.14, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25])
    """
    s11, s22, s12 = tangent.s11, tangent.s22, tangent.s12

    # eigenvalues lambda_1 >= lambda_2 >= 0 and the angle psi of the eigenvectors
    half_trace, determinant = 0.5 * (s11 + s22), s11 * s22 - s12 ** 2
    root = np.sqrt(np.maximum(half_trace ** 2 - determinant, 0.0))
    lambda1, lambda2 = half_trace + root, np.maximum(half_trace - root, 0.0)
    angle = 0.5 * np.arctan2(2 * s12, s11 - s22)
    a1 = np.cos(angle)[:, None] * tangent.e1 + np.sin(angle)[:, None] * tangent.e2
    a2 = -np.sin(angle)[:, None] * tangent.e1 + np.cos(angle)[:, None] * tangent.e2

    # m +- sqrt(2 lambda_k) a_k, normalised, for the cells with a spread
    spread = lambda1 > SMALLEST_SPREAD
    single = ~spread
    parts = [direction[single]]
    for sign, vector, eigenvalue in ((1, a1, lambda1), (-1, a1, lambda1),
                                     (1, a2, lambda2), (-1, a2, lambda2)):
        shifted = (direction[spread]
                   + sign * np.sqrt(2 * eigenvalue[spread])[:, None] * vector[spread])
        parts.append(shifted / np.linalg.norm(shifted, axis=1)[:, None])
    return Stencil(
        direction=np.concatenate(parts),
        cell=np.concatenate([np.flatnonzero(single)] + [np.flatnonzero(spread)] * 4),
        share=np.concatenate([np.ones(single.sum())] + [np.full(spread.sum(), 0.25)] * 4),
    )


def no_stencil(direction: np.ndarray) -> Stencil:
    """One element per cell along its mean direction.

    Returns
    -------
    Stencil

    Example
    -------
    >>> no_stencil(np.array([[0.0, 0.0, 1.0]])).share.tolist()
    [1.0]
    """
    return Stencil(direction=direction, cell=np.arange(len(direction)),
                   share=np.ones(len(direction)))


# ---------------------------------------------------------------------------
# 7. Elements
# ---------------------------------------------------------------------------

def cell_elements(means: CellMeans, stencil: Stencil, *, uid: np.ndarray,
                  reference_phase_index: float, provenance: dict,
                  cone_model: str) -> SpectralLightElements:
    r"""Light elements of the cells.

    Element :math:`k` of cell :math:`c` has the light :math:`s_k W_c`,
    :math:`s_k C_{2,c}` (:math:`s_k` its share), the direction of the stencil,
    and is centred at the mean midpoint and the mean time of the cell, with
    its mean length and duration.

    Parameters
    ----------
    means : CellMeans
    stencil : Stencil
    uid : (K,) int array
        ``uid`` of the elements.
    reference_phase_index : float
    provenance : dict
    cone_model : str

    Returns
    -------
    SpectralLightElements

    Example
    -------
    >>> sums = np.array([[2.0, -5.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 2.0, 0.2, 0.002]])
    >>> means = cell_means(sums)
    >>> elements = cell_elements(means, no_stencil(means.direction), uid=np.zeros(1, np.int64),
    ...                          reference_phase_index=1.35, provenance={}, cone_model="spectral")
    >>> elements.start_m.tolist(), elements.start_ns.tolist()
    ([[0.0, 0.0, 0.95]], [0.9995])
    """
    take = stencil.cell
    midpoint, length = means.midpoint_m[take], means.length_m[take]
    time, duration = means.time_ns[take], means.duration_ns[take]
    size = len(take)
    return SpectralLightElements(
        start_m=midpoint - 0.5 * length[:, None] * stencil.direction,
        direction=stencil.direction,
        length_m=length,
        coefficient0=means.light[take] * stencil.share,
        coefficient2=means.coefficient2[take] * stencil.share,
        beta=means.beta[take],
        start_ns=time - 0.5 * duration,
        end_ns=time + 0.5 * duration,
        row_index=np.arange(size, dtype=np.int64),
        uid=uid,
        reference_phase_index=reference_phase_index,
        provenance=provenance,
        cone_model=cone_model,
    )


# ---------------------------------------------------------------------------
# The method on stored steps
# ---------------------------------------------------------------------------

def merge(elements: SpectralLightElements,
          cells: EmissionCells | None = None) -> tuple[SpectralLightElements, dict]:
    """The steps of a shower merged into emission cells (steps 1-7 of the method).

    Parameters
    ----------
    elements : SpectralLightElements
        The steps.
    cells : EmissionCells, optional
        Settings; the defaults if omitted.

    Returns
    -------
    elements : SpectralLightElements
        One element per cell, or four per split cell; ``uid`` numbers them,
        reference index and cone model are those of the steps.
    info : dict
        ``steps``, ``cells``, ``elements``, ``per_level``, ``min_fraction``,
        ``stencil``.

    Example
    -------
    Ten steps of one straight track in two finest cells:

    >>> from lighthit.sources import CherenkovTrack
    >>> steps = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5).to_elements(step_m=0.05)
    >>> merged, info = merge(steps)
    >>> info["cells"], bool(np.isclose(merged.coefficient0.sum(), steps.coefficient0.sum()))
    (2, True)
    """
    cells = cells or EmissionCells()

    # 1-2. frame and coordinates of every step
    frame = frame_of_steps(elements)
    coordinates = step_coordinates(elements, frame)

    # 3-4. keys of every level and the cells, numbered in the order of their keys
    def keys_of_level(index, level, rows):
        return cell_keys(coordinates.take(rows), level)

    assignment = assign_cells(elements.coefficient0, keys_of_level, cells=cells,
                              numbering=cell_index)

    # 5. sums and means of the cells
    columns = step_sum_columns(elements, second_moments=False)
    means = cell_means(sums_by_cell(columns, assignment.cell, assignment.count))

    # 6. directions of the elements
    if cells.stencil:
        stencil = direction_stencil(means.direction,
                                    tangent_moments_of_steps(elements, assignment, means))
    else:
        stencil = no_stencil(means.direction)

    # 7. elements
    size = len(stencil.cell)
    merged = cell_elements(
        means, stencil, uid=np.arange(size, dtype=np.int64),
        reference_phase_index=elements.reference_phase_index,
        provenance={**(elements.provenance or {}), "emission_cells": cells.min_fraction},
        cone_model=elements.cone_model)
    info = dict(steps=len(elements), cells=assignment.count, elements=size,
                per_level=assignment.per_level, min_fraction=float(cells.min_fraction),
                stencil=bool(cells.stencil))
    return merged, info


# ---------------------------------------------------------------------------
# The method on the sums of the finest cells
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CellSums:
    """Sums of the steps of every finest-level cell (one row per cell).

    A step generator can fill them step by step without keeping the steps
    (the light sink of lighthit-g4); :func:`cell_sums` is the same from
    stored steps.

    Attributes
    ----------
    key : (M, 8) int array
        The keys of the finest level (:func:`cell_keys`) in ``frame`` and the
        family of the cell's steps as the last column; a key of seven
        columns is taken as family 0.
    sums : (M, 17) array
        The columns :data:`SUM_COLUMNS`.
    frame : CellFrame
    level : CellLevel
        The finest level.
    """
    key: np.ndarray
    sums: np.ndarray
    frame: CellFrame
    level: CellLevel

    def __post_init__(self):
        key = np.ascontiguousarray(self.key, np.int64)
        sums = np.ascontiguousarray(self.sums, float)
        if key.ndim == 2 and key.shape[1] == 7:
            key = np.ascontiguousarray(np.column_stack((key, np.zeros(len(key), np.int64))))
        if key.ndim != 2 or key.shape[1] != 8 or sums.shape != (len(key), len(SUM_COLUMNS)):
            raise ValueError(f"key (n, 8) and sums (n, {len(SUM_COLUMNS)}) required")
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "sums", sums)

    def __len__(self) -> int:
        """Number of cells."""
        return len(self.key)

    @property
    def family(self) -> np.ndarray:
        """The family of every cell (0: none)."""
        return self.key[:, 7]


def cell_sums(elements: SpectralLightElements, frame: CellFrame | None = None,
              level: CellLevel | None = None, family: np.ndarray | None = None) -> CellSums:
    """:class:`CellSums` of stored steps.

    Parameters
    ----------
    elements : SpectralLightElements
        The steps.
    frame : CellFrame, optional
        :meth:`CellFrame.of` the steps if omitted.
    level : CellLevel, optional
        The finest of :data:`DEFAULT_LEVELS` if omitted.
    family : (N,) int array, optional
        Family of every step; 0 if omitted.

    Returns
    -------
    CellSums
        The cells in the order in which their first step appears.

    Example
    -------
    >>> from lighthit.sources import CherenkovTrack
    >>> steps = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5).to_elements(step_m=0.05)
    >>> len(cell_sums(steps))
    2
    """
    frame = frame or CellFrame.of(elements)
    level = level or DEFAULT_LEVELS[0]
    family = np.zeros(len(elements), np.int64) if family is None else np.asarray(family, np.int64)
    if family.shape != (len(elements),):
        raise ValueError("one family per step required")
    key = np.column_stack((cell_keys(step_coordinates(elements, frame.vectors()), level), family))
    cell, first = _first_seen(np.ascontiguousarray(key, np.int64))
    sums = sums_by_cell(step_sum_columns(elements), cell, len(first))
    return CellSums(key=key[first], sums=sums, frame=frame, level=level)


def merge_sums(sums: CellSums, cells: EmissionCells | None = None, *,
               reference_phase_index: float = 1.35,
               provenance: dict | None = None) -> tuple[SpectralLightElements, dict]:
    r"""Emission cells from the sums of the finest cells (steps 4-7 of the method).

    The levels of ``cells`` as in :func:`merge`, with the finest cells in
    place of the steps: a finest cell (``sums.level`` must be
    ``cells.levels[0]``) is kept when it holds at least ``min_fraction`` of
    the light; the others pass on whole, keyed at the next level by their
    light-weighted midpoint, direction, delay and
    :math:`1/\beta = \sqrt{-C_2/W}`, and always by their family. The cells
    of a level are numbered in the order of their first appearance.

    Parameters
    ----------
    sums : CellSums
    cells : EmissionCells, optional
        Settings; the defaults if omitted.
    reference_phase_index : float
        Of the elements; 1.35 as :data:`lighthit.sources.REFERENCE_PHASE_INDEX`.
    provenance : dict, optional

    Returns
    -------
    elements : SpectralLightElements
        ``cone_model="spectral"``; ``uid`` is the family of the cell when
        any family is nonzero, else the number of the element.
    info : dict
        ``finest_cells``, ``cells``, ``elements``, ``per_level``,
        ``min_fraction``, ``stencil``, ``cascade``.

    Example
    -------
    >>> from lighthit.sources import CherenkovTrack
    >>> steps = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5).to_elements(step_m=0.05)
    >>> merged, info = merge_sums(cell_sums(steps))
    >>> info["finest_cells"], info["cells"], len(merged)
    (2, 2, 2)
    """
    cells = cells or EmissionCells()
    if sums.level != cells.levels[0]:
        raise ValueError("the sums must be taken on the finest level of the cells")
    columns = sums.sums
    light = columns[:, 0]

    # 2. coordinates of the finest cells from their means
    coordinates = cell_coordinates(
        columns[:, 2:5] / light[:, None],
        columns[:, 5:8] / np.linalg.norm(columns[:, 5:8], axis=1)[:, None],
        time_ns=columns[:, 8] / light,
        inverse_beta=np.sqrt(-columns[:, 1] / light),
        frame=sums.frame.vectors())

    # 3-4. keys (the stored ones at the finest level) and the cells
    def keys_of_level(index, level, rows):
        if index == 0:
            return sums.key[rows]
        return np.column_stack((cell_keys(coordinates.take(rows), level), sums.family[rows]))

    assignment = assign_cells(light, keys_of_level, cells=cells,
                              numbering=cell_order_of_appearance)

    # 5. sums and means of the cells
    totals = sums_by_cell(columns, assignment.cell, assignment.count)
    family = np.zeros(assignment.count, np.int64)
    family[assignment.cell] = sums.family
    means = cell_means(totals)

    # 6. directions of the elements
    if cells.stencil:
        stencil = direction_stencil(means.direction, tangent_moments_of_sums(totals, means))
    else:
        stencil = no_stencil(means.direction)

    # 7. elements
    size = len(stencil.cell)
    family = family[stencil.cell]
    merged = cell_elements(
        means, stencil,
        uid=family if np.any(family != 0) else np.arange(size, dtype=np.int64),
        reference_phase_index=reference_phase_index,
        provenance={**(provenance or {}), "emission_cells": cells.min_fraction},
        cone_model="spectral")
    info = dict(finest_cells=len(sums), cells=assignment.count, elements=size,
                per_level=assignment.per_level, min_fraction=float(cells.min_fraction),
                stencil=bool(cells.stencil), cascade="finest-level cells")
    return merged, info
