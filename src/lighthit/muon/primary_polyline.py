r"""The primary muon as a connected polyline: few long straight pieces in place of its steps.

Why
---
Geant4 gives a muon of 100 GeV to 1 TeV as thousands of short steps (4289
for 110 m of a 200 GeV muon in ``notebooks/muon_primary.ipynb``). Over most
of its path the muon is straight within millimetres and keeps
:math:`\beta = 1`: its light is that of a few straight pieces, each with
the light of its steps. The order-1 atlas (:mod:`lighthit.muon.track_first_atlas`)
and the direct order-1 integral (:mod:`lighthit.muon.muon_integral`) take
one call per piece. On the 1 TeV muon of the data bundle 35 pieces replace
the steps and reproduce the order-1 charges of the steps on three OMs
within 2.3e-4 and their time bins within 9.9e-4 in L1
(``experiments/ideas/muon-primary-polyline.toml``).

Notation
--------
=======================================  ====================================  ==========
symbol                                   name in the code                      unit
=======================================  ====================================  ==========
:math:`i`                                step of the primary, in time order    --
:math:`\mathbf x_i,\ \hat u_i,\ \ell_i`  start, direction,                     m, 1, m
                                         length of step :math:`i`
:math:`\mathbf e_i`                      end, :math:`\mathbf x_i + \ell_i      m
                                         \hat u_i` (``ends``)
:math:`t_i,\ t'_i`                       emission times at start and end       ns
:math:`\beta_i`                          velocity of step :math:`i` over c     1
:math:`c_{0,i},\ c_{2,i}`                Cherenkov coefficients,               photons nm
                                         :math:`dN/d\lambda = (c_0 + c_2/n^2)
                                         /\lambda^2`
:math:`[a, b)`                           steps of one piece (``lo``, ``hi``)   --
:math:`L,\ \hat v`                       length and direction of the chord     m, 1
                                         from :math:`\mathbf x_a` to
                                         :math:`\mathbf e_{b-1}`
:math:`s(\mathbf p)`                     coordinate of a point along the       m
                                         chord, clipped to :math:`[0, L]`
:math:`w_i`                              light share :math:`c_{0,i}/C_0`       1
:math:`C_0,\ C_2`                        sums of :math:`c_0,\ c_2` over the    photons nm
                                         piece
:math:`\beta_{eff}`                      velocity of the piece                 1
:math:`n_b`                              phase indices of the wavelength       1
                                         nodes (``phase_indices``)
=======================================  ====================================  ==========

Method
------
1. **Connected runs** (:func:`connected_runs`). Two consecutive steps join
   when the end of one is the start of the next in position and time, up to
   the roundoff of :math:`\mathbf e_i` (:data:`JOIN_ROUNDOFF` relative to
   the coordinates). A gap is dark: no piece spans it, so its light is not
   spread over the gap.
2. **Chord** of the steps :math:`[a, b)` of one run: the straight segment
   from :math:`\mathbf x_a` to :math:`\mathbf e_{b-1}`,
   :math:`L = |\mathbf e_{b-1} - \mathbf x_a|`, :math:`\hat v = (\mathbf
   e_{b-1} - \mathbf x_a)/L`. It starts and ends where the steps do, so the
   pieces of a run form a connected polyline, and its times are those of
   the steps: :math:`t_a` and :math:`t'_{b-1}`.
3. **Errors of the chord** (:func:`chord_errors`), over every start and end
   point :math:`\mathbf p` of the steps, with :math:`s = \mathrm{clip}((\mathbf p
   - \mathbf x_a)\cdot\hat v,\ 0,\ L)`:

   .. math::
       \delta_x = \max_{\mathbf p} |\mathbf p - \mathbf x_a - s\,\hat v|,
       \qquad
       \delta_t = \max_{\mathbf p} \left|t_{\mathbf p} - t_a - \frac{s}{L}\,
       (t'_{b-1} - t_a)\right|,

   .. math::
       \delta_u = \Big(\sum_i w_i\, \arccos^2(\hat u_i\cdot\hat v)\Big)^{1/2},
       \qquad
       \delta_\beta = \max_i\beta_i - \min_i\beta_i .

4. **Acceptance** (:func:`chord_accepted`): :math:`L` and the four errors
   within :class:`PrimaryPolylineConfig`; no node index with
   :math:`\beta_{min} n_b \le 1 < \beta_{max} n_b` (the piece would mix steps
   above and below the Cherenkov threshold); the light per metre
   :math:`c_{0,i}/\ell_i` uniform within ``yield_relative_tolerance`` of its
   mean; and every step with :math:`c_{2,i} = -c_{0,i}/\beta_i^2`.
   Otherwise the steps are split at the middle of their path length and
   both halves go to step 2. A single step is kept as it is.
5. **Light of a piece**: :math:`C_0 = \sum_i c_{0,i}`, :math:`C_2 =
   \sum_i c_{2,i}`. The spectrum :math:`(C_0 + C_2/n^2)/\lambda^2` of the
   piece is the sum of those of its steps at every wavelength, and

   .. math::
       \beta_{eff} = \sqrt{-C_0/C_2}

   is the velocity whose cone carries this spectrum,
   :math:`C_2 = -C_0/\beta_{eff}^2`.

The tolerances constrain the geometry, the emission clock and the spectrum
of the pieces. They are no bound on the error of the signal at an OM: the
same 1 cm offset matters for an OM at 1 m and not at 100 m, and the error
of the charge depends on the optics and the distance. That error is
measured (Why). A stopping muon slows down and crosses the threshold: its
tail is split by the :math:`\beta` and threshold rules into single steps,
without a rule on its energy.

The pieces serve the order-1 atlas and the direct order-1 integral of the
primary (:mod:`lighthit.muon.universal_primary`) only; order 0 (the direct
ring) runs on the original steps. Docs: ``docs/muon-primary.md``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ..constants import C_VACUUM_M_PER_NS

from ..sources import SpectralLightElements

__all__ = ["PrimaryPolylineConfig", "ChordErrors", "PrimaryPolylineFit", "PolylinePiece", "JOIN_ROUNDOFF",
           "BETA_CONSISTENCY_RTOL", "connected_runs", "chord_errors", "chord_accepted",
           "fit_primary_polyline", "example_track"]

#: Relative roundoff of a join (step 1), against
#: :math:`s = \max(1, |\mathbf e_i|_\infty, |\mathbf x_{i+1}|_\infty)` (m;
#: the same in ns for the times). Derivation: a coordinate of the end
#: :math:`\mathbf e_i = \mathbf x_i + \ell_i\hat u_i` is computed with two
#: roundings (the product and the sum, at most :math:`\epsilon/2` of
#: :math:`\ell_i` and of :math:`|\mathbf e_i|`) from a direction
#: :math:`\hat u_i` normalised with an error of about :math:`\epsilon`: at
#: most :math:`\epsilon(|\mathbf x_i| + \ell_i)`. The producer of the
#: steps rounds the same point with the same bound, so a true join differs
#: by at most :math:`2\epsilon(|\mathbf x_i| + \ell_i) \le 4\epsilon
#: \max(|\mathbf x_i|, \ell_i)`. :math:`64\epsilon s` covers it for steps
#: up to :math:`\ell_i \le 16 s`: every step up to 16 m, since
#: :math:`s \ge 1` m. A larger difference is a true gap.
JOIN_ROUNDOFF = 64 * np.finfo(float).eps

#: Relative tolerance of :math:`c_{2,i}\beta_i^2 = -c_{0,i}` (step 4).
#: Derivation from the producers of steps: ``G4Shower`` sets
#: :math:`c_2 = -c_0\langle\beta^{-2}\rangle` (one rounding, :math:`\epsilon/2`)
#: and :math:`\beta = 1/\sqrt{\langle\beta^{-2}\rangle}` (two, so
#: :math:`\beta^2` carries :math:`2\epsilon`); the check squares
#: :math:`\beta` and multiplies (:math:`\epsilon/2` each): together
#: :math:`3.5\epsilon`. Sources with :math:`c_2 = -c_0/\beta^2` reach
#: :math:`2\epsilon`. The tolerance is :math:`4\epsilon`. A step that
#: breaks it (a source that does not tie :math:`c_2` to :math:`\beta`) stays
#: a single step, so no new cone is made up for it.
BETA_CONSISTENCY_RTOL = 4 * np.finfo(float).eps


@dataclass(frozen=True)
class PrimaryPolylineConfig:
    r"""Tolerances of the chords (steps 3-4 of the module docstring).

    The defaults are those of the route; the 1 TeV muon of the data bundle
    with them gives 35 pieces and the accuracy of the module docstring
    (Why). Every tolerance a quarter and four times as large (the direction a half and
    twice, the length 60 and 1000 m) changes the light of muons of 300 GeV and
    1 TeV by at most 2.8e-3 of the Poisson error of a bin
    (``docs/muon-route.md``, "What the settings are worth").

    Attributes
    ----------
    max_length_m : float
        Longest chord :math:`L`, m.
    position_tolerance_m : float
        Largest :math:`\delta_x`, m.
    time_tolerance_ns : float
        Largest :math:`\delta_t`, ns.
    direction_rms_tolerance_rad : float
        Largest :math:`\delta_u`, rad.
    beta_tolerance : float
        Largest :math:`\delta_\beta`.
    yield_relative_tolerance : float
        Largest spread of the light per metre :math:`c_{0,i}/\ell_i` over
        its light-weighted mean.

    Example
    -------
    >>> PrimaryPolylineConfig().position_tolerance_m
    0.01
    """
    max_length_m: float = 250.
    position_tolerance_m: float = .01
    time_tolerance_ns: float = .01
    direction_rms_tolerance_rad: float = .003
    beta_tolerance: float = .0002
    yield_relative_tolerance: float = .001

    def __post_init__(self) -> None:
        values = tuple(vars(self).values())
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("polyline tolerances must be finite and positive")


class PolylinePiece(NamedTuple):
    r"""One accepted chord of the steps :math:`[a, b)` (steps 2-5).

    Attributes
    ----------
    lo, hi : int
        :math:`a, b`.
    direction : (3,) array
        :math:`\hat v`.
    length_m : float
        :math:`L`, m.
    beta : float
        :math:`\beta_{eff}`.
    errors : ChordErrors
        Its errors.
    """
    lo: int
    hi: int
    direction: np.ndarray
    length_m: float
    beta: float
    errors: "ChordErrors"


@dataclass(frozen=True)
class ChordErrors:
    r"""Errors of the chord of steps :math:`[a, b)` (step 3).

    Attributes
    ----------
    position_m : float
        :math:`\delta_x`, m.
    time_ns : float
        :math:`\delta_t`, ns.
    direction_rms_rad : float
        :math:`\delta_u`, rad.
    beta_range : float
        :math:`\delta_\beta`.
    """
    position_m: float
    time_ns: float
    direction_rms_rad: float
    beta_range: float


@dataclass(frozen=True)
class PrimaryPolylineFit:
    r"""The pieces of the primary (steps 1-5).

    Attributes
    ----------
    elements : lighthit.sources.SpectralLightElements
        One element per piece, in time order, with :math:`C_0`, :math:`C_2`,
        :math:`\beta_{eff}`, the chord and the times of its steps.
    ranges : (P, 2) int array
        Steps :math:`[a, b)` of every piece.
    errors : list of ChordErrors
        Errors of every piece; zero for a single step.
    connected_runs : int
        Number of connected runs (step 1).
    original_elements : int
        Number of steps.
    """
    elements: SpectralLightElements
    ranges: np.ndarray
    errors: list[ChordErrors]
    connected_runs: int
    original_elements: int

    def largest(self, name: str) -> float:
        """Largest error ``name`` (an attribute of :class:`ChordErrors`) over the pieces.

        Parameters
        ----------
        name : str
            ``"position_m"``, ``"time_ns"``, ``"direction_rms_rad"`` or ``"beta_range"``.

        Returns
        -------
        float

        Example
        -------
        >>> fit = fit_primary_polyline(example_track())
        >>> fit.largest("position_m") < 1e-12
        True
        """
        return float(max(getattr(error, name) for error in self.errors))


def connected_runs(source: SpectralLightElements, ends_m: np.ndarray) -> np.ndarray:
    r"""Boundaries of the runs of steps that join in position and time (step 1).

    Steps :math:`i` and :math:`i + 1` join when

    .. math::
        \|\mathbf e_i - \mathbf x_{i+1}\|_\infty \le \epsilon\,
        \max(1, \|\mathbf e_i\|_\infty, \|\mathbf x_{i+1}\|_\infty)
        \quad\text{and}\quad
        |t'_i - t_{i+1}| \le \epsilon\, \max(1, |t'_i|, |t_{i+1}|),

    with :math:`\epsilon` = :data:`JOIN_ROUNDOFF` (coordinates in m and ns).

    Parameters
    ----------
    source : lighthit.sources.SpectralLightElements
        The steps, in time order.
    ends_m : (N, 3) array
        :math:`\mathbf e_i`, m.

    Returns
    -------
    (R + 1,) int array
        0, the first step of every run after the first, and N.

    Example
    -------
    >>> track = example_track()
    >>> ends = track.start_m + track.length_m[:, None] * track.direction
    >>> connected_runs(track, ends)
    array([0, 4])
    """
    position_scale = np.maximum(1., np.maximum(np.max(abs(ends_m[:-1]), axis=1),
                                               np.max(abs(source.start_m[1:]), axis=1)))
    time_scale = np.maximum(1., np.maximum(abs(source.end_ns[:-1]), abs(source.start_ns[1:])))
    gaps = (np.max(abs(ends_m[:-1] - source.start_m[1:]), axis=1) > JOIN_ROUNDOFF * position_scale)
    gaps |= abs(source.end_ns[:-1] - source.start_ns[1:]) > JOIN_ROUNDOFF * time_scale
    return np.r_[0, np.flatnonzero(gaps) + 1, len(source)]


def chord_errors(source: SpectralLightElements, ends_m: np.ndarray, *, lo: int, hi: int,
                 direction: np.ndarray, length_m: float) -> ChordErrors:
    r"""Errors of the chord of the steps ``lo`` to ``hi - 1`` (step 3).

    .. math::
        \delta_x = \max_{\mathbf p} |\mathbf p - \mathbf x_a - s\,\hat v|, \qquad
        \delta_t = \max_{\mathbf p} \left|t_{\mathbf p} - t_a
                   - \frac{s}{L}(t'_{b-1} - t_a)\right|,

    over the starts and ends :math:`\mathbf p` of the steps,
    :math:`s = \mathrm{clip}((\mathbf p - \mathbf x_a)\cdot\hat v, 0, L)`;
    :math:`\delta_u^2 = \sum_i w_i \arccos^2(\hat u_i\cdot\hat v)`,
    :math:`w_i = c_{0,i}/C_0`; :math:`\delta_\beta = \max\beta_i - \min\beta_i`.

    Parameters
    ----------
    source : lighthit.sources.SpectralLightElements
        The steps.
    ends_m : (N, 3) array
        :math:`\mathbf e_i`, m.
    lo, hi : int
        Steps :math:`[a, b)` of the piece.
    direction : (3,) array
        :math:`\hat v`.
    length_m : float
        :math:`L > 0`, m.

    Returns
    -------
    ChordErrors

    Example
    -------
    Two steps of 1 m at a right angle: the chord misses the corner by
    :math:`1/\sqrt 2` m.

    >>> import lighthit as lh
    >>> corner = lh.SpectralLightElements(
    ...     start_m=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], direction=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    ...     length_m=[1.0, 1.0], coefficient0=[1.0, 1.0], coefficient2=[-1.0, -1.0], beta=[1.0, 1.0],
    ...     start_ns=[0.0, 1.0], end_ns=[1.0, 2.0], row_index=[0, 1], uid=[1, 1])
    >>> ends = corner.start_m + corner.length_m[:, None] * corner.direction
    >>> errors = chord_errors(corner, ends, lo=0, hi=2, direction=np.array([1.0, 0.0, 1.0]) / np.sqrt(2),
    ...                       length_m=np.sqrt(2))
    >>> round(errors.position_m, 6), round(errors.direction_rms_rad, 6)
    (0.707107, 0.785398)
    """
    weights = source.coefficient0[lo:hi] / source.coefficient0[lo:hi].sum()
    position_error = time_error = 0.
    for points_m, times_ns in ((source.start_m[lo:hi], source.start_ns[lo:hi]),
                               (ends_m[lo:hi], source.end_ns[lo:hi])):
        # s = clip((p - x_a) . v, 0, L); distance of p from the chord
        from_start_m = points_m - source.start_m[lo]
        along_m = np.clip(from_start_m @ direction, 0., length_m)
        position_error = max(position_error, float(np.max(np.linalg.norm(
            from_start_m - along_m[:, None] * direction, axis=1))))
        # clock linear along the chord: t_a + s/L (t'_{b-1} - t_a)
        chord_time_ns = source.start_ns[lo] + along_m / length_m * (source.end_ns[hi - 1] - source.start_ns[lo])
        time_error = max(time_error, float(np.max(abs(times_ns - chord_time_ns))))
    # delta_u^2 = sum_i w_i arccos^2(u_i . v)
    angles = np.arccos(np.clip(source.direction[lo:hi] @ direction, -1., 1.))
    direction_rms = float(np.sqrt(weights @ (angles * angles)))
    beta = source.beta[lo:hi]
    return ChordErrors(position_m=position_error, time_ns=time_error, direction_rms_rad=direction_rms,
                       beta_range=beta.max() - beta.min())


def chord_accepted(source: SpectralLightElements, errors: ChordErrors, *, lo: int, hi: int,
                   length_m: float, config: PrimaryPolylineConfig, phase_indices: np.ndarray) -> bool:
    r"""Whether the chord of the steps ``lo`` to ``hi - 1`` replaces them (step 4).

    True when :math:`L` and the errors are within ``config``, no node index
    has :math:`\beta_{min} n_b \le 1 < \beta_{max} n_b`, the light per metre
    :math:`d_i = c_{0,i}/\ell_i` has :math:`\max d_i - \min d_i \le`
    ``yield_relative_tolerance`` :math:`\sum_i w_i d_i`, and every step has
    :math:`c_{2,i}\beta_i^2 = -c_{0,i}` within :data:`BETA_CONSISTENCY_RTOL`.

    Parameters
    ----------
    source : lighthit.sources.SpectralLightElements
        The steps.
    errors : ChordErrors
        Errors of the chord.
    lo, hi : int
        Steps :math:`[a, b)`.
    length_m : float
        :math:`L`, m.
    config : PrimaryPolylineConfig
        The tolerances.
    phase_indices : (B,) array
        :math:`n_b`.

    Returns
    -------
    bool

    Example
    -------
    >>> track = example_track()
    >>> errors = ChordErrors(position_m=0.0, time_ns=0.0, direction_rms_rad=0.0, beta_range=0.0)
    >>> chord_accepted(track, errors, lo=0, hi=4, length_m=4.0, config=PrimaryPolylineConfig(),
    ...                phase_indices=np.array([1.34]))
    True
    """
    beta = source.beta[lo:hi]
    beta_min, beta_max = beta.min(), beta.max()
    crosses_threshold = np.any((beta_min * phase_indices <= 1.) & (beta_max * phase_indices > 1.))
    weights = source.coefficient0[lo:hi] / source.coefficient0[lo:hi].sum()
    light_per_m = source.coefficient0[lo:hi] / source.length_m[lo:hi]
    beta_consistent = np.allclose(-source.coefficient2[lo:hi] * beta ** 2, source.coefficient0[lo:hi],
                                  rtol=BETA_CONSISTENCY_RTOL, atol=0.)
    return bool(length_m <= config.max_length_m
                and errors.position_m <= config.position_tolerance_m
                and errors.time_ns <= config.time_tolerance_ns
                and errors.direction_rms_rad <= config.direction_rms_tolerance_rad
                and errors.beta_range <= config.beta_tolerance and not crosses_threshold
                and np.ptp(light_per_m) <= config.yield_relative_tolerance * (weights @ light_per_m)
                and beta_consistent)


def fit_primary_polyline(source: SpectralLightElements, *, config: PrimaryPolylineConfig | None = None,
                         phase_indices: np.ndarray = ()) -> PrimaryPolylineFit:
    r"""The steps of one primary as a connected polyline of straight pieces (steps 1-5).

    Parameters
    ----------
    source : lighthit.sources.SpectralLightElements
        Steps of one particle (one ``uid``), in time order, each with
        ``end_ns >= start_ns``.
    config : PrimaryPolylineConfig, optional
        Tolerances; the defaults if omitted.
    phase_indices : (B,) array
        :math:`n_b` of the wavelength nodes for the threshold rule of step 4;
        none by default.

    Returns
    -------
    PrimaryPolylineFit
        The pieces as elements with ``cone_model`` of the steps; their
        provenance records the tolerances (``primary_polyline``).

    Example
    -------
    Four steps of 1 m along one line become one piece:

    >>> fit = fit_primary_polyline(example_track())
    >>> fit.ranges, fit.elements.length_m
    (array([[0, 4]]), array([4.]))
    """
    config = config or PrimaryPolylineConfig()
    phases = np.asarray(phase_indices, float)
    if phases.ndim != 1 or not np.isfinite(phases).all() or np.any(phases <= 0):
        raise ValueError("phase_indices must be a vector of positive finite indices")
    if len(np.unique(source.uid)) != 1:
        raise ValueError("provide one primary trajectory UID")
    if np.any(np.diff(source.start_ns) < 0) or np.any(source.end_ns < source.start_ns):
        raise ValueError("primary times must be ordered with nonnegative duration")
    ends_m = source.start_m + source.length_m[:, None] * source.direction
    path_m = np.r_[0., np.cumsum(source.length_m)]
    pieces: list[PolylinePiece] = []

    def split(lo: int, hi: int) -> None:
        """Steps 2-4 on the steps [lo, hi): one piece, or the two halves of the path."""
        if hi - lo == 1:
            zero = ChordErrors(position_m=0., time_ns=0., direction_rms_rad=0., beta_range=0.)
            pieces.append(PolylinePiece(lo=lo, hi=hi, direction=source.direction[lo],
                                        length_m=source.length_m[lo], beta=source.beta[lo], errors=zero))
            return
        # 2. chord from x_a to e_{b-1}
        c0 = source.coefficient0[lo:hi].sum()
        c2 = source.coefficient2[lo:hi].sum()
        chord_m = ends_m[hi - 1] - source.start_m[lo]
        length_m = np.linalg.norm(chord_m)
        if length_m > 0 and c0 > 0 and c2 < 0:
            # 3-4. errors and acceptance
            direction = chord_m / length_m
            errors = chord_errors(source, ends_m, lo=lo, hi=hi, direction=direction, length_m=length_m)
            if chord_accepted(source, errors, lo=lo, hi=hi, length_m=length_m, config=config,
                              phase_indices=phases):
                # 5. beta_eff = sqrt(-C0/C2)
                pieces.append(PolylinePiece(lo=lo, hi=hi, direction=direction, length_m=length_m,
                                            beta=float(np.sqrt(-c0 / c2)), errors=errors))
                return
        middle = int(np.searchsorted(path_m, .5 * (path_m[lo] + path_m[hi])))
        middle = min(hi - 1, max(lo + 1, middle))
        split(lo, middle)
        split(middle, hi)

    # 1. connected runs, then steps 2-4 in every run
    runs = connected_runs(source, ends_m)
    for lo, hi in zip(runs[:-1], runs[1:]):
        split(int(lo), int(hi))

    # 5. the pieces as elements with the light of their steps
    ranges = np.asarray([(piece.lo, piece.hi) for piece in pieces], dtype=np.int64)
    lo, hi = ranges.T
    elements = SpectralLightElements(
        start_m=source.start_m[lo].copy(), direction=np.asarray([piece.direction for piece in pieces]),
        length_m=np.asarray([piece.length_m for piece in pieces]),
        coefficient0=np.asarray([source.coefficient0[a:b].sum() for a, b in ranges]),
        coefficient2=np.asarray([source.coefficient2[a:b].sum() for a, b in ranges]),
        beta=np.asarray([piece.beta for piece in pieces]), start_ns=source.start_ns[lo].copy(),
        end_ns=source.end_ns[hi - 1].copy(), row_index=source.row_index[lo], uid=source.uid[lo],
        reference_phase_index=source.reference_phase_index, cone_model=source.cone_model,
        provenance={**(source.provenance or {}), "primary_polyline": vars(config)})
    return PrimaryPolylineFit(elements=elements, ranges=ranges, errors=[piece.errors for piece in pieces],
                              connected_runs=len(runs) - 1, original_elements=len(source))


def example_track() -> SpectralLightElements:
    """Four steps of 1 m along z at beta = 1, for the examples.

    Returns
    -------
    lighthit.sources.SpectralLightElements
        Steps with :math:`c_0 = 1`, :math:`c_2 = -1`, ``cone_model="spectral"``.

    Example
    -------
    >>> len(example_track()), float(example_track().length_m.sum())
    (4, 4.0)
    """
    count = 4
    start_ns = np.arange(count) / C_VACUUM_M_PER_NS
    return SpectralLightElements(
        start_m=np.column_stack((np.zeros(count), np.zeros(count), np.arange(count, dtype=float))),
        direction=np.tile([0.0, 0.0, 1.0], (count, 1)), length_m=np.ones(count),
        coefficient0=np.ones(count), coefficient2=-np.ones(count), beta=np.ones(count),
        start_ns=start_ns, end_ns=start_ns + 1 / C_VACUUM_M_PER_NS, row_index=np.arange(count),
        uid=np.ones(count, int), cone_model="spectral")
