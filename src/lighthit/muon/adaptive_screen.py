r"""Choice of the OMs for the full muon solve from the preview, in rounds that check the preview against the solved OMs.

Why
---
The full solve of a muon event is expensive: on the golden 1 TeV muon it
takes 0.38 s per OM (518 s for the 1364 OMs that the selection leaves out,
``scripts/muon_preview/selection.txt``), and 32 of the 1440 OMs reach the
threshold. The preview (:mod:`lighthit.muon.preview`) estimates
every OM cheaply, but it is an estimate with a sampling spread, not a bound.
The screen solves the OMs that the preview puts near or above the threshold
with a margin, then compares the solved charges with the preview: where the
preview was too low, the margin grows and more OMs are solved. OMs left out
keep their preview charge, marked as such; nothing is certified dark.

Notation
--------
===========================  ====================================  ======
symbol                       name in the code                      unit
===========================  ====================================  ======
:math:`T`                    ``threshold``                         pe
:math:`Q^{(0)}_j`            direct charge of OM :math:`j` plus    pe
                             the light of other sources
                             (``direct_and_known_pe``, ``known``)
:math:`P_j`                  preview scattered charge, orders 1    pe
                             and :math:`\ge 2` (``scattered``)
:math:`F_j`                  solved charge of all orders plus the  pe
                             other sources (``total``)
:math:`F^{s}_j`              solved scattered charge               pe
                             (``solved_scattered``)
:math:`m`                    margin ``margin``, from               1
                             ``scatter_margin``
:math:`s`                    ``feedback_safety``                   1
:math:`R`                    number of OMs (``count``)             1
===========================  ====================================  ======

``REACH_FRACTION`` (:data:`lighthit.muon.preview.REACH_FRACTION`) and
``BLIND_FRACTION`` are fractions of :math:`T`; their roles are in step 3.

Method
------
1. **Scores** (:func:`preview_scores`): :math:`Q^{(0)}_j`, :math:`P_j`
   (negative preview values count as 0) and the forced OMs of the preview
   (also those with a non-finite preview).
2. **Sentinels** (:func:`string_sentinels`): on every string the OM with the
   largest :math:`Q^{(0)} + P` is solved if that reaches
   ``sentinel_fraction`` :math:`T`; if no OM would be solved at all, the
   largest one is.
3. **Rounds**, at most ``max_rounds`` + 1: the OMs with the score
   (:meth:`PreviewScores.score`, chosen by :func:`wanted_oms`)

   .. math::
       Q^{(0)}_j + m P_j \ge T,

   the forced ones and the sentinels are solved, each OM once
   (``evaluate``). After every round (:func:`round_feedback`):

   * a solved OM with a score below :math:`T` but :math:`F_j \ge T` (a
     surprise) forces every OM of its cluster;
   * on the *informative* OMs, :math:`Q^{(0)}_j < T` and
     :math:`F_j \ge` ``REACH_FRACTION`` :math:`T`
     (:data:`lighthit.muon.preview.REACH_FRACTION`), the margin grows to
     :math:`m \leftarrow \max\big(m,\ s \max_j F^s_j/P_j\big)`;
   * if that exceeds ``maximum_margin`` (:data:`FALLBACK_MARGIN`), or an
     informative OM had no preview (:math:`P_j \le` ``BLIND_FRACTION``
     :math:`T`) but :math:`F^s_j >` ``REACH_FRACTION`` :math:`T`
     (:data:`FALLBACK_BLIND`), every OM is forced.

   The rounds stop when a round adds no OM. In the last allowed round, or at
   :math:`T = 0`, every OM is solved if any is still wanted
   (:data:`FALLBACK_LIMIT`).
4. **Audit** (``audit_all_rejected``, :func:`solve_rejected`): every OM left
   out is solved too, and those above :math:`T` are recorded; for
   measurements of the screen. The record of the whole screen is made by
   :func:`screen_audit`.

Measurements on the golden muons: ``scripts/muon_preview/selection.py``;
documentation: ``docs/muon-preview.md``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from time import perf_counter
from typing import TYPE_CHECKING, Callable, NamedTuple

import numpy as np

from .preview import REACH_FRACTION

if TYPE_CHECKING:
    from ..receiver import DetectorArray
    from .preview import Preview

#: A preview scattered charge at or below this part of the threshold counts
#: as no preview at all (step 3). It guards the ratio :math:`F^s_j / P_j`
#: against a division by a vanishing :math:`P_j`. The value does not change
#: the *blind* test for an informative OM with :math:`F^s_j >`
#: ``REACH_FRACTION`` :math:`T`: if :math:`P_j \le T\,` ``REACH_FRACTION``
#: ``/ maximum_margin`` (:math:`(1/8)/128 = 1/1024\,T` for the defaults,
#: ``REACH_FRACTION`` = 1/8) the ratio would
#: exceed ``maximum_margin`` and force the same fallback, every OM. It does
#: decide for an informative OM with :math:`F^s_j \le` ``REACH_FRACTION``
#: :math:`T` and :math:`P_j` between ``BLIND_FRACTION`` :math:`T` and that
#: bound: such an OM enters the ratio. The value 1e-8 is far below the bound
#: and was chosen by hand (open: no measurement fixes it).
BLIND_FRACTION = 1e-8

#: Step 3, last round or :math:`T = 0`: OMs are still wanted.
FALLBACK_LIMIT = 'all OMs: threshold zero or last round reached'
#: Step 3, third rule: an informative OM above ``REACH_FRACTION`` :math:`T`
#: had no preview scattered charge.
FALLBACK_BLIND = 'all OMs: an OM above REACH_FRACTION T had no preview scattered charge'
#: Step 3, third rule: the margin :math:`s \max_j F^s_j / P_j` exceeds
#: ``maximum_margin``.
FALLBACK_MARGIN = 'all OMs: the required margin exceeds maximum_margin'


@dataclass(frozen=True)
class AdaptiveScreenConfig:
    """Margins of the preview-driven OM selection and its rounds.

    Every default was chosen by hand (open: no recorded run fixes any of
    them). The selection is measured on the golden muons with
    ``scatter_margin=2``, the value that :class:`lighthit.muon.MuonTransport`
    passes (``scripts/muon_preview/selection.py``, results in
    ``docs/muon-preview.md``, section Selection); the default 4 starts more
    cautiously, with a wider selection.

    Attributes
    ----------
    scatter_margin : float
        Initial margin :math:`m \\ge 1` on the preview scattered charge. At
        :math:`m = 4` an OM is solved when the preview charge is a quarter
        of what the threshold needs.
    feedback_safety : float
        Factor :math:`s \\ge 1` on the largest observed ratio of the solved
        to the preview scattered charge: the margin is set 50 % above the
        worst preview seen.
    sentinel_fraction : float
        Part of the threshold that the brightest OM of a string must reach
        to be solved as a sentinel; 1/64 is 1.6 % of :math:`T`, so one OM of
        a string that carries a few per cent of the threshold is solved.
    max_rounds : int
        Rounds after the first; the last one solves every OM if any is still
        wanted.
    maximum_margin : float
        A margin above this forces every OM: an OM with :math:`Q^{(0)}_j = 0`
        is solved when :math:`P_j \\ge T/m`, which at :math:`m = 128` is 0.8 %
        of :math:`T`. That this solves nearly every OM with any preview charge
        is an estimate, not a measurement.
    audit_all_rejected : bool
        Solve the OMs left out too (step 4).
    """
    scatter_margin: float = 4.
    feedback_safety: float = 1.5
    sentinel_fraction: float = 1 / 64
    max_rounds: int = 3
    maximum_margin: float = 128.
    audit_all_rejected: bool = False

    def __post_init__(self):
        for name in ('scatter_margin', 'feedback_safety', 'sentinel_fraction', 'maximum_margin'):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite, got {getattr(self, name)}")
        if self.scatter_margin < 1:
            raise ValueError(f"scatter_margin must be >= 1, got {self.scatter_margin}")
        if self.feedback_safety < 1:
            raise ValueError(f"feedback_safety must be >= 1, got {self.feedback_safety}")
        if not 0 <= self.sentinel_fraction <= 1:
            raise ValueError(f"sentinel_fraction must be in [0, 1], got {self.sentinel_fraction}")
        if self.maximum_margin < self.scatter_margin:
            raise ValueError(f"maximum_margin must be >= scatter_margin ({self.scatter_margin}), "
                             f"got {self.maximum_margin}")
        if self.max_rounds < 1:
            raise ValueError(f"max_rounds must be >= 1, got {self.max_rounds}")


@dataclass(frozen=True)
class DetectorGroups:
    """Cluster and string label of every OM.

    Attributes
    ----------
    clusters : (R,) array
        Cluster label of every OM.
    strings : (R,) array
        String label of every OM (unique within a cluster).
    """
    clusters: np.ndarray
    strings: np.ndarray

    def __iter__(self):
        """Iterate as ``clusters, strings``, so that the pair can be unpacked."""
        return iter((self.clusters, self.strings))


@dataclass
class PreviewScores:
    """The parts of the score of every OM (step 1).

    Attributes
    ----------
    charge_pe : (R, 3) array
        Charge of orders 0, 1, :math:`\\ge 2`, pe: the preview as given, then
        the solved charge of every OM that a round solves (the rounds write
        into it).
    direct_and_known_pe : (R,) array
        :math:`Q^{(0)}_j`, pe: the preview direct charge (negative values
        count as 0) plus the light of the other sources ``known``.
    scattered : (R,) array
        :math:`P_j`, pe.
    known : (R,) array
        Light of the other sources, pe.
    forced : (R,) bool array
        Forced by the preview; the rounds add the reopened clusters.
    """
    charge_pe: np.ndarray
    direct_and_known_pe: np.ndarray
    scattered: np.ndarray
    known: np.ndarray
    forced: np.ndarray

    def score(self, margin: float) -> np.ndarray:
        r"""The score of step 3 of every OM,

        .. math::
            Q^{(0)}_j + m P_j .

        An OM whose score is :math:`\ge T` is solved.

        Parameters
        ----------
        margin : float
            :math:`m \ge 1`.

        Returns
        -------
        (R,) array
            pe.

        Example
        -------
        :math:`Q^{(0)} = (0.2,\ 0)`, :math:`P = (0.1,\ 0.05)` and :math:`m = 4`
        give :math:`0.2 + 0.4 = 0.6` and :math:`0.2`:

        >>> scores = PreviewScores(charge_pe=np.zeros((2, 3)), direct_and_known_pe=np.array([0.2, 0.0]),
        ...                        scattered=np.array([0.1, 0.05]), known=np.zeros(2),
        ...                        forced=np.zeros(2, bool))
        >>> scores.score(4.0).round(12).tolist()
        [0.6, 0.2]
        """
        return self.direct_and_known_pe + margin * self.scattered


@dataclass(frozen=True)
class RoundFeedback:
    """What one solved round tells (step 3).

    Attributes
    ----------
    surprises : (S,) int array
        Solved OMs with :math:`Q^{(0)}_j + m P_j < T` but solved charge
        :math:`F_j \\ge T`.
    reopened_clusters : (C,) array
        Their clusters.
    margin : float
        Margin for the next round.
    fallback : str or None
        Why every OM is forced, if it is.
    """
    surprises: np.ndarray
    reopened_clusters: np.ndarray
    margin: float
    fallback: str | None


@dataclass(frozen=True)
class SolvedRound:
    """Record of one round of step 3, as written to the audit.

    Attributes
    ----------
    round : int
        Index of the round, from 0.
    indices : list of int
        OMs solved in this round.
    receivers : int
        Their number.
    solve_seconds : float
        Wall time of the solve and the feedback, s.
    active_in_batch : int
        Solved OMs with :math:`F_j \\ge T`.
    surprises : list of int
        The surprises of :class:`RoundFeedback`.
    reopened_clusters : list
        Clusters forced by the surprises.
    margin_before, margin_after : float
        :math:`m` of this round and of the next.
    """
    round: int
    indices: list
    receivers: int
    solve_seconds: float
    active_in_batch: int
    surprises: list
    reopened_clusters: list
    margin_before: float
    margin_after: float


@dataclass(frozen=True)
class RejectedAudit:
    """Record of step 4, as written to the audit.

    Attributes
    ----------
    indices : list of int
        OMs that the rounds left out and step 4 solved.
    receivers : int
        Their number.
    solve_seconds : float
        Wall time of the solve, s.
    recovered_active : list of int
        Those with solved charge :math:`\\ge T`.
    round : str
        Constant label of this record among the rounds.
    """
    indices: list
    receivers: int
    solve_seconds: float
    recovered_active: list
    round: str = 'complete rejected audit'


@dataclass(frozen=True)
class ScreenAudit:
    """What the screen did, for the measurements of the selection.

    Attributes
    ----------
    config : dict
        The :class:`AdaptiveScreenConfig` as a dict.
    rounds : list
        :class:`SolvedRound` of step 3, then :class:`RejectedAudit` if step 4
        ran.
    margin : float
        Margin after the last round.
    initial_score_candidates : int
        OMs with :math:`Q^{(0)}_j + m P_j \\ge T` at the starting margin.
    forced_by_preview : int
        OMs with ``forced`` set in the preview; OMs forced only by a
        non-finite preview value are not counted.
    sentinel_oms : list of int
        The sentinels of step 2.
    solved_receivers : int
        Number of solved OMs.
    preview_only_receivers : int
        Number of OMs that keep their preview charge.
    fallback : str or None
        Why every OM was forced, if it was.
    all_rejections_audited : bool
        Every OM is solved.
    inactivity_certified : bool
        Always False: an OM left out is not certified dark.
    guarantee_scope : str
        What the selection guarantees: a preview estimate, sentinels and
        reopening of clusters by the solved OMs; an OM above :math:`T` that
        none of them points to can be missed.
    """
    config: dict
    rounds: list
    margin: float
    initial_score_candidates: int
    forced_by_preview: int
    sentinel_oms: list
    solved_receivers: int
    preview_only_receivers: int
    fallback: str | None
    all_rejections_audited: bool
    inactivity_certified: bool = False
    guarantee_scope: str = ('preview estimate with sentinels and reopening of clusters by the '
                            'solved OMs; no guarantee that an unseen peak is found')

    def as_dict(self) -> dict:
        """The audit as plain dicts and lists, for metadata files."""
        return asdict(self)


@dataclass(frozen=True)
class WantedRound:
    """The OMs of one round (step 3).

    Attributes
    ----------
    score : (R,) array
        :math:`Q^{(0)}_j + m P_j` of this round, pe.
    indices : (S,) int array
        OMs to solve now: wanted and not yet solved.
    fallback : str or None
        :data:`FALLBACK_LIMIT` if every OM was made wanted, else None.
    """
    score: np.ndarray
    indices: np.ndarray
    fallback: str | None


@dataclass(frozen=True)
class RoundOutcome:
    """What :func:`solve_round` returns.

    Attributes
    ----------
    record : SolvedRound
        The round, for the audit.
    feedback : RoundFeedback
        What the round tells for the next one.
    """
    record: SolvedRound
    feedback: RoundFeedback


class ScreenResult(NamedTuple):
    """Result of :func:`adaptive_candidates`; a tuple that unpacks as ``charge_pe, evaluated, audit``.

    It stays a tuple because the route unpacks it into its own record.

    Attributes
    ----------
    charge_pe : (R, 3) array
        Solved charge of orders 0, 1, :math:`\\ge 2` of the solved OMs; the
        preview for the others.
    evaluated : (R,) bool array
        Solved OMs.
    audit : dict
        :meth:`ScreenAudit.as_dict`, a plain dict because it is written to the
        metadata of the response: configuration, rounds, final margin,
        counts, fallback.
    """
    charge_pe: np.ndarray
    evaluated: np.ndarray
    audit: dict


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def adaptive_candidates(preview: Preview, detector: DetectorArray, threshold: float,
                        evaluate: Callable[[np.ndarray], np.ndarray],
                        config: AdaptiveScreenConfig | None = None,
                        extra_charge: np.ndarray | None = None) -> ScreenResult:
    """Solve the OMs that the preview and the solved OMs point to, each once.

    Parameters
    ----------
    preview : Preview
        ``charge_components_pe`` (R, 3) with the direct charge in column 0,
        and ``forced``.
    detector : DetectorArray
        ``positions_m`` and ``identifiers`` (``cluster_id``, ``string_id``).
    threshold : float
        :math:`T \\ge 0`, pe; it applies to the charge of the whole event.
    evaluate : callable
        ``evaluate(indices)`` returns the solved charge (len, 3) of orders 0,
        1, :math:`\\ge 2` of those OMs.
    config : AdaptiveScreenConfig, optional
        Margins and rounds of the screen; default ``AdaptiveScreenConfig()``.
    extra_charge : (R,) array, optional
        Light of other sources of the same event, pe; it enters every
        comparison with the threshold. None is the same as zero.

    Returns
    -------
    ScreenResult

    Example
    -------
    Two OMs on one string; only the first is near the threshold:

    >>> from types import SimpleNamespace
    >>> detector = SimpleNamespace(positions_m=np.zeros((2, 3)),
    ...     identifiers=dict(cluster_id=np.zeros(2, int), string_id=np.zeros(2, int)))
    >>> preview = SimpleNamespace(charge_components_pe=np.array([[0.0, 0.2, 0.1], [0.0, 1e-4, 0.0]]),
    ...                           forced=np.zeros(2, bool))
    >>> truth = np.array([[0.0, 0.3, 0.2], [0.0, 1e-4, 0.0]])
    >>> result = adaptive_candidates(preview, detector, threshold=0.5, evaluate=lambda ids: truth[ids])
    >>> result.evaluated.tolist(), result.audit['margin']
    ([True, False], 4.0)
    """
    config = config or AdaptiveScreenConfig()
    count = len(detector.positions_m)
    check_detector_and_threshold(count, threshold)
    groups = detector_groups(detector)

    # 1. scores
    scores = preview_scores(preview, extra_charge, count)
    evaluated = np.zeros(count, bool)
    margin = config.scatter_margin

    # 2. sentinels
    sentinel = string_sentinels(scores.direct_and_known_pe, scores.scattered, clusters=groups.clusters,
                                strings=groups.strings, threshold=threshold,
                                sentinel_fraction=config.sentinel_fraction)
    ensure_one_solved(scores, margin=margin, threshold=threshold, sentinel=sentinel)

    # 3. rounds: each solves the wanted OMs, writes their F into scores.charge_pe and
    #    evaluated, and forces the reopened clusters (scores.forced); returns the new margin
    history: list = []
    fallback = None
    for iteration in range(config.max_rounds + 1):
        wanted = wanted_oms(scores, margin=margin, sentinel=sentinel, threshold=threshold,
                            evaluated=evaluated, last_round=iteration == config.max_rounds)
        fallback = wanted.fallback or fallback
        if not len(wanted.indices):
            break
        outcome = solve_round(evaluate, wanted.indices, iteration=iteration, scores=scores,
                              evaluated=evaluated, score=wanted.score, clusters=groups.clusters,
                              threshold=threshold, margin=margin, config=config)
        fallback = outcome.feedback.fallback or fallback
        history.append(outcome.record)
        margin = outcome.feedback.margin

    # 4. audit of the OMs left out: solves them too (writes into scores.charge_pe, evaluated)
    if config.audit_all_rejected and np.any(~evaluated):
        history.append(solve_rejected(evaluate, scores, evaluated, threshold=threshold))

    audit = screen_audit(config=config, history=history, scores=scores, preview=preview,
                         sentinel=sentinel, evaluated=evaluated, margin=margin,
                         fallback=fallback, threshold=threshold)
    return ScreenResult(charge_pe=scores.charge_pe, evaluated=evaluated, audit=audit.as_dict())


def check_detector_and_threshold(count: int, threshold: float) -> None:
    """Refuse a detector without OMs and a threshold that is negative or not finite.

    Example
    -------
    >>> check_detector_and_threshold(3, 0.5)
    >>> check_detector_and_threshold(0, 0.5)
    Traceback (most recent call last):
    ValueError: the detector has no OMs
    """
    if count == 0:
        raise ValueError("the detector has no OMs")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError(f"threshold must be finite and >= 0, got {threshold}")


def wanted_oms(scores: PreviewScores, *, margin: float, sentinel: np.ndarray, threshold: float,
               evaluated: np.ndarray, last_round: bool) -> WantedRound:
    r"""The OMs to solve in a round: the score, the forced ones and the sentinels (step 3).

    An OM is wanted if :math:`Q^{(0)}_j + m P_j \ge T`, or it is forced, or
    it is a sentinel. In the last allowed round, or at :math:`T = 0`, if any
    OM is wanted that is not solved yet, every OM is wanted
    (:data:`FALLBACK_LIMIT`). Solved OMs are never returned again.

    Parameters
    ----------
    scores : PreviewScores
        Step 1; ``forced`` includes the clusters reopened by earlier rounds.
    margin : float
        :math:`m` of this round.
    sentinel : (R,) bool array
        Sentinels of step 2.
    threshold : float
        :math:`T`, pe.
    evaluated : (R,) bool array
        Solved OMs.
    last_round : bool
        This is round ``max_rounds``.

    Returns
    -------
    WantedRound

    Example
    -------
    :math:`Q^{(0)} + 4P = (0.2 + 0.4,\ 0.1)` against :math:`T = 0.5`: only OM 0.
    In the last round the same state wants every OM that is not solved:

    >>> scores = PreviewScores(charge_pe=np.zeros((2, 3)), direct_and_known_pe=np.array([0.2, 0.0]),
    ...                        scattered=np.array([0.1, 0.025]), known=np.zeros(2),
    ...                        forced=np.zeros(2, bool))
    >>> wanted = wanted_oms(scores, margin=4.0, sentinel=np.zeros(2, bool), threshold=0.5,
    ...                     evaluated=np.zeros(2, bool), last_round=False)
    >>> wanted.indices.tolist(), wanted.fallback
    ([0], None)
    >>> wanted = wanted_oms(scores, margin=4.0, sentinel=np.zeros(2, bool), threshold=0.5,
    ...                     evaluated=np.zeros(2, bool), last_round=True)
    >>> wanted.indices.tolist(), wanted.fallback
    ([0, 1], 'all OMs: threshold zero or last round reached')
    """
    score = scores.score(margin)
    wanted = (score >= threshold) | scores.forced | sentinel
    fallback = None
    if (threshold == 0 or last_round) and np.any(wanted & ~evaluated):
        wanted[:] = True
        fallback = FALLBACK_LIMIT
    return WantedRound(score=score, indices=np.flatnonzero(wanted & ~evaluated), fallback=fallback)


def ensure_one_solved(scores: PreviewScores, *, margin: float, threshold: float,
                      sentinel: np.ndarray) -> None:
    r"""Mark the OM with the largest :math:`Q^{(0)} + P` as a sentinel if no OM would be solved (step 2).

    Changes ``sentinel`` in place.

    Parameters
    ----------
    scores : PreviewScores
        Step 1.
    margin : float
        :math:`m`.
    threshold : float
        :math:`T`, pe.
    sentinel : (R,) bool array
        Sentinels of :func:`string_sentinels`.

    Example
    -------
    >>> scores = PreviewScores(charge_pe=np.zeros((2, 3)), direct_and_known_pe=np.array([0.0, 0.2]),
    ...                        scattered=np.zeros(2), known=np.zeros(2), forced=np.zeros(2, bool))
    >>> sentinel = np.zeros(2, bool)
    >>> ensure_one_solved(scores, margin=4.0, threshold=1.0, sentinel=sentinel)
    >>> sentinel.tolist()
    [False, True]
    """
    score = scores.score(margin)
    if not np.any((score >= threshold) | scores.forced | sentinel):
        sentinel[int(np.argmax(scores.direct_and_known_pe + scores.scattered))] = True


def solve_round(evaluate: Callable[[np.ndarray], np.ndarray], new: np.ndarray, *, iteration: int,
                scores: PreviewScores, evaluated: np.ndarray, score: np.ndarray,
                clusters: np.ndarray, threshold: float, margin: float,
                config: AdaptiveScreenConfig) -> RoundOutcome:
    r"""Solve the OMs ``new``, learn from them and force what the feedback asks for (step 3).

    Writes the solved charge into ``scores.charge_pe`` and ``evaluated``, and
    the reopened clusters, or every OM at a fallback, into ``scores.forced``.

    Parameters
    ----------
    evaluate : callable
        ``evaluate(indices)`` -> (len, 3), pe.
    new : (S,) int array
        OMs to solve in this round.
    iteration : int
        Index of the round.
    scores : PreviewScores
        Step 1; changed in place.
    evaluated : (R,) bool array
        Solved OMs; changed in place.
    score : (R,) array
        :math:`Q^{(0)}_j + m P_j` of this round.
    clusters : (R,) array
        Cluster labels.
    threshold : float
        :math:`T`, pe.
    margin : float
        :math:`m` of this round.
    config : AdaptiveScreenConfig

    Returns
    -------
    RoundOutcome

    Example
    -------
    One OM with :math:`P = 0.2` is solved to :math:`F^s = 0.8`, a ratio 4; the
    margin becomes :math:`s \cdot 4 = 6`:

    >>> scores = PreviewScores(charge_pe=np.zeros((2, 3)), direct_and_known_pe=np.zeros(2),
    ...                        scattered=np.array([0.2, 0.0]), known=np.zeros(2),
    ...                        forced=np.zeros(2, bool))
    >>> evaluated = np.zeros(2, bool)
    >>> outcome = solve_round(lambda ids: np.array([[0.0, 0.8, 0.0]]), np.array([0]),
    ...     iteration=0, scores=scores, evaluated=evaluated, score=np.array([0.8, 0.0]),
    ...     clusters=np.zeros(2, int), threshold=1.0, margin=4.0, config=AdaptiveScreenConfig())
    >>> evaluated.tolist(), outcome.record.margin_before, outcome.feedback.margin
    ([True, False], 4.0, 6.0)
    """
    began = perf_counter()
    solved_pe = solved_charge(evaluate, new)
    scores.charge_pe[new] = solved_pe
    evaluated[new] = True
    total = solved_pe.sum(1) + scores.known[new]
    feedback = round_feedback(new, solved_pe=solved_pe, total=total, score=score,
                              direct_and_known_pe=scores.direct_and_known_pe,
                              scattered=scores.scattered, clusters=clusters, threshold=threshold,
                              margin=margin, config=config)
    force_reopened_clusters(scores, feedback, clusters=clusters)
    record = round_record(iteration, new, total=total, feedback=feedback, threshold=threshold,
                          margin=margin, seconds=perf_counter() - began)
    return RoundOutcome(record=record, feedback=feedback)


def force_reopened_clusters(scores: PreviewScores, feedback: RoundFeedback, *,
                            clusters: np.ndarray) -> None:
    """Force the OMs of the reopened clusters, or every OM at a fallback (step 3).

    Changes ``scores.forced`` in place.

    Example
    -------
    >>> scores = PreviewScores(charge_pe=np.zeros((3, 3)), direct_and_known_pe=np.zeros(3),
    ...                        scattered=np.zeros(3), known=np.zeros(3), forced=np.zeros(3, bool))
    >>> feedback = RoundFeedback(surprises=np.array([0]), reopened_clusters=np.array([7]),
    ...                          margin=4.0, fallback=None)
    >>> force_reopened_clusters(scores, feedback, clusters=np.array([7, 7, 8]))
    >>> scores.forced.tolist()
    [True, True, False]
    """
    for cluster in feedback.reopened_clusters:
        scores.forced |= clusters == cluster
    if feedback.fallback is not None:
        scores.forced[:] = True


def round_record(iteration: int, new: np.ndarray, *, total: np.ndarray, feedback: RoundFeedback,
                 threshold: float, margin: float, seconds: float) -> SolvedRound:
    r"""The audit record of one round: the OMs solved, those with :math:`F_j \ge T`, the feedback.

    Example
    -------
    >>> feedback = RoundFeedback(surprises=np.array([], int), reopened_clusters=np.array([], int),
    ...                          margin=6.0, fallback=None)
    >>> record = round_record(0, np.array([3, 5]), total=np.array([0.2, 1.5]), feedback=feedback,
    ...                       threshold=1.0, margin=4.0, seconds=0.0)
    >>> record.indices, record.active_in_batch, record.margin_after
    ([3, 5], 1, 6.0)
    """
    return SolvedRound(round=iteration, indices=new.tolist(), receivers=len(new),
                       solve_seconds=seconds, active_in_batch=int(np.sum(total >= threshold)),
                       surprises=feedback.surprises.tolist(),
                       reopened_clusters=feedback.reopened_clusters.tolist(),
                       margin_before=margin, margin_after=feedback.margin)


def solve_rejected(evaluate: Callable[[np.ndarray], np.ndarray], scores: PreviewScores,
                   evaluated: np.ndarray, *, threshold: float) -> RejectedAudit:
    r"""Solve every OM that is still left out and record those above :math:`T` (step 4).

    Writes the solved charge into ``scores.charge_pe`` and ``evaluated``.

    An OM is recorded when its solved charge alone is :math:`\ge T`; the light
    of the other sources ``scores.known`` is not added here, unlike
    :math:`F_j` in step 3 (see ``test_adaptive_screen.py``, the strict xfail).

    Parameters
    ----------
    evaluate : callable
        ``evaluate(indices)`` -> (len, 3), pe.
    scores : PreviewScores
        Step 1; ``charge`` is changed in place.
    evaluated : (R,) bool array
        Solved OMs; changed in place to all True.
    threshold : float
        :math:`T`, pe.

    Returns
    -------
    RejectedAudit

    Example
    -------
    >>> scores = PreviewScores(charge_pe=np.zeros((2, 3)), direct_and_known_pe=np.zeros(2), scattered=np.zeros(2),
    ...                        known=np.zeros(2), forced=np.zeros(2, bool))
    >>> evaluated = np.array([True, False])
    >>> audit = solve_rejected(lambda ids: np.array([[0.0, 2.0, 0.0]]), scores, evaluated, threshold=1.0)
    >>> audit.recovered_active, evaluated.tolist()
    ([1], [True, True])
    """
    remaining = np.flatnonzero(~evaluated)
    began = perf_counter()
    solved_pe = solved_charge(evaluate, remaining)
    scores.charge_pe[remaining] = solved_pe
    evaluated[remaining] = True
    return RejectedAudit(indices=remaining.tolist(), receivers=len(remaining),
                         solve_seconds=perf_counter() - began,
                         recovered_active=remaining[solved_pe.sum(1) >= threshold].tolist())


def screen_audit(*, config: AdaptiveScreenConfig, history: list, scores: PreviewScores,
                 preview: Preview, sentinel: np.ndarray, evaluated: np.ndarray, margin: float,
                 fallback: str | None, threshold: float) -> ScreenAudit:
    r"""The record of the whole screen, for the measurements of the selection (after step 4).

    ``initial_score_candidates`` counts the OMs with
    :math:`Q^{(0)}_j + m_0 P_j \ge T` at the starting margin
    :math:`m_0` = ``config.scatter_margin``, before any round.

    Parameters
    ----------
    config : AdaptiveScreenConfig
    history : list
        :class:`SolvedRound` of step 3, then :class:`RejectedAudit` if step 4 ran.
    scores : PreviewScores
        Step 1.
    preview : Preview
        With ``forced``.
    sentinel : (R,) bool array
        Sentinels of step 2.
    evaluated : (R,) bool array
        Solved OMs.
    margin : float
        :math:`m` after the last round.
    fallback : str or None
        Why every OM was forced, if it was.
    threshold : float
        :math:`T`, pe.

    Returns
    -------
    ScreenAudit

    Example
    -------
    Two OMs, one sentinel, one solved; at :math:`m_0 = 4` the score of OM 0 is
    :math:`0.2 + 4 \cdot 0.1 = 0.6 \ge 0.5`:

    >>> from types import SimpleNamespace
    >>> scores = PreviewScores(charge_pe=np.zeros((2, 3)), direct_and_known_pe=np.array([0.2, 0.0]),
    ...                        scattered=np.array([0.1, 0.0]), known=np.zeros(2),
    ...                        forced=np.zeros(2, bool))
    >>> audit = screen_audit(config=AdaptiveScreenConfig(), history=[], scores=scores,
    ...     preview=SimpleNamespace(forced=np.zeros(2, bool)), sentinel=np.array([True, False]),
    ...     evaluated=np.array([True, False]), margin=4.0, fallback=None, threshold=0.5)
    >>> audit.initial_score_candidates, audit.sentinel_oms, audit.solved_receivers, audit.preview_only_receivers
    (1, [0], 1, 1)
    """
    return ScreenAudit(
        config=asdict(config), rounds=history, margin=margin,
        initial_score_candidates=int(np.sum(scores.score(config.scatter_margin) >= threshold)),
        forced_by_preview=int(np.sum(preview.forced)),
        sentinel_oms=np.flatnonzero(sentinel).tolist(),
        solved_receivers=int(evaluated.sum()), preview_only_receivers=int((~evaluated).sum()),
        fallback=fallback, all_rejections_audited=bool(evaluated.all()))


def detector_groups(detector: DetectorArray) -> DetectorGroups:
    """Cluster and string label of every OM: the first identifier column present, else trivial labels.

    Clusters are read from ``cluster_id`` or ``cluster`` (default: one
    cluster), strings from ``string_id``, ``string`` or ``subcluster``
    (default: every OM its own string).

    Parameters
    ----------
    detector : DetectorArray
        ``positions_m`` and ``identifiers`` (dict of arrays).

    Returns
    -------
    DetectorGroups

    Example
    -------
    >>> from types import SimpleNamespace
    >>> detector = SimpleNamespace(positions_m=np.zeros((3, 3)), identifiers=dict(string=np.array([4, 4, 5])))
    >>> groups = detector_groups(detector)
    >>> groups.clusters.tolist(), groups.strings.tolist()
    ([0, 0, 0], [4, 4, 5])
    """
    identifiers = detector.identifiers
    count = len(detector.positions_m)

    def first_column(names, fallback):
        """The first identifier column present among ``names``, else ``fallback``."""
        return np.asarray(next((identifiers[name] for name in names if name in identifiers), fallback))

    return DetectorGroups(clusters=first_column(('cluster_id', 'cluster'), np.zeros(count, int)),
                          strings=first_column(('string_id', 'string', 'subcluster'), np.arange(count)))


def preview_scores(preview: Preview, extra_charge: np.ndarray | None, count: int) -> PreviewScores:
    r"""The parts of the score :math:`Q^{(0)}_j + m P_j` of every OM, and the forced OMs (step 1).

    Non-finite preview values count as 0 in the score and force their OM;
    negative values count as 0 and are kept in the charge.

    Parameters
    ----------
    preview : Preview
        ``charge_components_pe`` (R, 3), ``forced`` (R,).
    extra_charge : (R,) array or None
        Light of other sources, pe; negative values count as 0.
    count : int
        :math:`R`.

    Returns
    -------
    PreviewScores

    Example
    -------
    >>> from types import SimpleNamespace
    >>> preview = SimpleNamespace(charge_components_pe=np.array([[1.0, -0.5, 0.25], [np.nan, 0.0, 0.0]]),
    ...                           forced=np.zeros(2, bool))
    >>> scores = preview_scores(preview, None, 2)
    >>> scores.direct_and_known_pe.tolist(), scores.scattered.tolist(), scores.forced.tolist()
    ([1.0, 0.0], [0.25, 0.0], [False, True])
    """
    charge = np.asarray(preview.charge_components_pe, float).copy()
    if charge.shape != (count, 3):
        raise ValueError(f"preview charge must have shape ({count}, 3), got {charge.shape}")
    finite = np.nan_to_num(charge, nan=0., posinf=0., neginf=0.)
    scattered = np.maximum(finite[:, 1:], 0.).sum(1)
    preview_direct_pe = np.maximum(finite[:, 0], 0.)
    known = np.zeros(count) if extra_charge is None else np.maximum(np.asarray(extra_charge, float), 0.)
    if known.shape != (count,) or not np.isfinite(known).all():
        raise ValueError(f"extra_charge must be finite with shape ({count},), got {known.shape}")
    direct_and_known_pe = preview_direct_pe + known
    forced = np.asarray(preview.forced, bool).copy()
    if forced.shape != (count,):
        raise ValueError(f"preview.forced must have shape ({count},), got {forced.shape}")
    forced |= ~np.isfinite(charge).all(1)
    return PreviewScores(charge_pe=charge, direct_and_known_pe=direct_and_known_pe,
                         scattered=scattered, known=known, forced=forced)


def string_sentinels(direct_and_known_pe: np.ndarray, scattered: np.ndarray, *, clusters: np.ndarray,
                     strings: np.ndarray, threshold: float, sentinel_fraction: float) -> np.ndarray:
    r"""The brightest OM of every string whose :math:`Q^{(0)} + P` reaches ``sentinel_fraction`` :math:`T` (step 2).

    Parameters
    ----------
    direct_and_known_pe, scattered : (R,) arrays
        :math:`Q^{(0)}_j`, :math:`P_j`, pe.
    clusters, strings : (R,) arrays
        Labels of :func:`detector_groups`.
    threshold : float
        :math:`T`, pe; no sentinels at :math:`T = 0`.
    sentinel_fraction : float
        Part of :math:`T` that the brightest OM of a string must reach.

    Returns
    -------
    (R,) bool array

    Example
    -------
    >>> string_sentinels(np.array([0.1, 0.3, 0.0]), np.zeros(3), clusters=np.zeros(3, int),
    ...                  strings=np.array([0, 0, 1]), threshold=1.0, sentinel_fraction=0.25).tolist()
    [False, True, False]
    """
    sentinel = np.zeros(len(direct_and_known_pe), bool)
    if threshold > 0:
        for cluster in np.unique(clusters):
            for string in np.unique(strings[clusters == cluster]):
                indices = np.flatnonzero((clusters == cluster) & (strings == string))
                brightest = indices[np.argmax(direct_and_known_pe[indices] + scattered[indices])]
                if direct_and_known_pe[brightest] + scattered[brightest] >= sentinel_fraction * threshold:
                    sentinel[brightest] = True
    return sentinel


def solved_charge(evaluate: Callable[[np.ndarray], np.ndarray], indices: np.ndarray) -> np.ndarray:
    """The solved charge of the OMs ``indices``, checked (step 3).

    Parameters
    ----------
    evaluate : callable
        ``evaluate(indices)`` -> (len, 3).
    indices : (S,) int array

    Returns
    -------
    (S, 3) array
        Finite, pe.

    Example
    -------
    >>> solved_charge(lambda ids: np.ones((len(ids), 3)), np.array([4, 7])).shape
    (2, 3)
    """
    solved_pe = np.asarray(evaluate(indices), float)
    if solved_pe.shape != (len(indices), 3):
        raise ValueError(f"evaluate must return charge of shape ({len(indices)}, 3), "
                         f"got {solved_pe.shape}")
    if not np.isfinite(solved_pe).all():
        raise ValueError("evaluate must return finite charge")
    return solved_pe


def round_feedback(new: np.ndarray, *, solved_pe: np.ndarray, total: np.ndarray, score: np.ndarray,
                   direct_and_known_pe: np.ndarray, scattered: np.ndarray, clusters: np.ndarray, threshold: float,
                   margin: float, config: AdaptiveScreenConfig) -> RoundFeedback:
    r"""Surprises, reopened clusters and the new margin after one solved round (step 3).

    .. math::
        m' = \max\Big(m,\ s \max_{j\ \text{informative}} \frac{F^s_j}{P_j}\Big)

    over the informative OMs with a preview, :math:`P_j >`
    ``BLIND_FRACTION`` :math:`T`; :math:`F^s_j` is the solved scattered charge
    clipped at 0.

    Only OMs with :math:`Q^{(0)}_j < T` measure the preview: the others are
    solved whatever :math:`P_j` is. The ratio compares the sums of orders 1
    and :math:`\ge 2`, so an error of one order that the other order
    compensates is not seen.

    Two cases make ``fallback`` set, which forces every OM:

    * :math:`s \max_j F^s_j/P_j >` ``maximum_margin``: ``fallback`` is
      :data:`FALLBACK_MARGIN`, and :math:`m' = m`;
    * an informative OM with :math:`P_j \le` ``BLIND_FRACTION`` :math:`T` and
      :math:`F^s_j >` ``REACH_FRACTION`` :math:`T`: ``fallback`` is
      :data:`FALLBACK_BLIND`, and :math:`m'` is still the formula above,
      taken over the OMs with a preview. If the ratio also exceeds
      ``maximum_margin``, :data:`FALLBACK_MARGIN` replaces it and
      :math:`m' = m`.

    An OM is a *surprise* if its score is below :math:`T` but
    :math:`F_j \ge T`; the clusters of the surprises are reopened.

    Parameters
    ----------
    new : (S,) int array
        OMs solved in this round.
    solved_pe : (S, 3) array
        Their solved charge of orders 0, 1, :math:`\ge 2`, pe.
    total : (S,) array
        :math:`F_j`, pe.
    score, direct_and_known_pe, scattered : (R,) arrays
        Score of this round, :math:`Q^{(0)}`, :math:`P`, pe.
    clusters : (R,) array
        Cluster labels.
    threshold : float
        :math:`T`, pe.
    margin : float
        :math:`m` of this round.
    config : AdaptiveScreenConfig

    Returns
    -------
    RoundFeedback

    Example
    -------
    A preview four times too low on an informative OM raises the margin to
    :math:`1.5 \cdot 4`:

    >>> feedback = round_feedback(np.array([0]), solved_pe=np.array([[0.0, 0.8, 0.0]]),
    ...     total=np.array([0.8]), score=np.array([0.8]), direct_and_known_pe=np.zeros(1),
    ...     scattered=np.array([0.2]), clusters=np.zeros(1, int), threshold=1.0, margin=4.0,
    ...     config=AdaptiveScreenConfig())
    >>> round(feedback.margin, 12), feedback.fallback
    (6.0, None)
    """
    surprises = new[(score[new] < threshold) & (total >= threshold)]
    reopened = np.unique(clusters[surprises])

    # Only OMs with Q^(0)_j < T measure the preview: the others are solved
    # whatever P_j is. The ratio F^s_j / P_j compares the sums of orders 1 and
    # >= 2, so an error of one order that the other compensates is not seen.
    informative = (direct_and_known_pe[new] < threshold) & (total >= threshold * REACH_FRACTION)
    solved_scattered = np.maximum(solved_pe[:, 1:].sum(1), 0.)
    has_preview = scattered[new] > threshold * BLIND_FRACTION
    blind = (informative & ~has_preview & (solved_scattered > threshold * REACH_FRACTION))
    fallback = FALLBACK_BLIND if np.any(blind) else None
    safe = informative & has_preview
    ratio_max = float(np.max(solved_scattered[safe] / scattered[new][safe], initial=0.))
    required = config.feedback_safety * ratio_max
    if required > config.maximum_margin:
        fallback = FALLBACK_MARGIN
    else:
        margin = max(margin, required)
    return RoundFeedback(surprises=surprises, reopened_clusters=reopened, margin=margin,
                         fallback=fallback)
