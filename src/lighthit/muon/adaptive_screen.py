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
                             (``order0_pe``, ``known``)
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
   * if that exceeds ``maximum_margin``, or an informative OM had no preview
     (:math:`P_j \le` ``BLIND_FRACTION`` :math:`T`) but
     :math:`F^s_j >` ``REACH_FRACTION`` :math:`T`, every OM is forced.

   The rounds stop when a round adds no OM. In the last allowed round, or at
   :math:`T = 0`, every OM is solved if any is still wanted.
4. **Audit** (``audit_all_rejected``): every OM left out is solved too, and
   those above :math:`T` are recorded; for measurements of the screen.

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
#: as no preview at all (step 3). It only guards the ratio
#: :math:`F^s_j / P_j` against a division by a vanishing :math:`P_j`. Its
#: value does not change which OMs are solved: an informative OM has
#: :math:`F^s_j >` ``REACH_FRACTION`` :math:`T`, so with
#: :math:`P_j \le T/`\ ``maximum_margin`` \ :math:`\cdot` ``REACH_FRACTION``
#: (1/1024 for the defaults) the ratio already exceeds ``maximum_margin``
#: and the same fallback, every OM, is taken. The value 1e-8 is far below
#: that bound and was chosen by hand.
BLIND_FRACTION = 1e-8

FALLBACK_LIMIT = 'all OMs: threshold zero or refinement limit'
FALLBACK_BLIND = 'all OMs: observed blind scattered predictor'
FALLBACK_MARGIN = 'all OMs: observed predictor error exceeds allowed margin'


@dataclass(frozen=True)
class AdaptiveScreenConfig:
    """Margins of the preview-driven OM selection and its rounds.

    Every default was chosen by hand; no measurement fixes any of them. The
    selection with them is measured on the golden muons
    (``scripts/muon_preview/selection.py``, results in
    ``docs/muon-preview.md``, section Selection); the route passes
    ``scatter_margin=2`` (:class:`lighthit.muon.MuonTransport`).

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
        to be solved as a sentinel; 1/64 solves one OM of a string that
        carries a few per cent of the threshold.
    max_rounds : int
        Rounds after the first; the last one solves every OM if any is still
        wanted.
    maximum_margin : float
        A margin above this forces every OM: past :math:`m = 128` the
        selection would solve nearly every OM that has any preview charge.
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
        if not np.isfinite([self.scatter_margin, self.feedback_safety,
                            self.sentinel_fraction, self.maximum_margin]).all():
            raise ValueError("screen parameters must be finite")
        if (self.scatter_margin < 1 or self.feedback_safety < 1
                or not 0 <= self.sentinel_fraction <= 1
                or self.maximum_margin < self.scatter_margin or self.max_rounds < 1):
            raise ValueError("invalid adaptive screen parameters")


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
        """Unpack as ``clusters, strings``, the pair the function returned before."""
        return iter((self.clusters, self.strings))


@dataclass
class PreviewScores:
    """The parts of the score of every OM (step 1).

    Attributes
    ----------
    charge : (R, 3) array
        Preview charge as given, to be replaced by the solved charge.
    order0_pe : (R,) array
        :math:`Q^{(0)}_j`, pe.
    scattered : (R,) array
        :math:`P_j`, pe.
    known : (R,) array
        Light of the other sources, pe.
    forced : (R,) bool array
        Forced by the preview; the rounds add the reopened clusters.
    """
    charge: np.ndarray
    order0_pe: np.ndarray
    scattered: np.ndarray
    known: np.ndarray
    forced: np.ndarray


@dataclass(frozen=True)
class RoundFeedback:
    """What one solved round tells (step 3).

    Attributes
    ----------
    surprises : (S,) int array
        Solved OMs with a score below the threshold that are above it.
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
    fine_seconds : float
        Wall time of the solve and the feedback, s.
    active_in_batch : int
        Solved OMs with :math:`F_j \\ge T`.
    sentinel_surprises : list of int
        The surprises of :class:`RoundFeedback`.
    reopened_clusters : list
        Clusters forced by the surprises.
    margin_before, margin_after : float
        :math:`m` of this round and of the next.
    """
    round: int
    indices: list
    receivers: int
    fine_seconds: float
    active_in_batch: int
    sentinel_surprises: list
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
    fine_seconds : float
        Wall time of the solve, s.
    recovered_active : list of int
        Those with solved charge :math:`\\ge T`.
    round : str
        Constant label of this record among the rounds.
    """
    indices: list
    receivers: int
    fine_seconds: float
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
        OMs forced by the preview itself.
    sentinel_oms : list of int
        The sentinels of step 2.
    fine_receivers : int
        Number of solved OMs.
    coarse_only_receivers : int
        Number of OMs that keep their preview charge.
    fallback : str or None
        Why every OM was forced, if it was.
    all_rejections_audited : bool
        Every OM is solved.
    inactivity_certified : bool
        Always False: an OM left out is not certified dark.
    guarantee_scope : str
        What the selection does and does not guarantee.
    """
    config: dict
    rounds: list
    margin: float
    initial_score_candidates: int
    forced_by_preview: int
    sentinel_oms: list
    fine_receivers: int
    coarse_only_receivers: int
    fallback: str | None
    all_rejections_audited: bool
    inactivity_certified: bool = False
    guarantee_scope: str = ('empirical preview with sentinels and observed-error reopening; '
                            'no unseen-peak guarantee')

    def as_dict(self) -> dict:
        """The audit as plain dicts and lists, for metadata files."""
        return asdict(self)


class ScreenResult(NamedTuple):
    """Result of :func:`adaptive_candidates`; it unpacks as ``charge, evaluated, audit``.

    Attributes
    ----------
    charge_pe : (R, 3) array
        Solved charge of orders 0, 1, :math:`\\ge 2` of the solved OMs; the
        preview for the others.
    evaluated : (R,) bool array
        Solved OMs.
    audit : dict
        :meth:`ScreenAudit.as_dict`: configuration, rounds, final margin,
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
    if count == 0 or not np.isfinite(threshold) or threshold < 0:
        raise ValueError("invalid preview shape or threshold")
    groups = detector_groups(detector)

    # 1. scores
    scores = preview_scores(preview, extra_charge, count)
    evaluated = np.zeros(count, bool)
    margin = config.scatter_margin

    # 2. sentinels
    sentinel = string_sentinels(scores.order0_pe, scores.scattered, clusters=groups.clusters,
                                strings=groups.strings, threshold=threshold,
                                sentinel_fraction=config.sentinel_fraction)
    ensure_one_solved(scores, margin=margin, threshold=threshold, sentinel=sentinel)

    # 3. rounds
    history: list = []
    fallback = None
    for iteration in range(config.max_rounds + 1):
        score = scores.order0_pe + margin * scores.scattered
        wanted = (score >= threshold) | scores.forced | sentinel
        if threshold == 0 or iteration == config.max_rounds:
            if np.any(wanted & ~evaluated):
                wanted[:] = True
                fallback = FALLBACK_LIMIT
        new = np.flatnonzero(wanted & ~evaluated)
        if not len(new):
            break
        record, feedback = solve_round(evaluate, new, iteration=iteration, scores=scores,
                                       evaluated=evaluated, score=score, clusters=groups.clusters,
                                       threshold=threshold, margin=margin, config=config)
        fallback = feedback.fallback or fallback
        history.append(record)
        margin = feedback.margin

    # 4. audit of the OMs left out
    if config.audit_all_rejected and np.any(~evaluated):
        history.append(solve_rejected(evaluate, scores, evaluated, threshold=threshold))

    audit = ScreenAudit(
        config=asdict(config), rounds=history, margin=margin,
        initial_score_candidates=int(np.sum(
            scores.order0_pe + config.scatter_margin * scores.scattered >= threshold)),
        forced_by_preview=int(np.sum(preview.forced)),
        sentinel_oms=np.flatnonzero(sentinel).tolist(),
        fine_receivers=int(evaluated.sum()), coarse_only_receivers=int((~evaluated).sum()),
        fallback=fallback, all_rejections_audited=bool(evaluated.all()))
    return ScreenResult(charge_pe=scores.charge, evaluated=evaluated, audit=audit.as_dict())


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
    >>> scores = PreviewScores(charge=np.zeros((2, 3)), order0_pe=np.array([0.0, 0.2]),
    ...                        scattered=np.zeros(2), known=np.zeros(2), forced=np.zeros(2, bool))
    >>> sentinel = np.zeros(2, bool)
    >>> ensure_one_solved(scores, margin=4.0, threshold=1.0, sentinel=sentinel)
    >>> sentinel.tolist()
    [False, True]
    """
    score = scores.order0_pe + margin * scores.scattered
    if not np.any((score >= threshold) | scores.forced | sentinel):
        sentinel[int(np.argmax(scores.order0_pe + scores.scattered))] = True


def solve_round(evaluate: Callable[[np.ndarray], np.ndarray], new: np.ndarray, *, iteration: int,
                scores: PreviewScores, evaluated: np.ndarray, score: np.ndarray,
                clusters: np.ndarray, threshold: float, margin: float,
                config: AdaptiveScreenConfig) -> tuple[SolvedRound, RoundFeedback]:
    r"""Solve the OMs ``new``, learn from them and force what the feedback asks for (step 3).

    Writes the solved charge into ``scores.charge`` and ``evaluated``, and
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
    SolvedRound, RoundFeedback

    Example
    -------
    >>> scores = PreviewScores(charge=np.zeros((2, 3)), order0_pe=np.zeros(2),
    ...                        scattered=np.array([0.2, 0.0]), known=np.zeros(2),
    ...                        forced=np.zeros(2, bool))
    >>> evaluated = np.zeros(2, bool)
    >>> record, feedback = solve_round(lambda ids: np.array([[0.0, 0.8, 0.0]]), np.array([0]),
    ...     iteration=0, scores=scores, evaluated=evaluated, score=np.array([0.8, 0.0]),
    ...     clusters=np.zeros(2, int), threshold=1.0, margin=4.0, config=AdaptiveScreenConfig())
    >>> evaluated.tolist(), record.margin_before, feedback.margin
    ([True, False], 4.0, 6.0)
    """
    began = perf_counter()
    fine = solved_charge(evaluate, new)
    scores.charge[new] = fine
    evaluated[new] = True
    total = fine.sum(1) + scores.known[new]
    feedback = round_feedback(new, fine=fine, total=total, score=score, order0_pe=scores.order0_pe,
                              scattered=scores.scattered, clusters=clusters, threshold=threshold,
                              margin=margin, config=config)
    for cluster in feedback.reopened_clusters:
        scores.forced |= clusters == cluster
    if feedback.fallback is not None:
        scores.forced[:] = True
    record = SolvedRound(round=iteration, indices=new.tolist(), receivers=len(new),
                         fine_seconds=perf_counter() - began,
                         active_in_batch=int(np.sum(total >= threshold)),
                         sentinel_surprises=feedback.surprises.tolist(),
                         reopened_clusters=feedback.reopened_clusters.tolist(),
                         margin_before=margin, margin_after=feedback.margin)
    return record, feedback


def solve_rejected(evaluate: Callable[[np.ndarray], np.ndarray], scores: PreviewScores,
                   evaluated: np.ndarray, *, threshold: float) -> RejectedAudit:
    r"""Solve every OM that is still left out and record those above :math:`T` (step 4).

    Writes the solved charge into ``scores.charge`` and ``evaluated``.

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
    >>> scores = PreviewScores(charge=np.zeros((2, 3)), order0_pe=np.zeros(2), scattered=np.zeros(2),
    ...                        known=np.zeros(2), forced=np.zeros(2, bool))
    >>> evaluated = np.array([True, False])
    >>> audit = solve_rejected(lambda ids: np.array([[0.0, 2.0, 0.0]]), scores, evaluated, threshold=1.0)
    >>> audit.recovered_active, evaluated.tolist()
    ([1], [True, True])
    """
    remaining = np.flatnonzero(~evaluated)
    began = perf_counter()
    fine = solved_charge(evaluate, remaining)
    scores.charge[remaining] = fine
    evaluated[remaining] = True
    return RejectedAudit(indices=remaining.tolist(), receivers=len(remaining),
                         fine_seconds=perf_counter() - began,
                         recovered_active=remaining[fine.sum(1) >= threshold].tolist())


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
    >>> scores.order0_pe.tolist(), scores.scattered.tolist(), scores.forced.tolist()
    ([1.0, 0.0], [0.25, 0.0], [False, True])
    """
    charge = np.asarray(preview.charge_components_pe, float).copy()
    if charge.shape != (count, 3):
        raise ValueError("invalid preview shape or threshold")
    finite = np.nan_to_num(charge, nan=0., posinf=0., neginf=0.)
    scattered = np.maximum(finite[:, 1:], 0.).sum(1)
    order0_pe = np.maximum(finite[:, 0], 0.)
    known = np.zeros(count) if extra_charge is None else np.maximum(np.asarray(extra_charge, float), 0.)
    if known.shape != (count,) or not np.isfinite(known).all():
        raise ValueError("extra_charge must be finite with one value per OM")
    order0_pe = order0_pe + known
    forced = np.asarray(preview.forced, bool).copy()
    if forced.shape != (count,):
        raise ValueError("unsafe mask must match detector")
    forced |= ~np.isfinite(charge).all(1)
    return PreviewScores(charge=charge, order0_pe=order0_pe, scattered=scattered, known=known, forced=forced)



def string_sentinels(order0_pe: np.ndarray, scattered: np.ndarray, *, clusters: np.ndarray,
                     strings: np.ndarray, threshold: float, sentinel_fraction: float) -> np.ndarray:
    r"""The brightest OM of every string whose :math:`Q^{(0)} + P` reaches ``sentinel_fraction`` :math:`T` (step 2).

    Parameters
    ----------
    order0_pe, scattered : (R,) arrays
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
    sentinel = np.zeros(len(order0_pe), bool)
    if threshold > 0:
        for cluster in np.unique(clusters):
            for string in np.unique(strings[clusters == cluster]):
                indices = np.flatnonzero((clusters == cluster) & (strings == string))
                brightest = indices[np.argmax(order0_pe[indices] + scattered[indices])]
                if order0_pe[brightest] + scattered[brightest] >= sentinel_fraction * threshold:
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
    fine = np.asarray(evaluate(indices), float)
    if fine.shape != (len(indices), 3) or not np.isfinite(fine).all():
        raise ValueError("fine evaluator must return finite three-order charges")
    return fine


def round_feedback(new: np.ndarray, *, fine: np.ndarray, total: np.ndarray, score: np.ndarray,
                   order0_pe: np.ndarray, scattered: np.ndarray, clusters: np.ndarray, threshold: float,
                   margin: float, config: AdaptiveScreenConfig) -> RoundFeedback:
    r"""Surprises, reopened clusters and the new margin after one solved round (step 3).

    .. math::
        m' = \max\Big(m,\ s \max_{j\ \text{informative}} \frac{F^s_j}{P_j}\Big)

    over the informative OMs with a preview, :math:`P_j >`
    ``BLIND_FRACTION`` :math:`T`.

    Parameters
    ----------
    new : (S,) int array
        OMs solved in this round.
    fine : (S, 3) array
        Their solved charge, pe.
    total : (S,) array
        :math:`F_j`, pe.
    score, order0_pe, scattered : (R,) arrays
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

    >>> feedback = round_feedback(np.array([0]), fine=np.array([[0.0, 0.8, 0.0]]),
    ...     total=np.array([0.8]), score=np.array([0.8]), order0_pe=np.zeros(1),
    ...     scattered=np.array([0.2]), clusters=np.zeros(1, int), threshold=1.0, margin=4.0,
    ...     config=AdaptiveScreenConfig())
    >>> round(feedback.margin, 12), feedback.fallback
    (6.0, None)
    """
    surprises = new[(score[new] < threshold) & (total >= threshold)]
    reopened = np.unique(clusters[surprises])

    # Calibrate the scattered predictor only where order0_pe alone does not
    # already retain the OM; a poor order-1 estimate can be rescued by order >= 2.
    informative = (order0_pe[new] < threshold) & (total >= threshold * REACH_FRACTION)
    solved_scattered = np.maximum(fine[:, 1:].sum(1), 0.)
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
