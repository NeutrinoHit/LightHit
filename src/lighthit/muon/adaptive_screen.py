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
===========================  ====================================  ======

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

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Callable, NamedTuple

import numpy as np

from .preview import REACH_FRACTION

if TYPE_CHECKING:
    from .preview import Preview

#: A preview below this part of the threshold counts as no preview at all
#: (step 3). The value of the code before the rewrite; not measured.
BLIND_FRACTION = 1e-8


@dataclass(frozen=True)
class AdaptiveScreenConfig:
    """Margins of the preview-driven OM selection and its rounds.

    The defaults are the values of the code before the rewrite; the route
    passes ``scatter_margin=2`` (:class:`lighthit.muon.MuonTransport`). The
    selection with them is measured in ``scripts/muon_preview/selection.py``.

    Attributes
    ----------
    scatter_margin : float
        Initial margin :math:`m \\ge 1` on the preview scattered charge.
    feedback_safety : float
        Factor :math:`s \\ge 1` on the largest observed ratio of the solved
        to the preview scattered charge.
    sentinel_fraction : float
        Part of the threshold that the brightest OM of a string must reach
        to be solved as a sentinel.
    max_rounds : int
        Rounds after the first; the last one solves every OM if any is still
        wanted.
    maximum_margin : float
        A margin above this forces every OM.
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


class DetectorGroups(NamedTuple):
    """Cluster and string label of every OM."""
    clusters: np.ndarray
    strings: np.ndarray


class PreviewScores(NamedTuple):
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
        Forced by the preview.
    """
    charge: np.ndarray
    order0_pe: np.ndarray
    scattered: np.ndarray
    known: np.ndarray
    forced: np.ndarray


class RoundFeedback(NamedTuple):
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


class ScreenResult(NamedTuple):
    """Result of :func:`adaptive_candidates`.

    Attributes
    ----------
    charge_pe : (R, 3) array
        Solved charge of orders 0, 1, :math:`\\ge 2` of the solved OMs; the
        preview for the others.
    evaluated : (R,) bool array
        Solved OMs.
    audit : dict
        Configuration, rounds, final margin, counts, fallback.
    """
    charge_pe: np.ndarray
    evaluated: np.ndarray
    audit: dict


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def adaptive_candidates(preview: Preview, detector: object, threshold: float,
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
    clusters, strings = detector_groups(detector)

    # 1. scores
    scores = preview_scores(preview, extra_charge, count)
    charge, order0_pe, scattered, known, forced = scores
    evaluated = np.zeros(count, bool)
    margin = config.scatter_margin
    history = []

    # 2. sentinels
    sentinel = string_sentinels(order0_pe, scattered, clusters=clusters, strings=strings,
                                threshold=threshold, sentinel_fraction=config.sentinel_fraction)
    if not np.any((order0_pe + margin * scattered >= threshold) | forced | sentinel):
        sentinel[int(np.argmax(order0_pe + scattered))] = True

    # 3. rounds
    fallback = None
    for iteration in range(config.max_rounds + 1):
        score = order0_pe + margin * scattered
        wanted = (score >= threshold) | forced | sentinel
        if threshold == 0 or iteration == config.max_rounds:
            if np.any(wanted & ~evaluated):
                wanted[:] = True
                fallback = 'all OMs: threshold zero or refinement limit'
        new = np.flatnonzero(wanted & ~evaluated)
        if not len(new):
            break
        began = perf_counter()
        fine = solved_charge(evaluate, new)
        charge[new] = fine
        evaluated[new] = True
        total = fine.sum(1) + known[new]
        feedback = round_feedback(new, fine=fine, total=total, score=score, order0_pe=order0_pe,
                                  scattered=scattered, clusters=clusters, threshold=threshold,
                                  margin=margin, config=config)
        for cluster in feedback.reopened_clusters:
            forced |= clusters == cluster
        if feedback.fallback is not None:
            forced[:] = True
            fallback = feedback.fallback
        history.append(dict(round=iteration, indices=new.tolist(), receivers=len(new),
                            fine_seconds=perf_counter() - began,
                            active_in_batch=int(np.sum(total >= threshold)),
                            sentinel_surprises=feedback.surprises.tolist(),
                            reopened_clusters=feedback.reopened_clusters.tolist(),
                            margin_before=margin, margin_after=feedback.margin))
        margin = feedback.margin

    # 4. audit of the OMs left out
    if config.audit_all_rejected and np.any(~evaluated):
        remaining = np.flatnonzero(~evaluated)
        began = perf_counter()
        fine = solved_charge(evaluate, remaining)
        charge[remaining] = fine
        evaluated[remaining] = True
        history.append(dict(round='complete rejected audit', indices=remaining.tolist(),
                            receivers=len(remaining), fine_seconds=perf_counter() - began,
                            recovered_active=remaining[fine.sum(1) >= threshold].tolist()))
    audit = dict(
        config=asdict(config), rounds=history, margin=margin,
        initial_score_candidates=int(np.sum(order0_pe + config.scatter_margin * scattered >= threshold)),
        forced_by_preview=int(np.sum(preview.forced)),
        sentinel_oms=np.flatnonzero(sentinel).tolist(),
        fine_receivers=int(evaluated.sum()), coarse_only_receivers=int((~evaluated).sum()),
        fallback=fallback, all_rejections_audited=bool(evaluated.all()),
        inactivity_certified=False,
        guarantee_scope='empirical preview with sentinels and observed-error reopening; '
                        'no unseen-peak guarantee')
    return ScreenResult(charge_pe=charge, evaluated=evaluated, audit=audit)


def detector_groups(detector: object) -> DetectorGroups:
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

    # calibrate the scattered predictor only where order0_pe alone does not already
    # retain the OM; a poor order-1 estimate can be rescued by order >= 2
    informative = (order0_pe[new] < threshold) & (total >= threshold * REACH_FRACTION)
    solved_scattered = np.maximum(fine[:, 1:].sum(1), 0.)
    fallback = None
    blind = (informative & (scattered[new] <= threshold * BLIND_FRACTION)
             & (solved_scattered > threshold * REACH_FRACTION))
    if np.any(blind):
        fallback = 'all OMs: observed blind scattered predictor'
    safe = informative & (scattered[new] > threshold * BLIND_FRACTION)
    required = config.feedback_safety * float(np.max(solved_scattered[safe] / scattered[new][safe],
                                                     initial=0.))
    if required > config.maximum_margin:
        fallback = 'all OMs: observed predictor error exceeds allowed margin'
    else:
        margin = max(margin, required)
    return RoundFeedback(surprises=surprises, reopened_clusters=reopened, margin=margin,
                         fallback=fallback)
