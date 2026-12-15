from types import SimpleNamespace
import numpy as np
import pytest
from lighthit.muon.adaptive_screen import adaptive_candidates, AdaptiveScreenConfig


def case(q, clusters=None, strings=None, unsafe=None):
    q=np.asarray(q,float);n=len(q)
    detector=SimpleNamespace(positions_m=np.zeros((n,3)),identifiers=dict(
        cluster_id=np.array(clusters if clusters is not None else np.zeros(n,int)),
        string_id=np.array(strings if strings is not None else np.zeros(n,int))))
    preview=SimpleNamespace(charge_components_pe=q, forced=np.array(unsafe if unsafe is not None else np.zeros(n,bool)))
    return detector,preview


def test_diffuse_guard_retains_signal_without_direct_or_first_light():
    d,p=case([[0,0,.004],[.02,0,0],[0,.00001,0]])
    truth=np.array([[0,0,.011],[.02,0,0],[0,.00001,0]])
    calls=[]
    def evaluate(ids):calls.extend(ids);return truth[ids]
    q,mask,meta=adaptive_candidates(p,d,.01,evaluate)
    assert mask.tolist()==[True,True,False]
    assert sorted(calls)==[0,1]
    assert q[0].sum()>.01
    assert not meta['inactivity_certified']


def test_observed_underprediction_reopens_receivers_without_repeating_work():
    d,p=case([[0,.003,0],[0,.001,0],[0,.00001,0]],strings=[0,0,0])
    truth=np.array([[0,.045,0],[0,.015,0],[0,.00001,0]])
    calls=[]
    def evaluate(ids):calls.extend(ids);return truth[ids]
    q,mask,meta=adaptive_candidates(p,d,.01,evaluate)
    assert mask.tolist()==[True,True,False]
    assert calls==[0,1]
    assert len(meta['rounds'])==2 and meta['margin']>=22.5


def test_unpredicted_scatter_at_probe_triggers_full_fallback():
    d,p=case([[0,0,0],[0,0,0],[0,0,0]],unsafe=[True,False,False])
    truth=np.array([[0,.02,0],[0,0,.03],[0,0,0]])
    calls=[]
    def evaluate(ids):calls.extend(ids);return truth[ids]
    q,mask,meta=adaptive_candidates(p,d,.01,evaluate)
    assert mask.all() and sorted(calls)==[0,1,2]
    assert meta['fallback'].endswith('had no preview scattered charge')
    np.testing.assert_array_equal(q,truth)


def test_complete_audit_reveals_unseen_peak_without_false_certificate():
    d,p=case([[.02,0,0],[0,.00001,0]],strings=[0,0])
    truth=np.array([[.02,0,0],[0,.02,0]])
    config=AdaptiveScreenConfig(audit_all_rejected=True)
    q,mask,meta=adaptive_candidates(p,d,.01,lambda ids:truth[ids],config)
    assert mask.all() and meta['rounds'][-1]['recovered_active']==[1]
    assert meta['all_rejections_audited'] and not meta['inactivity_certified']


def test_unsafe_negative_is_evaluated_and_not_clipped_into_a_zero_charge():
    d,p=case([[0,-.002,.001],[.02,0,0]],unsafe=[True,False])
    truth=np.array([[0,.005,.007],[.02,0,0]])
    q,mask,_=adaptive_candidates(p,d,.01,lambda ids:truth[ids])
    assert mask.all()
    np.testing.assert_array_equal(q,truth)


def test_zero_threshold_solves_every_om_and_names_the_fallback():
    d,p=case([[0,.001,0],[0,.002,0]],strings=[0,1])
    truth=np.array([[0,.001,0],[0,.002,0]])
    q,mask,meta=adaptive_candidates(p,d,0.,lambda ids:truth[ids])
    assert mask.all() and meta['fallback']=='all OMs: threshold zero or last round reached'


def test_a_preview_ratio_beyond_the_maximum_margin_forces_every_om():
    from lighthit.muon.adaptive_screen import FALLBACK_MARGIN
    d,p=case([[0,.0003,0],[0,.0003,0],[0,0,0]],strings=[0,0,0])
    truth=np.array([[0,.05,0],[0,.0003,0],[0,0,0]])
    q,mask,meta=adaptive_candidates(p,d,.1,lambda ids:truth[ids])
    assert mask.all() and meta['fallback']==FALLBACK_MARGIN


def test_a_vanishing_preview_below_blind_fraction_and_one_far_below_the_margin_bound_agree():
    from lighthit.muon.adaptive_screen import BLIND_FRACTION, round_feedback
    options=dict(solved_pe=np.array([[0,.05,0]]),total=np.array([.05]),score=np.array([0.]),
                 direct_and_known_pe=np.zeros(1),clusters=np.zeros(1,int),threshold=.1,margin=2.,
                 config=AdaptiveScreenConfig())
    first=round_feedback(np.array([0]),scattered=np.array([.1*BLIND_FRACTION/10]),**options)
    second=round_feedback(np.array([0]),scattered=np.array([.1/1024/2]),**options)
    assert first.fallback and second.fallback


def test_invalid_screen_parameters_are_refused():
    import pytest
    for options in (dict(scatter_margin=.5),dict(feedback_safety=.5),dict(sentinel_fraction=2.),
                    dict(maximum_margin=1.),dict(max_rounds=0)):
        with pytest.raises(ValueError):
            AdaptiveScreenConfig(**options)
    with pytest.raises(ValueError):
        AdaptiveScreenConfig(scatter_margin=np.nan)


# ---------------------------------------------------------------------------
# The steps of the screen, one by one
# ---------------------------------------------------------------------------

def scores_of(order0, scattered, forced=None):
    from lighthit.muon.adaptive_screen import PreviewScores
    n = len(order0)
    return PreviewScores(charge_pe=np.zeros((n, 3)), direct_and_known_pe=np.array(order0, float),
                         scattered=np.array(scattered, float), known=np.zeros(n),
                         forced=np.zeros(n, bool) if forced is None else np.array(forced, bool))


def test_score_is_order0_plus_margin_times_scattered():
    scores = scores_of([.2, 0.], [.1, .05])
    np.testing.assert_allclose(scores.score(4.), [.2 + 4*.1, 4*.05])


def test_wanted_oms_never_returns_a_solved_om_and_marks_the_last_round_fallback():
    from lighthit.muon.adaptive_screen import FALLBACK_LIMIT, wanted_oms
    scores = scores_of([.6, 0., 0.], [0., 0., 0.])
    options = dict(margin=4., sentinel=np.zeros(3, bool), threshold=.5)
    first = wanted_oms(scores, evaluated=np.array([False, False, False]), last_round=False, **options)
    assert first.indices.tolist() == [0] and first.fallback is None
    solved = wanted_oms(scores, evaluated=np.array([True, False, False]), last_round=True, **options)
    assert solved.indices.tolist() == [] and solved.fallback is None
    last = wanted_oms(scores, evaluated=np.array([False, False, False]), last_round=True, **options)
    assert last.indices.tolist() == [0, 1, 2] and last.fallback == FALLBACK_LIMIT


def test_surprise_reopens_its_cluster_only():
    from lighthit.muon.adaptive_screen import round_feedback
    feedback = round_feedback(np.array([0]), solved_pe=np.array([[.02, 0., 0.]]), total=np.array([.02]),
                              score=np.array([0.]), direct_and_known_pe=np.zeros(1), scattered=np.zeros(1),
                              clusters=np.array([3]), threshold=.01, margin=2.,
                              config=AdaptiveScreenConfig())
    assert feedback.surprises.tolist() == [0] and feedback.reopened_clusters.tolist() == [3]
    assert feedback.margin == 2. and feedback.fallback is None


def test_informative_om_with_small_solved_scatter_enters_the_ratio_whatever_the_blind_fraction():
    """F^s <= REACH_FRACTION T and P just above BLIND_FRACTION T: no blind fallback, but a huge ratio."""
    from lighthit.muon.adaptive_screen import FALLBACK_MARGIN, round_feedback
    threshold = .1
    feedback = round_feedback(np.array([0]), solved_pe=np.array([[0., 1e-4, 0.]]), total=np.array([.0125]),
                              score=np.array([0.]), direct_and_known_pe=np.zeros(1),
                              scattered=np.array([2e-8*threshold]), clusters=np.zeros(1, int),
                              threshold=threshold, margin=2., config=AdaptiveScreenConfig())
    assert feedback.fallback == FALLBACK_MARGIN


def test_string_sentinels_are_absent_at_zero_threshold_and_below_the_fraction():
    from lighthit.muon.adaptive_screen import string_sentinels
    options = dict(clusters=np.zeros(3, int), strings=np.array([0, 0, 1]), sentinel_fraction=.25)
    order0 = np.array([.1, .3, .2])
    assert string_sentinels(order0, np.zeros(3), threshold=0., **options).tolist() == [False] * 3
    assert string_sentinels(order0, np.zeros(3), threshold=1., **options).tolist() == [False, True, False]


def test_invalid_inputs_are_refused_with_the_failing_value():
    import pytest
    d, p = case([[0, .001, 0], [0, .002, 0]])
    with pytest.raises(ValueError, match="threshold must be finite and >= 0, got -1"):
        adaptive_candidates(p, d, -1., lambda ids: np.zeros((len(ids), 3)))
    empty, _ = case(np.zeros((0, 3)))
    with pytest.raises(ValueError, match="no OMs"):
        adaptive_candidates(p, empty, .01, lambda ids: np.zeros((len(ids), 3)))
    with pytest.raises(ValueError, match=r"preview charge must have shape \(2, 3\)"):
        adaptive_candidates(SimpleNamespace(charge_components_pe=np.zeros((3, 3)), forced=np.zeros(2, bool)),
                            d, .01, lambda ids: np.zeros((len(ids), 3)))
    with pytest.raises(ValueError, match=r"preview.forced must have shape \(2,\)"):
        adaptive_candidates(SimpleNamespace(charge_components_pe=np.zeros((2, 3)), forced=np.zeros(3, bool)),
                            d, .01, lambda ids: np.zeros((len(ids), 3)))
    with pytest.raises(ValueError, match="scatter_margin must be >= 1, got 0.5"):
        AdaptiveScreenConfig(scatter_margin=.5)
    with pytest.raises(ValueError, match="finite"):
        adaptive_candidates(p, d, .01, lambda ids: np.full((len(ids), 3), np.nan))


def test_audit_counts_solved_and_preview_only_oms():
    d, p = case([[0, .02, 0], [0, 0, 0]], strings=[0, 0])
    truth = np.array([[0, .02, 0], [0, 0, 0]])
    _, mask, meta = adaptive_candidates(p, d, .01, lambda ids: truth[ids])
    assert meta['solved_receivers'] == int(mask.sum()) and meta['preview_only_receivers'] == int((~mask).sum())
    assert meta['initial_score_candidates'] == 1 and meta['sentinel_oms'] == [0]


def test_blind_fallback_still_grows_the_margin_over_the_oms_with_a_preview():
    """FALLBACK_BLIND forces every OM and sets m' = max(m, s max F^s/P) over the OMs with a preview."""
    from lighthit.muon.adaptive_screen import FALLBACK_BLIND, round_feedback
    threshold = .1
    feedback = round_feedback(np.array([0, 1]), solved_pe=np.array([[0., .05, 0.], [0., .02, 0.]]),
                              total=np.array([.05, .02]), score=np.array([0., 0.]),
                              direct_and_known_pe=np.zeros(2), scattered=np.array([0., .02]),
                              clusters=np.zeros(2, int), threshold=threshold, margin=2.,
                              config=AdaptiveScreenConfig())
    assert feedback.fallback == FALLBACK_BLIND
    assert feedback.margin == 2.  # s F^s/P = 1.5 * 1 < m = 2


def test_blind_fallback_margin_above_current_is_taken():
    from lighthit.muon.adaptive_screen import FALLBACK_BLIND, round_feedback
    feedback = round_feedback(np.array([0, 1]), solved_pe=np.array([[0., .05, 0.], [0., .02, 0.]]),
                              total=np.array([.05, .02]), score=np.array([0., 0.]),
                              direct_and_known_pe=np.zeros(2), scattered=np.array([0., .01]),
                              clusters=np.zeros(2, int), threshold=.1, margin=2.,
                              config=AdaptiveScreenConfig())
    assert feedback.fallback == FALLBACK_BLIND and feedback.margin == pytest.approx(3.)


@pytest.mark.xfail(strict=True, reason="step 4 compares the solved charge alone with T; "
                   "F_j = solved + known (step 3) would record this OM as recovered")
def test_rejected_audit_counts_the_light_of_other_sources_like_step_3():
    from lighthit.muon.adaptive_screen import PreviewScores, solve_rejected
    scores = PreviewScores(charge_pe=np.zeros((2, 3)), direct_and_known_pe=np.array([0., .6]),
                           scattered=np.zeros(2), known=np.array([0., .6]), forced=np.zeros(2, bool))
    evaluated = np.array([True, False])
    audit = solve_rejected(lambda ids: np.array([[0., .5, 0.]]), scores, evaluated, threshold=1.)
    assert audit.recovered_active == [1]
