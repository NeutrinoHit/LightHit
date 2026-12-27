"""Weak packets of orders >=2 left out within a budget on the predicted charge."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("numba")
from lighthit.muon import ge2_omission  # noqa: E402
from lighthit.muon._ge2_omission_numba import CHARGE_FLOOR_PE, PredictedPairs, cheapest_omission  # noqa: E402
from lighthit.muon.packet_points import secondary_optics  # noqa: E402
from lighthit.muon.prepared_fold import PreparedFold  # noqa: E402
from lighthit.muon.secondary_ge2 import secondary_ge2  # noqa: E402
from lighthit.muon.secondary_light import no_progress  # noqa: E402
from lighthit.muon.settings import JointMuonConfig  # noqa: E402
from test_secondary_light import IsotropicPointStore  # noqa: E402


def omit(predicted, candidate, cost, budget, safety):
    """The compiled choice: omitted pairs and their predicted charge."""
    return cheapest_omission(PredictedPairs(predicted, candidate, cost), budget, safety)


def test_ge2_skip_keeps_omitted_charge_inside_its_budget_for_coincident_packets(tmp_path):
    from lighthit.muon.muon_packets import SourcePacket, example_muon_event
    from test_secondary_first import case

    kernel, _, _ = case(tmp_path)
    event, _ = example_muon_event()
    # Coincident copies have the same centroid. With r = epsilon / (2 * safety),
    # s*r < epsilon*(1 + r) for the weak copy, while s > epsilon*(1 + r)
    # for the strong copy at the default settings.
    settings = JointMuonConfig(ge2_blas_precision='float64')
    step = event.subset(event.uid == 2)
    weak_to_strong = settings.ge2_skip_epsilon / (2 * settings.ge2_skip_safety)
    source = replace(
        step, start_m=np.repeat(step.start_m, 2, axis=0),
        direction=np.repeat(step.direction, 2, axis=0), length_m=np.repeat(step.length_m, 2),
        coefficient0=step.coefficient0 * np.array([1., weak_to_strong]),
        coefficient2=step.coefficient2 * np.array([1., weak_to_strong]),
        beta=np.repeat(step.beta, 2), start_ns=np.repeat(step.start_ns, 2), end_ns=np.repeat(step.end_ns, 2),
        row_index=np.arange(2), uid=np.array([2, 3]))
    packets = [SourcePacket('shower', np.array([i]), i + 2) for i in range(2)]
    store = IsotropicPointStore()
    optics = secondary_optics(kernel, np.arange(3), np.zeros(3), ge2_store=store)
    plan = ge2_omission.omission_plan(kernel, source, packets, optics=optics, ge2_store=store, config=settings)

    total = np.asarray(plan.metadata['predicted_total_charge_pe'])
    omitted = np.asarray(plan.metadata['predicted_omitted_charge_pe'])
    np.testing.assert_array_equal(plan.keep[0], [True, True, True])
    np.testing.assert_array_equal(plan.keep[1], [False, False, True])
    assert plan.metadata['skipped_pairs'] == 2
    np.testing.assert_allclose(omitted, total * weak_to_strong / (1 + weak_to_strong), rtol=1e-12)
    assert np.all(settings.ge2_skip_safety * omitted <= settings.ge2_skip_epsilon * np.abs(total))

    options = dict(optics=optics, fold=PreparedFold(), config=settings, progress=no_progress)
    complete = secondary_ge2(kernel, source, packets, plan=ge2_omission.OmissionPlan(), **options)
    pruned = secondary_ge2(kernel, source, packets, plan=plan, **options)
    full_charge_pe = complete.spectrum_pe[0].real
    lost_charge_pe = full_charge_pe - pruned.spectrum_pe[0].real
    assert np.all(lost_charge_pe[:2] > 0)
    assert np.all(settings.ge2_skip_safety * np.abs(lost_charge_pe)
                  <= settings.ge2_skip_epsilon * np.abs(full_charge_pe))


def test_cheapest_omission_passes_over_a_pair_that_does_not_fit_and_continues():
    # Costs per charge 10, 5, 2 (safety 1). Budget 2.5: the first pair (charge 1)
    # fits, the second (1 + 2 = 3 > 2.5) does not, the third (1 + .5 = 1.5) does.
    predicted = np.array([[1.], [2.], [.5]])
    skip, omitted = omit(predicted, np.ones((3, 1), bool), np.array([10., 10., 1.]), np.array([2.5]), 1.)
    np.testing.assert_array_equal(skip[:, 0], [True, False, True])
    assert omitted[0] == 1.5


def test_cheapest_omission_omits_nothing_without_budget_or_candidates():
    predicted = np.array([[1.], [2.]])
    cost = np.array([5., 5.])
    skip, omitted = omit(predicted, np.ones((2, 1), bool), cost, np.array([0.]), 3.)
    assert not skip.any() and omitted[0] == 0.
    skip, omitted = omit(predicted, np.zeros((2, 1), bool), cost, np.array([9.]), 3.)
    assert not skip.any() and omitted[0] == 0.


def test_cheapest_omission_zero_predicted_charge_is_omitted_first_at_no_cost():
    skip, omitted = omit(np.array([[0.], [1.]]), np.ones((2, 1), bool), np.array([1., 1.]), np.array([.5]), 1.)
    np.testing.assert_array_equal(skip[:, 0], [True, False])
    assert omitted[0] == 0.


def test_compiled_omission_matches_the_choice_written_with_numpy():
    rng = np.random.default_rng(9)
    for _ in range(50):
        packets, receivers = int(rng.integers(0, 30)), int(rng.integers(1, 8))
        predicted = rng.normal(size=(packets, receivers))*rng.exponential(1., (packets, 1))
        candidate = rng.uniform(size=(packets, receivers)) < .6
        cost = rng.integers(1, 50, packets).astype(float)
        budget = 1e-1*abs(predicted.sum(0)); budget[0] = 0.
        skip, omitted = omit(predicted, candidate, cost, budget, 3.)
        for j in range(receivers):
            pool = [n for n in range(packets) if candidate[n, j]]
            expected = np.zeros(packets, bool); used = 0.
            if pool and budget[j] > 0:
                ratio = np.array([cost[n]/max(3.*abs(predicted[n, j]), CHARGE_FLOOR_PE) for n in pool])
                for index in np.argsort(-ratio, kind='stable'):
                    n = pool[index]; charge = 3.*abs(predicted[n, j])
                    if used+charge <= budget[j]:
                        used += charge; expected[n] = True
            np.testing.assert_array_equal(skip[:, j], expected)
            assert omitted[j] == used/3.


def test_the_centroid_of_equal_points_is_their_middle_and_keeps_the_light():
    from types import SimpleNamespace
    points = SimpleNamespace(angular=np.array([[[1., .5], [1., -.5]]]), points_m=np.array([[0., 0., 0.], [0., 0., 2.]]),
                             times_ns=np.zeros(2))
    optics = SimpleNamespace(positions_m=np.array([[0., 0., 3.], [0., 0., 21.]]), radial_window_m=(0.1, 100.))
    centroid = ge2_omission.packet_centroid(4, points, np.array([0, 1]), frame=None, optics=optics, near_factor=5.)
    assert centroid.source.points_m.tolist() == [[0., 0., 1.]]
    assert centroid.source.angular.tolist() == [[[2., 0.]]]
    assert centroid.candidate.tolist() == [False, True] and centroid.cost == 2.
