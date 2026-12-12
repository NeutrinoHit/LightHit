"""Vector greedy level choice against the sequential loop it replaces."""
import numpy as np
from lighthit.receiver_time import GreedyCount, greedy_count, time_levels


def reference(coarse, fine, budget):
    levels = np.zeros(len(coarse), np.int8); remaining = float(np.sum(coarse))
    if budget == 0:
        return np.full(len(coarse), 2, np.int8), 0.
    if remaining > budget:
        for j in np.argsort(coarse-fine)[::-1]:
            if coarse[j] <= fine[j]:
                continue
            levels[j] = 1; remaining -= coarse[j]-fine[j]
            if remaining <= budget:
                break
    if remaining > budget:
        current = np.where(levels == 0, coarse, fine)
        for j in np.argsort(current)[::-1]:
            levels[j] = 2; remaining -= current[j]
            if remaining <= budget:
                break
    return levels, max(0., remaining)


def test_time_levels_match_sequential_choice():
    rng = np.random.default_rng(4)
    for case in range(400):
        n = int(rng.integers(0, 60))
        coarse = rng.exponential(1., n); fine = coarse*rng.uniform(0, 1.3, n)
        budget = 0. if case % 50 == 0 else rng.uniform(0, 1.2)*coarse.sum()
        chosen = time_levels(coarse, fine, budget)
        levels, remaining = chosen.level, chosen.remaining
        expected, rest = reference(coarse, fine, budget)
        np.testing.assert_array_equal(levels, expected)
        assert remaining == rest


def test_greedy_count_is_sequential_subtraction():
    values = np.array([.5, .25, .125, .0625])
    assert greedy_count(values, 1., .3) == GreedyCount(count=2, remaining=.25)
    assert greedy_count(values, 1., 0.) == GreedyCount(count=4, remaining=.0625)
    assert greedy_count(np.empty(0), 1., .3) == GreedyCount(count=0, remaining=1.)
