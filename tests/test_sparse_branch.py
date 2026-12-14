"""Sparse Branch: the sparsemax support that decides how many regions stay open."""
import random

from geojev.search import sparsemax_support


def test_uniform_distribution_keeps_the_cap():
    assert sparsemax_support([1 / 9] * 9, kmax=6) == 6


def test_near_one_hot_keeps_one():
    assert sparsemax_support([0.999] + [0.001 / 8] * 8, kmax=6) == 1


def test_sharper_distribution_never_opens_more_regions():
    flat = [0.16, 0.12, 0.12, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10]
    sharp = [0.5, 0.3, 0.1, 0.04, 0.02, 0.02, 0.01, 0.005, 0.005]
    assert sparsemax_support(sharp, 6) <= sparsemax_support(flat, 6)


def test_deterministic():
    sharp = [0.5, 0.3, 0.1, 0.04, 0.02, 0.02, 0.01, 0.005, 0.005]
    assert all(sparsemax_support(sharp, 6) == 2 for _ in range(5))


def test_order_of_the_input_does_not_matter():
    peaked = [0.30, 0.20, 0.15, 0.10, 0.08, 0.06, 0.05, 0.04, 0.02]
    shuffled = peaked[::-1]
    assert sparsemax_support(peaked, 6) == sparsemax_support(shuffled, 6)


def test_support_stays_within_one_and_cap_on_random_distributions():
    rnd = random.Random(0)
    for _ in range(2000):
        v = [max(1e-9, rnd.random()) for _ in range(9)]
        s = sum(v)
        assert 1 <= sparsemax_support([x / s for x in v], kmax=6) <= 6


def test_two_group_distribution_keeps_the_small_group():
    two = [0.30, 0.25, 0.25, 0.05, 0.05, 0.04, 0.03, 0.02, 0.01]
    assert sparsemax_support(two, 6) == 3


TESTS = [
    test_uniform_distribution_keeps_the_cap,
    test_near_one_hot_keeps_one,
    test_sharper_distribution_never_opens_more_regions,
    test_deterministic,
    test_order_of_the_input_does_not_matter,
    test_support_stays_within_one_and_cap_on_random_distributions,
    test_two_group_distribution_keeps_the_small_group,
]
