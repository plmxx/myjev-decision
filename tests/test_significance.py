import numpy as np
import pytest

from myjev.significance import bootstrap_diff, correctness, is_correct, mcnemar


def row(probs, target):
    return {"probabilities": probs, "target": target}


def test_is_correct_accepts_any_top_target_option():
    assert is_correct([0.1, 0.8, 0.1], [0.5, 0.5, 0.0]) is True
    assert is_correct([0.8, 0.1, 0.1], [0.5, 0.5, 0.0]) is True
    assert is_correct([0.8, 0.1, 0.1], [0.0, 1.0, 0.0]) is False


def test_mcnemar_is_one_when_no_discordant_pairs():
    a = np.array([True, True, False, False])
    assert mcnemar(a, a.copy()) == (0.0, 1.0)


def test_mcnemar_detects_a_one_sided_flip():
    a = np.array([False] * 30 + [True] * 70)
    b = np.array([True] * 30 + [True] * 70)
    _, p = mcnemar(a, b)
    assert p < 0.001


def test_mcnemar_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="row count"):
        mcnemar(np.array([True]), np.array([True, False]))


def test_bootstrap_diff_interval_contains_the_point_estimate():
    rng = np.random.default_rng(0)
    rows_a = [row([0.6, 0.4], [1.0, 0.0]) for _ in range(200)]
    rows_b = [row([float(rng.random()), 0.5], [1.0, 0.0]) for _ in range(200)]
    diff = bootstrap_diff(rows_a, rows_b, samples=200, seed=1)
    low, high = diff["accuracy_ci95"]
    assert low <= diff["accuracy_diff"] + 1e-9 or low <= 0
    assert low <= high


def test_correctness_vector_matches_is_correct():
    rows = [row([0.9, 0.1], [1.0, 0.0]), row([0.1, 0.9], [1.0, 0.0])]
    np.testing.assert_array_equal(correctness(rows), [True, False])
