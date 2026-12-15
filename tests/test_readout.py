import math

import numpy as np
import pytest

from myjev.prompt import build_choice_prompt, build_noul_prompt, option_labels
from myjev.readout import probabilities_from_logits


def test_option_labels_are_letters_in_order():
    assert option_labels(3) == ("A", "B", "C")


def test_option_labels_reject_too_many_options():
    with pytest.raises(ValueError, match="at most"):
        option_labels(27)


def test_option_labels_reject_empty():
    with pytest.raises(ValueError, match="at least"):
        option_labels(0)


def test_choice_prompt_lists_every_option_with_its_label():
    prompt = build_choice_prompt(
        state="My card was charged twice.",
        instructions="Which team should handle this?",
        options=["billing", "technical"],
    )
    assert "A. billing" in prompt
    assert "B. technical" in prompt
    assert "My card was charged twice." in prompt
    assert prompt.rstrip().endswith("Answer:")


def test_noul_prompt_offers_yes_and_no():
    prompt = build_noul_prompt(state="Refund please", instructions="Is this a refund request?")
    assert "A. Yes" in prompt
    assert "B. No" in prompt


def test_probabilities_sum_to_one_and_follow_logits():
    logits = np.array([2.0, 0.0, -1.0])
    probs = probabilities_from_logits(logits, temperature=1.0)
    assert math.isclose(float(probs.sum()), 1.0, rel_tol=1e-6)
    assert probs[0] > probs[1] > probs[2]


def test_higher_temperature_flattens_distribution():
    logits = np.array([3.0, 0.0])
    sharp = probabilities_from_logits(logits, temperature=1.0)
    flat = probabilities_from_logits(logits, temperature=3.0)
    assert flat[0] < sharp[0]


def test_probabilities_do_not_mutate_input():
    logits = np.array([1.0, 2.0])
    original = logits.copy()
    probabilities_from_logits(logits, temperature=2.0)
    np.testing.assert_array_equal(logits, original)


def test_probabilities_are_stable_for_large_logits():
    probs = probabilities_from_logits(np.array([1000.0, 999.0]), temperature=1.0)
    assert np.all(np.isfinite(probs))


def test_non_positive_temperature_is_rejected():
    with pytest.raises(ValueError, match="temperature"):
        probabilities_from_logits(np.array([1.0, 2.0]), temperature=0.0)
