"""Tests for the PyTorch decider's prompt/letter logic. They stub the model, so they need no GPU or download."""

from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("torch")

from myjev.torch_decider import TorchConfig, TorchDecider  # noqa: E402


class FakeTokenizer:
    """Mimics the real tokenizer where it matters: " A" is one token, other text one token per char."""

    pad_token_id = 0

    def encode(self, text, add_special_tokens=True):
        if len(text) == 2 and text[0] == " ":
            return [1000 + ord(text[1])]
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        return f"<u>{messages[0]['content']}</u>"


def make_decider(temperature=2.0, adapter=None):
    """Build a TorchDecider without loading a model by patching the heavy constructor."""

    def fake_load(self):
        self._tokenizer = FakeTokenizer()
        self._model = lambda ids: None  # replaced per test
        self.name = "stub"

    with patch.object(TorchDecider, "_load", fake_load):
        return TorchDecider(TorchConfig(model="stub", adapter=adapter, temperature=temperature))


def test_temperature_comes_from_the_argument_first():
    assert make_decider(2.0).temperature == 2.0


def test_temperature_falls_back_to_the_adapter_calibration_file():
    with patch("myjev.torch_decider.load_temperature", return_value=1.25):
        assert make_decider(None, adapter="some/adapter").temperature == 1.25


def test_temperature_falls_back_to_the_default_when_nothing_is_fitted():
    with patch("myjev.torch_decider.load_temperature", return_value=None):
        assert make_decider(None).temperature == pytest.approx(1.411)


def test_prompt_matches_the_training_format():
    decider = make_decider()
    prompt = decider.build_prompt("state text", "which one?", ["a", "b"])
    assert prompt.startswith("Read the state and answer the question")
    assert "A. a" in prompt and "B. b" in prompt
    assert prompt.endswith("Answer:")


@pytest.mark.parametrize("count", [2, 3, 26])
def test_letter_ids_are_single_tokens(count):
    decider = make_decider()
    ids = decider.letter_ids(count)
    assert len(ids) == count
    assert ids[0] == 1000 + ord("A")


def test_letter_ids_reject_too_many_options():
    with pytest.raises(ValueError, match="at most"):
        make_decider().letter_ids(27)


def test_probabilities_apply_temperature_and_normalise():
    decider = make_decider(temperature=2.0)
    soft = np.array([2.0, 0.0, 0.0])
    with patch.object(decider, "option_logits", return_value=soft):
        probs = decider.probabilities("s", "q", ["a", "b", "c"])
    expected = np.exp(soft / 2.0)
    expected = expected / expected.sum()
    np.testing.assert_allclose(probs, expected, rtol=1e-6)


def test_choice_returns_the_argmax_option():
    decider = make_decider(temperature=1.0)
    with patch.object(decider, "option_logits", return_value=np.array([0.0, 5.0, 0.0])):
        decision = decider.choice("s", "q", ["a", "b", "c"])
    assert decision.choice == "b"
    assert decision.probabilities["b"] > 0.9