import json

import numpy as np
import pytest

pytest.importorskip("mlx.core")

from myjev.data import Example  # noqa: E402
from myjev.evaluate import expected_calibration_error, score  # noqa: E402
from myjev.train import collate, encode_example, load_config_summary, save_adapter_config  # noqa: E402


class FakeTokenizer:
    """Encodes one token per character; option letters map to their ordinal."""

    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [ord(c) for c in text.strip()] if len(text.strip()) == 1 else [ord(c) for c in text]

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking) -> str:
        return f"<u>{messages[0]['content']}</u>"


def make_example(options: tuple[str, ...] = ("a", "b"), target: tuple[float, ...] = (1.0, 0.0)) -> Example:
    return Example(kind="choice", source="s", state="st", question="q", options=options, target=target)


def test_encode_example_maps_each_option_to_its_letter_token():
    encoded = encode_example(FakeTokenizer(), make_example(), max_tokens=10_000)
    assert encoded.letter_ids == (ord("A"), ord("B"))
    assert encoded.target == (1.0, 0.0)


def test_encode_example_returns_none_when_prompt_is_too_long():
    assert encode_example(FakeTokenizer(), make_example(), max_tokens=5) is None


def test_collate_right_pads_and_records_last_real_position():
    tokenizer = FakeTokenizer()
    short = encode_example(tokenizer, make_example(), max_tokens=10_000)
    long = encode_example(tokenizer, make_example(("a", "b", "c"), (0.5, 0.5, 0.0)), max_tokens=10_000)
    batch = collate([short, long], pad_token_id=0)

    assert batch.tokens.shape == (2, len(long.tokens))
    assert batch.last_positions.tolist() == [len(short.tokens) - 1, len(long.tokens) - 1]
    assert batch.tokens[0, len(short.tokens)].item() == 0


def test_collate_pads_option_slots_and_masks_them():
    tokenizer = FakeTokenizer()
    two = encode_example(tokenizer, make_example(), max_tokens=10_000)
    three = encode_example(tokenizer, make_example(("a", "b", "c"), (0.5, 0.5, 0.0)), max_tokens=10_000)
    batch = collate([two, three], pad_token_id=0)

    assert batch.letter_ids.shape == (2, 3)
    assert batch.mask.tolist() == [[True, True, False], [True, True, True]]
    assert batch.target[0].tolist() == [1.0, 0.0, 0.0]


def test_adapter_config_round_trips_with_what_mlx_lm_reads(tmp_path):
    save_adapter_config(tmp_path, num_layers=8, rank=16, scale=2.0, dropout=0.05, keys=("self_attn.q_proj",))
    config = json.loads((tmp_path / "adapter_config.json").read_text())
    assert config["fine_tune_type"] == "lora"
    assert config["num_layers"] == 8
    assert config["lora_parameters"] == {"rank": 16, "scale": 2.0, "dropout": 0.05, "keys": ["self_attn.q_proj"]}
    assert load_config_summary(tmp_path) == "lora layers=8 rank=16"


def test_score_counts_any_top_target_option_as_correct():
    example = make_example(("a", "b", "c"), (0.5, 0.5, 0.0))
    scores = score([np.array([0.1, 0.8, 0.1])], [example])
    assert scores.accuracy == 1.0


def test_score_cross_entropy_is_low_for_a_confident_correct_answer():
    good = score([np.array([0.99, 0.01])], [make_example()])
    bad = score([np.array([0.01, 0.99])], [make_example()])
    assert good.cross_entropy < bad.cross_entropy
    assert good.accuracy == 1.0
    assert bad.accuracy == 0.0


def test_calibration_error_is_zero_when_confidence_matches_accuracy():
    confidences = np.array([0.75, 0.75, 0.75, 0.75])
    correct = np.array([1.0, 1.0, 1.0, 0.0])
    assert expected_calibration_error(confidences, correct) == pytest.approx(0.0)
