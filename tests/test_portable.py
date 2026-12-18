import random

import pytest

from myjev.data import Example
from myjev.encoding import EncodedExample, effective_chat_template, encode_example, encode_prompt, length_bucketed
from myjev.lora_convert import convert_key, mlx_adapter_config
from myjev.prompt import build_choice_prompt


class FakeTokenizer:
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [ord(c) for c in text.strip()] if len(text.strip()) == 1 else [ord(c) for c in text]

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking) -> str:
        return f"<u>{messages[0]['content']}</u>"


def encoded(length: int) -> EncodedExample:
    return EncodedExample(tokens=(1,) * length, letter_ids=(65, 66), target=(1.0, 0.0))


class FakeChatTokenizer(FakeTokenizer):
    chat_template = "<u>{{ content }}</u>"


def test_encoding_module_works_without_mlx_or_torch():
    example = Example("choice", "s", "st", "q", ("a", "b"), (1.0, 0.0))
    assert encode_example(FakeTokenizer(), example, max_tokens=10_000).letter_ids == (65, 66)


def test_chat_template_is_used_only_when_the_tokenizer_has_one():
    assert effective_chat_template(FakeChatTokenizer(), True) is True
    assert effective_chat_template(FakeTokenizer(), True) is False
    assert effective_chat_template(FakeChatTokenizer(), False) is False


def test_encode_prompt_falls_back_to_raw_text_without_a_template():
    prompt = build_choice_prompt("st", "q", ["a", "b"])
    assert encode_prompt(FakeTokenizer(), prompt, use_chat_template=True) == FakeTokenizer().encode(prompt)
    assert encode_prompt(FakeChatTokenizer(), prompt) != FakeChatTokenizer().encode(prompt)


def test_length_bucketed_covers_every_example_once():
    examples = [encoded(n) for n in range(1, 41)]
    chunks = list(length_bucketed(examples, batch_size=4, rng=random.Random(0)))
    assert sorted(len(e.tokens) for chunk in chunks for e in chunk) == list(range(1, 41))


def test_length_bucketed_groups_similar_lengths():
    examples = [encoded(n) for n in range(1, 41)]
    for chunk in length_bucketed(examples, batch_size=4, rng=random.Random(0)):
        lengths = [len(e.tokens) for e in chunk]
        assert max(lengths) - min(lengths) <= 3


def test_length_bucketed_does_not_reorder_the_input():
    examples = [encoded(n) for n in range(1, 11)]
    before = list(examples)
    list(length_bucketed(examples, batch_size=2, rng=random.Random(0)))
    assert examples == before


def test_convert_key_maps_peft_lora_a_to_mlx_name():
    source = "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight"
    assert convert_key(source) == "language_model.model.layers.3.self_attn.q_proj.lora_a"


def test_convert_key_maps_causal_lm_layout_and_lora_b():
    source = "base_model.model.model.layers.7.mlp.up_proj.lora_B.weight"
    assert convert_key(source) == "language_model.model.layers.7.mlp.up_proj.lora_b"


def test_convert_key_rejects_unknown_tensors():
    with pytest.raises(ValueError, match="unexpected"):
        convert_key("base_model.model.lm_head.weight")


def test_mlx_adapter_config_turns_alpha_into_scale_and_module_paths():
    peft_config = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05}
    keys = [
        "language_model.model.layers.0.mlp.up_proj.lora_a",
        "language_model.model.layers.23.self_attn.q_proj.lora_b",
    ]
    config = mlx_adapter_config(peft_config, keys, total_layers=24)
    assert config["fine_tune_type"] == "lora"
    assert config["num_layers"] == 24
    assert config["lora_parameters"]["rank"] == 16
    assert config["lora_parameters"]["scale"] == 2.0
    assert sorted(config["lora_parameters"]["keys"]) == ["mlp.up_proj", "self_attn.q_proj"]


def test_mlx_adapter_config_counts_layers_from_the_last_layer():
    keys = ["language_model.model.layers.20.mlp.up_proj.lora_a"]
    config = mlx_adapter_config({"r": 8, "lora_alpha": 8, "lora_dropout": 0.0}, keys, total_layers=24)
    assert config["num_layers"] == 4


def test_mlx_adapter_config_rejects_a_layer_count_smaller_than_the_adapter():
    keys = ["language_model.model.layers.31.mlp.up_proj.lora_a"]
    with pytest.raises(ValueError, match="total-layers"):
        mlx_adapter_config({"r": 8, "lora_alpha": 8, "lora_dropout": 0.0}, keys, total_layers=24)


def test_commercial_plan_drops_only_the_non_commercial_sources():
    from myjev.sources import COMMERCIAL_EXCLUDED, MixtureConfig, mixture_plan

    open_plan = mixture_plan(MixtureConfig())
    commercial = mixture_plan(MixtureConfig(commercial=True))
    assert {"anli", "vitaminc", "cmnli", "afqmc"} & set(commercial) == set()
    assert {"anli", "vitaminc", "cmnli", "afqmc"} <= set(open_plan)
    assert {"banking77", "clinc150", "wanli", "defeasible", "safety", "ratings"} <= set(commercial)
    assert commercial["massive_zh"] == 4000
    assert COMMERCIAL_EXCLUDED == {"facebook/anli", "tals/vitaminc", "clue/clue"}


def test_zero_zh_quota_drops_the_source_from_the_plan():
    from myjev.sources import MixtureConfig, mixture_plan

    assert "massive_zh" not in mixture_plan(MixtureConfig(zh_intent=0))
