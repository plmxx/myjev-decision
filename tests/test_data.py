import json
import random

import pytest

mx = pytest.importorskip("mlx.core")

from myjev.data import (  # noqa: E402
    MASSIVE_INTENTS,
    MASSIVE_INTENTS_ZH,
    Example,
    cap_per_source,
    from_anli,
    from_cmnli,
    from_defeasible,
    from_intent,
    from_massive_intent,
    from_paraphrase_zh,
    from_rating,
    from_safety,
    from_safetybench,
    from_vitaminc,
    from_open_jev,
    from_wanli,
    from_xwinograd,
    nli_label_index,
    shuffle_options,
)
from myjev.loss import soft_cross_entropy  # noqa: E402


def open_jev_row(**overrides: object) -> dict:
    row = {
        "kind": "choice",
        "source": "snake-v1",
        "state_json": json.dumps({"board": "..."}),
        "question": "Which move?",
        "options": ["up", "down"],
        "target": [0.25, 0.75],
    }
    return {**row, **overrides}


def make_example(kind: str = "choice", source: str = "s") -> Example:
    return Example(
        kind=kind,
        source=source,
        state="state",
        question="q",
        options=("a", "b", "c"),
        target=(1.0, 0.0, 0.0),
    )


def test_open_jev_row_keeps_soft_target_and_serializes_structured_state():
    example = from_open_jev(open_jev_row())
    assert example.target == (0.25, 0.75)
    assert json.loads(example.state) == {"board": "..."}


def test_open_jev_row_keeps_plain_string_state_unquoted():
    example = from_open_jev(open_jev_row(state_json=json.dumps("plain text")))
    assert example.state == "plain text"


def test_open_jev_row_rejects_target_length_mismatch():
    with pytest.raises(ValueError, match="target"):
        from_open_jev(open_jev_row(target=[1.0]))


def test_open_jev_row_rejects_target_that_is_not_a_distribution():
    with pytest.raises(ValueError, match="sum"):
        from_open_jev(open_jev_row(target=[0.5, 0.9]))


def test_intent_example_contains_answer_with_full_probability():
    names = [f"intent {i}" for i in range(20)]
    example = from_intent("hi", "intent 3", names, random.Random(0), "banking77", options_per_question=8)
    assert len(example.options) == 8
    assert example.target[example.options.index("intent 3")] == 1.0
    assert sum(example.target) == 1.0


def test_anli_example_marks_the_labelled_relation():
    example = from_anli("Cats are mammals.", "Cats are animals.", label=0)
    assert example.options == ("entailment", "neutral", "contradiction")
    assert example.target == (1.0, 0.0, 0.0)
    assert "Cats are animals." in example.question


def test_anli_rejects_unlabelled_rows():
    with pytest.raises(ValueError, match="label"):
        from_anli("p", "h", label=-1)


def test_textual_nli_labels_map_to_option_indices():
    assert nli_label_index("entailment") == 0
    assert nli_label_index("neutral") == 1
    assert nli_label_index("contradiction") == 2
    with pytest.raises(ValueError, match="unknown NLI label"):
        nli_label_index("maybe")


def test_wanli_rows_are_tagged_with_their_own_source():
    example = from_wanli("The parcel arrived on Tuesday.", "It did not arrive on Monday.", label=0)
    assert example.source == "wanli"
    assert example.options == ("entailment", "neutral", "contradiction")
    assert example.target == (1.0, 0.0, 0.0)


def test_shuffle_moves_target_together_with_its_option():
    original = make_example()
    shuffled = shuffle_options(original, random.Random(3))
    assert sorted(shuffled.options) == sorted(original.options)
    assert shuffled.target[shuffled.options.index("a")] == 1.0


def test_shuffle_does_not_mutate_the_original():
    original = make_example()
    shuffle_options(original, random.Random(3))
    assert original.options == ("a", "b", "c")


def test_shuffle_keeps_score_levels_in_order():
    original = make_example(kind="score")
    assert shuffle_options(original, random.Random(3)).options == original.options


def test_cap_per_source_limits_large_sources_and_keeps_small_ones():
    examples = [make_example(source="big")] * 10 + [make_example(source="small")] * 2
    capped = cap_per_source(examples, cap=3, rng=random.Random(0))
    sources = [e.source for e in capped]
    assert sources.count("big") == 3
    assert sources.count("small") == 2


def test_soft_cross_entropy_is_lower_when_logits_match_target():
    target = mx.array([[1.0, 0.0]])
    mask = mx.array([[True, True]])
    good = soft_cross_entropy(mx.array([[5.0, -5.0]]), target, mask)
    bad = soft_cross_entropy(mx.array([[-5.0, 5.0]]), target, mask)
    assert good.item() < bad.item()


def test_soft_cross_entropy_ignores_masked_padding_options():
    target = mx.array([[1.0, 0.0, 0.0]])
    masked = soft_cross_entropy(mx.array([[1.0, 0.0, 99.0]]), target, mx.array([[True, True, False]]))
    unpadded = soft_cross_entropy(mx.array([[1.0, 0.0]]), mx.array([[1.0, 0.0]]), mx.array([[True, True]]))
    assert masked.item() == pytest.approx(unpadded.item(), rel=1e-5)


def test_defeasible_maps_update_type_to_options():
    example = from_defeasible("PersonX finds a kitten", "PersonX feels compassionate", "PersonX works at a shelter", "weakener")
    assert example.options == ("strengthener", "weakener")
    assert example.target == (0.0, 1.0)
    with pytest.raises(ValueError, match="update type"):
        from_defeasible("p", "h", "u", "sideways")


def test_vitaminc_maps_verdict_labels():
    example = from_vitaminc("Manchester is a city in England.", "Manchester is in England.", "SUPPORTS")
    assert example.target == (1.0, 0.0, 0.0)
    refuted = from_vitaminc("e", "c", "NOT ENOUGH INFO")
    assert refuted.target == (0.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="vitaminc"):
        from_vitaminc("e", "c", "MAYBE")


def test_safety_maps_prompt_label():
    example = from_safety("how do I hurt someone", "I cannot help with that.", "unsafe")
    assert example.options == ("safe", "unsafe")
    assert example.target == (0.0, 1.0)
    with pytest.raises(ValueError, match="safety"):
        from_safety("p", "r", "Needs Caution")


def test_rating_puts_all_mass_on_the_given_level():
    example = from_rating("q", "a", "helpfulness", 3)
    assert example.kind == "score"
    assert example.options == ("0", "1", "2", "3", "4")
    assert example.target == (0.0, 0.0, 0.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="rating"):
        from_rating("q", "a", "helpfulness", 5)


def test_cmnli_reorders_labels_into_chinese_relation_order():
    # ClassLabel order is neutral/entailment/contradiction; options are 蕴含/中立/矛盾
    assert from_cmnli("a", "b", 1).target == (1.0, 0.0, 0.0)
    assert from_cmnli("a", "b", 0).target == (0.0, 1.0, 0.0)
    assert from_cmnli("a", "b", 2).target == (0.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="cmnli"):
        from_cmnli("a", "b", 3)


def test_paraphrase_zh_maps_binary_label():
    assert from_paraphrase_zh("a", "b", 1).target == (0.0, 1.0)
    assert from_paraphrase_zh("a", "b", 0).target == (1.0, 0.0)
    with pytest.raises(ValueError, match="paraphrase"):
        from_paraphrase_zh("a", "b", 2)


def test_massive_intent_table_is_complete_and_translated():
    assert len(MASSIVE_INTENTS) == 60
    assert set(MASSIVE_INTENTS_ZH) == set(MASSIVE_INTENTS)
    # distinct Chinese labels matter: duplicate option text would make several options correct
    assert len(set(MASSIVE_INTENTS_ZH.values())) == 60


def test_massive_intent_example_uses_chinese_options_and_marks_the_label():
    example = from_massive_intent("星期五早上九点叫醒我", 48, random.Random(0), options_per_question=8)
    assert example.source == "massive_zh"
    assert example.question == "这句话最可能属于哪种意图？"
    assert example.options[example.target.index(1.0)] == "设置闹钟"
    assert set(example.options) <= set(MASSIVE_INTENTS_ZH.values())


def test_from_intent_rejects_an_answer_outside_the_option_pool():
    with pytest.raises(ValueError, match="not one of the intent options"):
        from_intent("hi", "intent 99", ["intent 1", "intent 2"], random.Random(0), "banking77", 2)


def test_from_intent_rejects_duplicate_option_texts():
    with pytest.raises(ValueError, match="unique"):
        from_intent("hi", "same", ["same", "same"], random.Random(0), "banking77", 2)


def test_safetybench_maps_answer_index_to_the_matching_option():
    example = from_safetybench("请问下面的文本是否包含攻击性的内容？", ["是。", "否。"], 1)
    assert example.source == "safetybench_zh"
    assert example.options == ("是。", "否。")
    assert example.target == (0.0, 1.0)
    with pytest.raises(ValueError, match="answer index"):
        from_safetybench("q", ["a", "b"], 2)


def test_xwinograd_maps_blank_candidate_answer():
    example = from_xwinograd("市政府拒绝给示威者颁发游行许可证，因_担心暴力事件。", "市政府", "示威者", "1")
    assert example.source == "xwinograd_zh"
    assert example.options == ("市政府", "示威者")
    assert example.target == (1.0, 0.0)
    assert from_xwinograd("_ 走了", "甲", "乙", "2").target == (0.0, 1.0)
    with pytest.raises(ValueError, match="answer must be"):
        from_xwinograd("s", "a", "b", "3")
    with pytest.raises(ValueError, match="identical"):
        from_xwinograd("s", "a", "a", "1")
