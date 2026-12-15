from pathlib import Path

import pytest

from myjev.customer_data import load_examples

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
TEMPLATES = ["train_data_template.jsonl", "train_data_template_en.jsonl"]


@pytest.mark.parametrize("path", TEMPLATES)
def test_template_has_one_row_per_question_type(path):
    examples = load_examples(EXAMPLES / path)
    assert len(examples) == 3
    assert [e.kind for e in examples] == ["choice", "noul", "score"]


def test_english_template_matches_the_translated_scenarios():
    examples = load_examples(EXAMPLES / "train_data_template_en.jsonl")
    assert examples[0].question == "What programming language is this code written in?"
    assert examples[1].options == ("no", "yes")
    assert examples[2].options[-1].startswith("angry")
