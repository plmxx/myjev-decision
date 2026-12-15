from collections import Counter

from myjev.data import Example
from myjev.data_qa import audit, flags_for, render


def ex(state="帮我点杯奶茶", answer=0, options=("杨枝甘露", "生椰拿铁"), question="选哪个？"):
    target = tuple(1.0 if i == answer else 0.0 for i in range(len(options)))
    return Example("choice", "customer", state, question, options, target)


def test_clean_row_has_no_flags():
    row = ex(state="我要生椰拿铁", answer=1, options=("杨枝甘露", "生椰拿铁"))
    assert flags_for(row, Counter()) == []


def test_named_option_mismatch_is_flagged():
    row = ex(state="帮我点一杯生椰拿铁", answer=0, options=("杨枝甘露", "生椰拿铁"))
    assert "named_option_mismatch" in flags_for(row, Counter())


def test_attribute_conflict_catches_hot_versus_ice():
    row = ex(state="帮我换成热的", answer=0, options=("冰美式", "热美式"))
    assert "attribute_conflict" in flags_for(row, Counter())


def test_attribute_agreement_is_not_flagged():
    row = ex(state="帮我换成热的", answer=1, options=("冰美式", "热美式"))
    assert "attribute_conflict" not in flags_for(row, Counter())


def test_ordinal_utterance_is_flagged():
    row = ex(state="第三个", answer=0)
    assert "ordinal_utterance" in flags_for(row, Counter())


def test_duplicates_are_flagged_on_the_second_occurrence():
    seen = Counter()
    first = flags_for(ex(), seen)
    second = flags_for(ex(), seen)
    assert "duplicate" not in first
    assert "duplicate" in second


def test_audit_counts_and_render_list_the_rows():
    rows = [ex(), ex(state="第三个"), ex(state="帮我点生椰拿铁", answer=0, options=("杨枝甘露", "生椰拿铁"))]
    result = audit(rows)
    assert result["rows"] == 3
    assert result["flagged"] == 3
    text = render(result)
    assert "序数说法" in text and "点名" in text
    assert "| 2 |" in text
