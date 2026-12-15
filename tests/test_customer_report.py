"""Tests for the customer-data comparison report. No model, GPU or network needed."""

import json

import numpy as np
import pytest

from myjev.customer_data import CustomerDataError, load_examples
from myjev.report import align_answer, render_markdown, run_report


def write(tmp_path, rows):
    path = tmp_path / "customer.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return path


def row(**overrides):
    base = {
        "kind": "choice",
        "state": "订单 9932 的耳机三天了还没发货，物流一直不更新，能帮我看看吗？",
        "question": "这个工单应该交给哪个团队？",
        "options": ["账单", "技术支持", "账户安全", "物流"],
        "target": [0.0, 0.0, 0.0, 1.0],
    }
    base.update(overrides)
    return base


def test_load_examples_reads_valid_rows_with_a_default_source(tmp_path):
    examples = load_examples(write(tmp_path, [row(), row(source="billing")]))
    assert [e.source for e in examples] == ["customer", "billing"]
    assert examples[0].options == ("账单", "技术支持", "账户安全", "物流")
    assert examples[0].target == (0.0, 0.0, 0.0, 1.0)


@pytest.mark.parametrize(
    "bad, message",
    [
        (row(kind="guess"), "kind"),
        (row(options=["only"]), "options"),
        (row(target=[1.0]), "target"),
        (row(target=[0.5, 0.6, 0.0, 0.0]), "sum"),
        (row(target=[-0.5, 1.5, 0.0, 0.0]), "negative"),
        (row(state="   "), "state"),
        (row(options=[f"o{i}" for i in range(27)], target=[1.0] * 27), "options"),
    ],
)
def test_load_examples_rejects_bad_rows(tmp_path, bad, message):
    with pytest.raises(CustomerDataError, match=message):
        load_examples(write(tmp_path, [bad]))


def test_load_examples_reports_the_line_number(tmp_path):
    with pytest.raises(CustomerDataError, match="line 2"):
        load_examples(write(tmp_path, [row(), row(kind="guess")]))


def test_align_choice_uses_the_stated_probabilities():
    probs = align_answer("choice", ("a", "b", "c"), {"choice": "b", "probabilities": {"a": 0.1, "b": 0.7, "c": 0.2}})
    np.testing.assert_allclose(probs, [0.1, 0.7, 0.2], atol=1e-6)


def test_align_noul_handles_the_no_yes_option_order():
    assert align_answer("noul", ("no", "yes"), {"noul": 0.8}) == pytest.approx([0.2, 0.8])
    assert align_answer("noul", ("Yes", "No"), {"noul": 0.8}) == pytest.approx([0.8, 0.2])


def test_align_score_maps_levels_by_text():
    answer = {"score": 1.0, "level": "b", "probabilities": {"a": 0.2, "b": 0.6, "c": 0.2}}
    np.testing.assert_allclose(align_answer("score", ("a", "b", "c"), answer), [0.2, 0.6, 0.2], atol=1e-6)


def test_align_falls_back_to_one_hot_when_probabilities_are_missing():
    assert align_answer("choice", ("a", "b"), {"choice": "b"}) == pytest.approx([0.0, 1.0])


def make_examples(n_good=20, n_bad=20):
    from myjev.data import Example

    rows = []
    for i in range(n_good):
        rows.append(Example("choice", "tickets", f"good {i}", "?", ("a", "b"), (1.0, 0.0)))
    for i in range(n_bad):
        rows.append(Example("choice", "tickets", f"bad {i}", "?", ("a", "b"), (0.0, 1.0)))
    return rows


def test_run_report_scores_both_arms_and_flags_the_winner():
    examples = make_examples()
    good = [np.array([0.9, 0.1]), np.array([0.9, 0.1])]  # perfect on the first 20, wrong on the rest
    perfect = [np.array([0.9, 0.1])] * 20 + [np.array([0.1, 0.9])] * 20
    wrong = [np.array([0.9, 0.1])] * 40
    report = run_report(examples, {"local": perfect, "bailian": wrong})
    assert report["arms"]["local"]["accuracy"] == 1.0
    assert report["arms"]["bailian"]["accuracy"] == pytest.approx(0.5)
    assert report["verdict"][0]["winner"] == "local"
    assert report["verdict"][0]["p_value"] < 0.001


def test_run_report_marks_a_tie_as_no_winner():
    examples = make_examples()
    same = [np.array([0.9, 0.1])] * 20 + [np.array([0.1, 0.9])] * 20
    report = run_report(examples, {"local": same, "bailian": same})
    assert report["verdict"][0]["winner"] == "tie"


def test_render_markdown_contains_tables_verdict_and_caveat():
    examples = make_examples()
    perfect = [np.array([0.9, 0.1])] * 20 + [np.array([0.1, 0.9])] * 20
    wrong = [np.array([0.9, 0.1])] * 40
    text = render_markdown(run_report(examples, {"local": perfect, "bailian": wrong}))
    assert "|" in text and "准确率" in text
    assert "local" in text and "bailian" in text
    assert "仅代表" in text  # sample-size caveat
    assert "McNemar" in text


def test_render_markdown_english():
    examples = make_examples()
    probs = [np.array([0.9, 0.1])] * 40
    text = render_markdown(run_report(examples, {"local": probs, "bailian": probs}), lang="en")
    assert "Accuracy" in text and "sample" in text.lower()

def test_bailian_client_sends_the_systemone_shape_and_aligns_the_answer():
    import httpx

    from myjev.bailian import BailianClient
    from myjev.data import Example

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"answers": {"q": {"choice": "物流", "probabilities": {"账单": 0.1, "技术支持": 0.0, "账户安全": 0.0, "物流": 0.9}}}})

    client = BailianClient(api_key="k", transport=httpx.MockTransport(handler))
    example = Example("choice", "customer", "订单 9932 的耳机三天了还没发货", "这个工单应该交给哪个团队？",
                      ("账单", "技术支持", "账户安全", "物流"), (0.0, 0.0, 0.0, 1.0))
    probs = client.probabilities(example)
    assert seen["url"].endswith("/compatible-mode/v1/systemone")
    assert seen["auth"] == "Bearer k"
    assert seen["body"]["questions"]["q"]["type"] == "choice"
    q = seen["body"]["questions"]["q"]
    assert q["criteria"] == {"账单": "账单", "技术支持": "技术支持", "账户安全": "账户安全", "物流": "物流"}
    assert "options" not in q
    assert probs == pytest.approx([0.1, 0.0, 0.0, 0.9])


def test_bailian_client_raises_on_http_error():
    import httpx

    from myjev.bailian import BailianClient, BailianError
    from myjev.data import Example

    client = BailianClient(api_key="k", transport=httpx.MockTransport(lambda r: httpx.Response(401, text="bad key")))
    with pytest.raises(BailianError, match="401"):
        client.probabilities(Example("choice", "c", "s", "q", ("a", "b"), (1.0, 0.0)))


def test_align_score_handles_numeric_keys_with_a_legend():
    answer = {
        "type": "score",
        "score": 1.29,
        "legend": {"0": "满意", "1": "略有不满", "2": "明显不满", "3": "非常愤怒"},
        "probabilities": {"0": 0.01, "1": 0.69, "2": 0.29, "3": 0.01},
    }
    probs = align_answer("score", ("满意", "略有不满", "明显不满", "非常愤怒"), answer)
    np.testing.assert_allclose(probs, [0.01, 0.69, 0.29, 0.01], atol=1e-6)


def test_bailian_payload_uses_levels_for_score_and_no_criteria_for_noul():
    from myjev.bailian import BailianClient
    from myjev.data import Example

    client = BailianClient(api_key="k", transport=httpx_mock())
    score_q = client.payload(Example("score", "c", "s", "?", ("低", "中", "高"), (0.0, 1.0, 0.0)))["questions"]["q"]
    noul_q = client.payload(Example("noul", "c", "s", "?", ("no", "yes"), (0.0, 1.0)))["questions"]["q"]
    assert score_q["criteria"] == ["低", "中", "高"]
    assert "criteria" not in noul_q


def httpx_mock():
    import httpx

    return httpx.MockTransport(lambda r: httpx.Response(200, json={"answers": {"q": {"noul": 0.5}}}))
