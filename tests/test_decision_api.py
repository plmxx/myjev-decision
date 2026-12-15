"""Tests for the shared decision-serving layer. They use a stub decider, so no torch is needed."""

import pytest

from myjev.decision_api import (
    RequestError,
    answer_request,
    check_api_key,
    parse_request,
)


class StubDecider:
    """Prefers the first option; records the calls it receives."""

    temperature = 2.0

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, tuple[str, ...]]] = []

    def probabilities(self, state: str, instructions: str, options: list[str]):
        import numpy as np

        self.calls.append((state, instructions, tuple(options)))
        weights = np.arange(len(options), 0, -1, dtype=float)
        return weights / weights.sum()


def body(**overrides) -> dict:
    base = {"state": "text", "questions": {"q": {"type": "noul", "instructions": "Is it?"}}}
    base.update(overrides)
    return base


def test_parse_accepts_all_question_types():
    request = parse_request(
        {
            "state": "s",
            "questions": {
                "team": {"type": "choice", "instructions": "?", "options": ["a", "b"]},
                "refund": {"type": "noul", "instructions": "?"},
                "anger": {"type": "score", "instructions": "?", "levels": ["low", "high"]},
            },
        }
    )
    assert [q.kind for q in request.questions] == ["choice", "noul", "score"]


def test_structured_state_is_serialized():
    assert parse_request({"state": {"a": 1}, "questions": {"q": {"type": "noul", "instructions": "?"}}}).state == '{"a": 1}'


@pytest.mark.parametrize(
    "payload, message",
    [
        ([], "object"),
        ({"questions": {"q": {"type": "noul", "instructions": "?"}}}, "state"),
        ({"state": "s"}, "questions"),
        ({"state": "s", "questions": {}}, "questions"),
        (body(questions={"q": {"type": "guess", "instructions": "?"}}), "type"),
        (body(questions={"q": {"type": "noul"}}), "instructions"),
        (body(questions={"q": {"type": "choice", "instructions": "?", "options": ["a"]}}), "options"),
        (body(questions={"q": {"type": "score", "instructions": "?"}}), "levels"),
        (body(state="x" * 200_001), "too long"),
    ],
)
def test_parse_rejects_invalid_requests(payload, message):
    with pytest.raises(RequestError, match=message):
        parse_request(payload)


def test_parse_rejects_more_than_26_options():
    with pytest.raises(RequestError, match="at most"):
        parse_request(body(questions={"q": {"type": "choice", "instructions": "?", "options": [f"o{i}" for i in range(27)]}}))


def test_choice_answer_has_probabilities_confidence_and_latency():
    decider = StubDecider()
    response = answer_request(decider, parse_request(body(questions={"q": {"type": "choice", "instructions": "?", "options": ["a", "b", "c"]}})))
    answer = response["answers"]["q"]
    assert answer["choice"] == "a"
    assert answer["confidence"] == pytest.approx(answer["probabilities"]["a"])
    assert response["temperature"] == 2.0
    assert response["latency_ms"] >= 0


def test_noul_returns_probability_of_yes_and_uses_yes_no_options():
    decider = StubDecider()
    answer = answer_request(decider, parse_request(body()))["answers"]["q"]
    assert answer["noul"] == pytest.approx(2 / 3)
    assert decider.calls[0][2] == ("Yes", "No")


def test_score_returns_expected_level_index():
    request = parse_request(body(questions={"q": {"type": "score", "instructions": "?", "levels": ["low", "mid", "high"]}}))
    answer = answer_request(StubDecider(), request)["answers"]["q"]
    assert answer["score"] == pytest.approx((0 * 3 + 1 * 2 + 2 * 1) / 6)
    assert answer["level"] == "low"


def test_api_key_is_optional_when_not_configured():
    assert check_api_key(None, {}) is True
    assert check_api_key(None, {"authorization": "Bearer anything"}) is True


def test_api_key_is_required_when_configured():
    assert check_api_key("secret", {"authorization": "Bearer secret"}) is True
    assert check_api_key("secret", {"authorization": "Bearer wrong"}) is False
    assert check_api_key("secret", {}) is False
    assert check_api_key("secret", {"authorization": "secret"}) is False