import numpy as np
import pytest

from myjev.server import RequestError, answer_request, parse_request


class FakeDecider:
    """Prefers the first option; records what it was asked."""

    temperature = 2.0

    def __init__(self):
        self.calls = []

    def probabilities(self, state: str, instructions: str, options: list[str]) -> np.ndarray:
        self.calls.append((state, instructions, tuple(options)))
        weights = np.arange(len(options), 0, -1, dtype=float)
        return weights / weights.sum()


def test_parse_accepts_all_three_question_types():
    request = parse_request(
        {
            "state": "text",
            "questions": {
                "team": {"type": "choice", "instructions": "Which team?", "options": ["billing", "tech"]},
                "refund": {"type": "noul", "instructions": "Refund request?"},
                "anger": {"type": "score", "instructions": "How angry?", "levels": ["calm", "upset", "furious"]},
            },
        }
    )
    assert [q.kind for q in request.questions] == ["choice", "noul", "score"]


def test_structured_state_is_serialized_to_json_text():
    request = parse_request({"state": {"amount": 12}, "questions": {"q": {"type": "noul", "instructions": "?"}}})
    assert request.state == '{"amount": 12}'


@pytest.mark.parametrize(
    "body, message",
    [
        ([], "object"),
        ({"questions": {"q": {"type": "noul", "instructions": "?"}}}, "state"),
        ({"state": "s"}, "questions"),
        ({"state": "s", "questions": {}}, "questions"),
        ({"state": "s", "questions": {"q": {"type": "guess", "instructions": "?"}}}, "type"),
        ({"state": "s", "questions": {"q": {"type": "noul"}}}, "instructions"),
        ({"state": "s", "questions": {"q": {"type": "choice", "instructions": "?", "options": ["a"]}}}, "options"),
        ({"state": "s", "questions": {"q": {"type": "choice", "instructions": "?", "options": ["a", 3]}}}, "options"),
        ({"state": "s", "questions": {"q": {"type": "score", "instructions": "?"}}}, "levels"),
    ],
)
def test_parse_rejects_invalid_requests(body, message):
    with pytest.raises(RequestError, match=message):
        parse_request(body)


def test_parse_rejects_more_options_than_letters():
    options = [f"o{i}" for i in range(27)]
    with pytest.raises(RequestError, match="at most"):
        parse_request({"state": "s", "questions": {"q": {"type": "choice", "instructions": "?", "options": options}}})


def test_parse_rejects_oversized_state():
    with pytest.raises(RequestError, match="too long"):
        parse_request({"state": "x" * 200_001, "questions": {"q": {"type": "noul", "instructions": "?"}}})


def test_answers_choice_with_probabilities_and_confidence():
    request = parse_request(
        {"state": "s", "questions": {"team": {"type": "choice", "instructions": "?", "options": ["a", "b", "c"]}}}
    )
    answer = answer_request(FakeDecider(), request)["answers"]["team"]
    assert answer["choice"] == "a"
    assert set(answer["probabilities"]) == {"a", "b", "c"}
    assert answer["confidence"] == pytest.approx(answer["probabilities"]["a"])


def test_noul_returns_probability_of_yes():
    request = parse_request({"state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}})
    decider = FakeDecider()
    answer = answer_request(decider, request)["answers"]["q"]
    assert answer["noul"] == pytest.approx(2 / 3)
    assert decider.calls[0][2] == ("Yes", "No")


def test_score_is_the_expected_level_index():
    request = parse_request(
        {"state": "s", "questions": {"q": {"type": "score", "instructions": "?", "levels": ["low", "mid", "high"]}}}
    )
    answer = answer_request(FakeDecider(), request)["answers"]["q"]
    assert answer["score"] == pytest.approx((0 * 3 + 1 * 2 + 2 * 1) / 6)
    assert answer["level"] == "low"


def test_response_reports_model_temperature_and_latency():
    request = parse_request({"state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}})
    response = answer_request(FakeDecider(), request)
    assert response["temperature"] == 2.0
    assert response["latency_ms"] >= 0
