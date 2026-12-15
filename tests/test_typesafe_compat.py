"""TypeSafe-shaped requests parse into the options our model reads, and answers use their field names."""

import numpy as np
import pytest

from myjev import typesafe_compat as compat
from myjev.decision_api import RequestError


class FixedDecider:
    """Returns a fixed distribution, putting most mass on option index `best`."""

    def __init__(self, best=0):
        self.best = best
        self.seen = []

    def probabilities(self, state, instructions, options):
        self.seen.append((state, instructions, list(options)))
        probs = np.full(len(options), 0.1 / max(len(options) - 1, 1))
        probs[self.best] = 0.9
        return probs


def test_choice_criteria_with_null_and_structured_descriptions():
    q = compat.parse_question("tone", {"type": "choice", "instructions": "Tone?",
                                       "criteria": {"calm": None, "angry": {"what": "Shouting",
                                                                            "examples": ["NOW!"]}}})
    assert q.names == ("calm", "angry")
    assert q.texts == ("calm", "angry: what: Shouting; examples: NOW!")


def test_structured_instructions_keep_the_question_first():
    q = compat.parse_question("d", {"type": "choice",
                                    "instructions": {"question": "Which team?", "focus": "Primary ask"},
                                    "criteria": {"a": "x", "b": "y"}})
    assert q.instructions == "Which team? (focus: Primary ask)"


def test_score_levels_are_reported_by_index():
    q = compat.parse_question("sev", {"type": "score", "instructions": "How bad?",
                                      "criteria": ["minor", "major", "blocking"]})
    assert q.names == ("0", "1", "2")
    out = compat.answer(q, [0.1, 0.2, 0.7])
    assert out["type"] == "score" and out["score"] == pytest.approx(1.6)
    assert out["probabilities"] == {"0": 0.1, "1": 0.2, "2": 0.7}


def test_noul_criteria_reach_the_model_and_answer_is_p_true():
    q = compat.parse_question("n", {"type": "noul", "instructions": "Repeat contact?",
                                    "criteria": {"true": "Mentions a prior ticket", "false": "No sign"}})
    assert q.texts == ("Yes: Mentions a prior ticket", "No: No sign")
    assert compat.answer(q, [0.8, 0.2]) == {"type": "noul", "noul": 0.8}


def test_answer_body_uses_typesafe_field_names_and_json_state():
    decider = FixedDecider(best=1)
    body = {"state": {"ticket": "wrong size"},
            "questions": {"dept": {"type": "choice", "instructions": "Team?",
                                   "criteria": {"returns": "r", "billing": "b"}}}}
    result = compat.answer_body(decider, body)
    assert result["answers"]["dept"]["choice"] == "billing"
    assert '"ticket": "wrong size"' in decider.seen[0][0]


@pytest.mark.parametrize("spec", [
    {"type": "choice", "instructions": "x", "criteria": {"only": "one"}},
    {"type": "score", "instructions": "x", "criteria": ["one"]},
    {"type": "box", "instructions": "x"},
    {"type": "choice", "instructions": "", "criteria": {"a": 1, "b": 2}},
])
def test_malformed_questions_are_rejected(spec):
    with pytest.raises(RequestError):
        compat.parse_question("q", spec)
