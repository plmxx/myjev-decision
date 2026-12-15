"""Accept TypeSafe System One requests and answer in TypeSafe's response shape.

Our native wire format names options with `options` (choice) or `levels` (score). TypeSafe's uses
`criteria`, in several forms, so a request written for their API can be sent to ours unchanged:

* choice: `criteria` is {option_name: description}; a description may be null (the name is then
  enough), a string, or a structured object such as {"what", "not_for", "examples"}.
* score:  `criteria` is a list of level descriptions, indexed 0..n-1.
* noul:   optional `criteria` = {"true": "...", "false": "..."}.
* `instructions` is a string or a structured object such as {"question", "focus", ...}.

Structured values are rendered to plain text the model can read; the option NAME stays what the
answer reports, exactly as TypeSafe does. Responses follow TypeSafe's field names
(choice/score/noul/probabilities/confidence/legend) so the two can be diffed field by field.
"""

import json
from dataclasses import dataclass

from myjev.decision_api import MAX_QUESTIONS, MAX_STATE_CHARS, RequestError
from myjev.prompt import MAX_OPTIONS

KINDS = ("choice", "score", "noul")


@dataclass(frozen=True)
class CompatQuestion:
    name: str
    kind: str
    instructions: str
    names: tuple[str, ...]  # what the answer reports: option keys, score indices "0".."n-1"
    texts: tuple[str, ...]  # what the model reads for each option


def render(value: object) -> str:
    """Plain text for a string or a structured TypeSafe value."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        parts = []
        for key, item in value.items():
            text = ", ".join(render(i) for i in item) if isinstance(item, list) else render(item)
            if text:
                parts.append(f"{key.replace('_', ' ')}: {text}")
        return "; ".join(parts)
    if isinstance(value, list):
        return ", ".join(render(i) for i in value)
    return json.dumps(value, ensure_ascii=False)


def _instructions(spec: dict, name: str) -> str:
    raw = spec.get("instructions")
    if isinstance(raw, dict):
        question = raw.get("question")
        rest = {k: v for k, v in raw.items() if k != "question"}
        text = (render(question) + (" (" + render(rest) + ")" if rest else "")).strip()
    else:
        text = render(raw).strip()
    if not text:
        raise RequestError(f"question {name!r}: instructions must be non-empty")
    return text


def _option_text(key: str, description: object) -> str:
    detail = render(description).strip()
    label = key.replace("_", " ")
    return f"{label}: {detail}" if detail else label


def parse_question(name: str, spec: object) -> CompatQuestion:
    if not isinstance(spec, dict):
        raise RequestError(f"question {name!r} must be an object")
    kind = spec.get("type")
    if kind not in KINDS:
        raise RequestError(f"question {name!r}: type must be one of {', '.join(KINDS)}")
    instructions = _instructions(spec, name)
    criteria = spec.get("criteria")
    if kind == "choice":
        if not isinstance(criteria, dict) or len(criteria) < 2:
            raise RequestError(f"question {name!r}: choice criteria must map at least 2 options")
        names = tuple(str(k) for k in criteria)
        texts = tuple(_option_text(k, v) for k, v in criteria.items())
    elif kind == "score":
        if not isinstance(criteria, list) or len(criteria) < 2:
            raise RequestError(f"question {name!r}: score criteria must list at least 2 levels")
        names = tuple(str(i) for i in range(len(criteria)))
        texts = tuple(render(level) for level in criteria)
    else:
        names = ("true", "false")
        if isinstance(criteria, dict):
            yes, no = render(criteria.get("true")), render(criteria.get("false"))
            texts = (f"Yes: {yes}" if yes else "Yes", f"No: {no}" if no else "No")
        else:
            texts = ("Yes", "No")
    if len(names) > MAX_OPTIONS:
        raise RequestError(f"question {name!r}: at most {MAX_OPTIONS} options")
    return CompatQuestion(name=name, kind=kind, instructions=instructions, names=names, texts=texts)


def parse(body: object) -> tuple[str, tuple[CompatQuestion, ...]]:
    if not isinstance(body, dict) or "state" not in body:
        raise RequestError("request body must be a JSON object with a state")
    state = body["state"]
    text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, indent=2)
    if len(text) > MAX_STATE_CHARS:
        raise RequestError(f"state is too long ({len(text)} chars, limit {MAX_STATE_CHARS})")
    questions = body.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise RequestError("questions must be a non-empty object")
    if len(questions) > MAX_QUESTIONS:
        raise RequestError(f"at most {MAX_QUESTIONS} questions per request")
    return text, tuple(parse_question(str(k), v) for k, v in questions.items())


def answer(question: CompatQuestion, probabilities) -> dict:
    probs = [float(p) for p in probabilities]
    best = max(range(len(probs)), key=lambda i: probs[i])
    by_name = {name: round(p, 4) for name, p in zip(question.names, probs)}
    if question.kind == "noul":
        return {"type": "noul", "noul": round(probs[0], 4)}
    if question.kind == "score":
        return {
            "type": "score",
            "score": round(sum(i * p for i, p in enumerate(probs)), 4),
            "confidence": round(probs[best], 4),
            "probabilities": by_name,
        }
    return {"type": "choice", "choice": question.names[best], "confidence": round(probs[best], 4),
            "probabilities": by_name}


def answer_body(decider, body: object) -> dict:
    state, questions = parse(body)
    return {
        "answers": {
            q.name: answer(q, decider.probabilities(state, q.instructions, list(q.texts)))
            for q in questions
        },
    }
