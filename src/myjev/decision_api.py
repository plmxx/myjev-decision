"""Backend-neutral HTTP contract shared by the local, container and cloudless entrypoints.

Request:  {"state": str | object, "questions": {name: {"type": "choice" | "noul" | "score", ...}}}
Response: {"answers": {name: {...}}, "model": str, "temperature": float, "latency_ms": float}

The caller passes the HTTP headers as a plain dict, so this module works behind the standard
library, FastAPI or a cloud function runtime without importing any of them.
"""

import json
import time
from dataclasses import dataclass

from myjev.prompt import MAX_OPTIONS

MAX_STATE_CHARS = 200_000
MAX_QUESTIONS = 64
KINDS = ("choice", "noul", "score")
NOUL_OPTIONS = ("Yes", "No")
AUTH_HEADER = "authorization"
AUTH_SCHEME = "Bearer"


class RequestError(ValueError):
    """The request is malformed; the message is safe to return to the caller."""


class AuthError(PermissionError):
    """The request failed authentication."""


@dataclass(frozen=True)
class Question:
    name: str
    kind: str
    instructions: str
    options: tuple[str, ...]


@dataclass(frozen=True)
class Request:
    state: str
    questions: tuple[Question, ...]


def _text_list(value: object, field: str, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise RequestError(f"question {name!r}: {field} must be a list of non-empty strings")
    if len(value) < 2:
        raise RequestError(f"question {name!r}: {field} needs at least 2 entries")
    if len(value) > MAX_OPTIONS:
        raise RequestError(f"question {name!r}: {field} can have at most {MAX_OPTIONS} entries")
    return tuple(value)


def _question(name: str, spec: object) -> Question:
    if not isinstance(spec, dict):
        raise RequestError(f"question {name!r} must be an object")
    kind = spec.get("type")
    if kind not in KINDS:
        raise RequestError(f"question {name!r}: type must be one of {', '.join(KINDS)}")
    instructions = spec.get("instructions")
    if not isinstance(instructions, str) or not instructions.strip():
        raise RequestError(f"question {name!r}: instructions must be a non-empty string")
    if kind == "choice":
        options = _text_list(spec.get("options"), "options", name)
    elif kind == "score":
        options = _text_list(spec.get("levels"), "levels", name)
    else:
        options = NOUL_OPTIONS
    return Question(name=name, kind=kind, instructions=instructions, options=options)


def parse_request(body: object) -> Request:
    if not isinstance(body, dict):
        raise RequestError("request body must be a JSON object")
    if "state" not in body:
        raise RequestError("missing field: state")
    state = body["state"]
    text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    if len(text) > MAX_STATE_CHARS:
        raise RequestError(f"state is too long ({len(text)} chars, limit {MAX_STATE_CHARS})")
    questions = body.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise RequestError("questions must be a non-empty object of name -> question")
    if len(questions) > MAX_QUESTIONS:
        raise RequestError(f"at most {MAX_QUESTIONS} questions per request")
    return Request(state=text, questions=tuple(_question(str(k), v) for k, v in questions.items()))


def check_api_key(expected: str | None, headers: dict) -> bool:
    """Constant-time-ish check of `Authorization: Bearer <key>`; no key configured means open."""
    if not expected:
        return True
    supplied = {k.lower(): v for k, v in headers.items()}.get(AUTH_HEADER, "")
    prefix = AUTH_SCHEME + " "
    if not supplied.startswith(prefix):
        return False
    token = supplied[len(prefix) :]
    if len(token) != len(expected):
        return False
    diff = 0
    for a, b in zip(token, expected):
        diff |= ord(a) ^ ord(b)
    return diff == 0


def _answer(question: Question, probabilities) -> dict:
    probs = list(probabilities)
    by_option = {option: round(float(p), 6) for option, p in zip(question.options, probs)}
    best = max(range(len(probs)), key=lambda i: probs[i])
    if question.kind == "noul":
        return {"noul": round(float(probs[0]), 6)}
    if question.kind == "score":
        expected = sum(i * p for i, p in enumerate(probs))
        return {
            "score": round(float(expected), 6),
            "level": question.options[best],
            "probabilities": by_option,
            "confidence": round(float(probs[best]), 6),
        }
    return {"choice": question.options[best], "probabilities": by_option, "confidence": round(float(probs[best]), 6)}


def answer_request(decider, request: Request, model_name: str = "") -> dict:
    start = time.perf_counter()
    answers = {
        q.name: _answer(q, decider.probabilities(request.state, q.instructions, list(q.options)))
        for q in request.questions
    }
    return {
        "answers": answers,
        "model": model_name,
        "temperature": decider.temperature,
        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
    }