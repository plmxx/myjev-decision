"""A local HTTP endpoint shaped like Jev's System One API: POST /v1/systemone.

Request:  {"state": str | object, "questions": {name: {"type": "choice" | "noul" | "score", ...}}}
Response: {"answers": {name: {...}}, "model": ..., "temperature": ..., "latency_ms": ...}

Standard library only. It binds to 127.0.0.1 by default and has no authentication,
so do not expose it on a public interface.
"""

import argparse
import json
import logging
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

from myjev import decision_api, typesafe_compat
from myjev.prompt import MAX_OPTIONS

logger = logging.getLogger("myjev.server")

ENDPOINT = "/v1/systemone"
# Accepts TypeSafe's own request shape (`criteria`, structured instructions) unchanged.
COMPAT_ENDPOINT = "/v1/typesafe/systemone"
HEALTH = "/healthz"
MAX_BODY_BYTES = 1_000_000
MAX_STATE_CHARS = 200_000
MAX_QUESTIONS = 64
KINDS = ("choice", "noul", "score")
NOUL_OPTIONS = ("Yes", "No")


class RequestError(ValueError):
    """The request is malformed; the message is safe to return to the caller."""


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


def _answer(question: Question, probs: np.ndarray) -> dict:
    by_option = {option: round(float(p), 6) for option, p in zip(question.options, probs)}
    best = int(np.argmax(probs))
    if question.kind == "noul":
        return {"noul": round(float(probs[0]), 6)}
    if question.kind == "score":
        expected = float(np.dot(np.arange(len(probs)), probs))
        return {
            "score": round(expected, 6),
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


def make_handler(decider, model_name: str):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == HEALTH:
                self._send(200, {"ok": True, "model": model_name, "temperature": decider.temperature})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path not in (ENDPOINT, COMPAT_ENDPOINT):
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send(400, {"error": "invalid Content-Length"})
                return
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send(413 if length > MAX_BODY_BYTES else 400, {"error": f"body must be 1..{MAX_BODY_BYTES} bytes"})
                return
            try:
                body = json.loads(self.rfile.read(length))
            except json.JSONDecodeError:
                self._send(400, {"error": "body is not valid JSON"})
                return
            if self.path == COMPAT_ENDPOINT:
                self._answer_compat(body)
                return
            try:
                request = parse_request(body)
            except RequestError as error:
                self._send(400, {"error": str(error)})
                return
            try:
                self._send(200, answer_request(decider, request, model_name))
            except Exception:
                logger.exception("decision failed")
                self._send(500, {"error": "internal error while running the model"})

        def _answer_compat(self, body: object) -> None:
            """TypeSafe-shaped request in, TypeSafe-shaped answers out (see myjev.typesafe_compat)."""
            start = time.perf_counter()
            try:
                payload = typesafe_compat.answer_body(decider, body)
            except (RequestError, decision_api.RequestError) as error:
                self._send(400, {"error": str(error)})
                return
            except Exception:
                logger.exception("compat decision failed")
                self._send(500, {"error": "internal error while running the model"})
                return
            payload["model"] = model_name
            payload["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
            self._send(200, payload)

        def log_message(self, format: str, *args) -> None:
            logger.info("%s %s", self.address_string(), format % args)

    return Handler


def main() -> None:
    from myjev.decider import DEFAULT_MODEL, Decider

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default="adapters/cloud1_mlx", help="'' serves the base model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    decider = Decider(model_id=args.model, adapter_path=args.adapter or None)
    name = f"{args.model}+{args.adapter}" if args.adapter else args.model
    # Single-threaded on purpose: MLX streams belong to the thread that loaded the model,
    # so every request must run on this (main) thread.
    server = HTTPServer((args.host, args.port), make_handler(decider, name))
    logger.info("serving %s on http://%s:%d%s (temperature %.3f)", name, args.host, args.port, ENDPOINT, decider.temperature)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("shutting down")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
