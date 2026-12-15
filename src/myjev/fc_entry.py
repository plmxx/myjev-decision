"""Alibaba Cloud Function Compute (FC) custom-container entrypoint.

FC sends each HTTP request as a JSON envelope on stdin and expects the response JSON on stdout:

    {"version": "v1", "requestContext": {"httpMethod": "POST", "path": "/v1/systemone", "headers": {...}},
     "body": "<raw request body>"}

Set API_KEY, MODEL and ADAPTER in the function's environment variables. Everything is imported at
module scope so the model is loaded once per container instance, not on every invocation.
"""

import json
import logging
import os
import sys

from myjev.decision_api import RequestError, answer_request, check_api_key, parse_request

logger = logging.getLogger("myjev.fc")

MAX_BODY_BYTES = 1_000_000
ENDPOINT = "/v1/systemone"
_decider = None


def decider():
    """Load the model on first use and reuse it for every later invocation."""
    global _decider
    if _decider is None:
        from myjev.torch_decider import TorchConfig, TorchDecider

        _decider = TorchDecider(
            TorchConfig(
                model=os.environ.get("MODEL", "Qwen/Qwen3.5-4B-Base"),
                adapter=os.environ.get("ADAPTER") or None,
                temperature=float(os.environ["TEMPERATURE"]) if os.environ.get("TEMPERATURE") else None,
                device=os.environ.get("DEVICE"),
                dtype=os.environ.get("DTYPE"),
            )
        )
        logger.info("decider ready: %s", _decider.name)
    return _decider


def _response(status: int, payload: dict) -> dict:
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json; charset=utf-8"},
        "body": json.dumps(payload, ensure_ascii=False),
    }


def handle(event: dict) -> dict:
    context = event.get("requestContext") or {}
    method = (context.get("httpMethod") or "").upper()
    path = context.get("path") or "/"
    headers = context.get("headers") or {}
    if path == "/healthz":
        model = getattr(_decider, "name", "")
        return _response(200, {"ok": True, "model": model, "loaded": _decider is not None})
    if path != ENDPOINT or method != "POST":
        return _response(404, {"error": "not found"})
    if not check_api_key(os.environ.get("API_KEY") or None, headers):
        return _response(401, {"error": "unauthorized"})
    body = event.get("body") or ""
    if event.get("isBase64Encoded"):
        import base64

        body = base64.b64decode(body).decode("utf-8")
    if not body or len(body) > MAX_BODY_BYTES:
        return _response(413 if body else 400, {"error": f"body must be 1..{MAX_BODY_BYTES} bytes"})
    try:
        request = parse_request(json.loads(body))
    except json.JSONDecodeError:
        return _response(400, {"error": "body is not valid JSON"})
    except RequestError as error:
        return _response(400, {"error": str(error)})
    try:
        model = decider()
        return _response(200, answer_request(model, request, model.name))
    except Exception:
        logger.exception("decision failed")
        return _response(500, {"error": "internal error while running the model"})


def handler(event, context=None):
    """FC Python handler; the name is fixed by the function's handler configuration."""
    try:
        return handle(event if isinstance(event, dict) else json.loads(event))
    except Exception:
        logger.exception("unhandled error")
        return _response(500, {"error": "internal error"})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    print(json.dumps(handler(json.load(sys.stdin)), ensure_ascii=False))