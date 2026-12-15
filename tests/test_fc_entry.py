"""Tests for the Alibaba Cloud FC handler envelope. The model is stubbed."""

import json

import numpy as np
import pytest

from myjev import fc_entry


class StubDecider:
    temperature = 1.5
    name = "stub-model"

    def probabilities(self, state, instructions, options):
        weights = np.arange(len(options), 0, -1, dtype=float)
        return weights / weights.sum()


@pytest.fixture(autouse=True)
def stub(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setattr(fc_entry, "_decider", StubDecider())
    yield
    fc_entry._decider = None


def event(path="/v1/systemone", method="POST", body=None, headers=None, base64=False):
    payload = {"state": "text", "questions": {"q": {"type": "noul", "instructions": "Is it?"}}}
    return {
        "requestContext": {"httpMethod": method, "path": path, "headers": headers or {}},
        "body": body if body is not None else json.dumps(payload),
        "isBase64Encoded": base64,
    }


TICKET = {
    "requestContext": {"httpMethod": "POST", "path": "/v1/systemone", "headers": {}},
    "body": json.dumps({
        "state": "订单 9932 的耳机三天了还没发货，物流一直不更新，能帮我看看吗？",
        "questions": {"team": {"type": "choice", "instructions": "这个工单应该交给哪个团队？",
                               "options": ["账单", "技术支持", "账户安全", "物流"]}},
    }),
    "isBase64Encoded": False,
}


def test_handler_serves_the_template_ticket_row():
    result = fc_entry.handler(TICKET)
    assert result["statusCode"] == 200
    assert json.loads(result["body"])["answers"]["team"]["choice"] == "账单"  # stub prefers the first option


def test_handler_answers_a_decision():
    result = fc_entry.handler(event())
    assert result["statusCode"] == 200
    assert json.loads(result["body"])["answers"]["q"]["noul"] > 0.5


def test_healthz_reports_the_loaded_model():
    result = fc_entry.handler(event(path="/healthz", method="GET", body=""))
    assert result["statusCode"] == 200
    assert json.loads(result["body"]) == {"ok": True, "model": "stub-model", "loaded": True}


def test_unknown_path_and_get_are_404():
    assert fc_entry.handler(event(path="/other"))["statusCode"] == 404
    assert fc_entry.handler(event(method="GET"))["statusCode"] == 404


def test_invalid_json_is_a_400():
    assert fc_entry.handler(event(body="{bad"))["statusCode"] == 400


def test_base64_body_is_decoded():
    import base64

    raw = base64.b64encode(event()["body"].encode()).decode()
    assert fc_entry.handler(event(body=raw, base64=True))["statusCode"] == 200


def test_api_key_is_enforced(monkeypatch):
    monkeypatch.setenv("API_KEY", "s3cret")
    assert fc_entry.handler(event())["statusCode"] == 401
    ok = fc_entry.handler(event(headers={"authorization": "Bearer s3cret"}))
    assert ok["statusCode"] == 200


def test_handler_accepts_a_json_string_event():
    result = fc_entry.handler(json.dumps(event()))
    assert result["statusCode"] == 200


def test_model_failure_is_a_500(monkeypatch):
    class Broken(StubDecider):
        def probabilities(self, *args):
            raise RuntimeError("boom")

    monkeypatch.setattr(fc_entry, "_decider", Broken())
    assert fc_entry.handler(event())["statusCode"] == 500