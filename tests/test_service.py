"""Tests for the FastAPI service. A stub decider is injected, so no model or GPU is needed."""

import json

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from myjev.service import create_app  # noqa: E402


class StubDecider:
    temperature = 1.5

    def __init__(self):
        self.name = "stub-model"

    def probabilities(self, state, instructions, options):
        weights = np.arange(len(options), 0, -1, dtype=float)
        return weights / weights.sum()


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    return TestClient(create_app(StubDecider()))


def post(client, payload):
    return client.post("/v1/systemone", content=json.dumps(payload))


def body(**overrides):
    payload = {"state": "text", "questions": {"q": {"type": "noul", "instructions": "Is it?"}}}
    payload.update(overrides)
    return payload


def test_healthz_reports_the_model(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"ok": True, "model": "stub-model", "loaded": True}


def test_decision_returns_answers_and_temperature(client):
    response = post(client, body(questions={"q": {"type": "choice", "instructions": "?", "options": ["a", "b"]}}))
    assert response.status_code == 200
    payload = response.json()
    assert payload["answers"]["q"]["choice"] == "a"
    assert payload["temperature"] == 1.5


def test_invalid_json_is_a_400(client):
    response = client.post("/v1/systemone", content=b"{not json")
    assert response.status_code == 400


def test_oversized_body_is_rejected(client):
    response = client.post("/v1/systemone", content=b"x" * 1_000_001)
    assert response.status_code == 413


def test_invalid_question_is_a_400_with_a_message(client):
    response = post(client, body(questions={"q": {"type": "choice", "instructions": "?", "options": ["only"]}}))
    assert response.status_code == 400
    assert "options" in response.json()["error"]


def test_unknown_path_is_404(client):
    assert client.get("/nope").status_code == 404


def test_api_key_is_enforced_when_configured(monkeypatch):
    monkeypatch.setenv("API_KEY", "s3cret")
    client = TestClient(create_app(StubDecider()))
    assert post(client, body()).status_code == 401
    ok = client.post("/v1/systemone", content=json.dumps(body()), headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200
    assert client.get("/healthz").status_code == 200  # health stays open for probes


TICKET = {
    "state": "订单 9932 的耳机三天了还没发货，物流一直不更新，能帮我看看吗？",
    "questions": {
        "team": {"type": "choice", "instructions": "这个工单应该交给哪个团队？",
                 "options": ["账单", "技术支持", "账户安全", "物流"]}
    },
}


class TicketDecider(StubDecider):
    """Returns the template row's expected answer: 物流."""

    def probabilities(self, state, instructions, options):
        probs = np.zeros(len(options))
        probs[options.index("物流")] = 0.97
        probs[(options.index("物流") + 1) % len(options)] = 0.03
        return probs


def test_template_ticket_row_is_served():
    app = create_app(TicketDecider())
    response = TestClient(app).post("/v1/systemone", content=json.dumps(TICKET))
    assert response.status_code == 200
    answer = response.json()["answers"]["team"]
    assert answer["choice"] == "物流"
    assert answer["confidence"] == pytest.approx(0.97)


def test_model_failure_is_a_500(client):
    class Broken(StubDecider):
        def probabilities(self, *args):
            raise RuntimeError("boom")

    app = create_app(Broken())
    app.state.decider = Broken()
    response = TestClient(app, raise_server_exceptions=False).post("/v1/systemone", content=json.dumps(body()))
    assert response.status_code == 500

def test_mlx_backend_runs_on_the_event_loop_thread(monkeypatch):
    """MLX streams are thread-local, so with MYJEV_BACKEND=mlx the model must not be offloaded."""
    monkeypatch.setenv("MYJEV_BACKEND", "mlx")
    app = create_app(StubDecider())
    assert app.state.offload is False

    async def explode(*args, **kwargs):
        raise AssertionError("to_thread must not be used for MLX")

    monkeypatch.setattr("myjev.service.asyncio.to_thread", explode)
    response = TestClient(app).post("/v1/systemone", content=json.dumps(body()))
    assert response.status_code == 200


def test_torch_backend_offloads_to_a_worker_thread(monkeypatch):
    monkeypatch.setenv("MYJEV_BACKEND", "torch")
    assert create_app(StubDecider()).state.offload is True
