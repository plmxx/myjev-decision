"""Minimal client for Alibaba Cloud Bailian's decision-model (TypeSafe System One protocol).

POST {base}/compatible-mode/v1/systemone with the same request shape our own service accepts.
Requires DASHSCOPE_API_KEY. Model ids: decision-model, decision-model-preview.
"""

import os

import httpx
import numpy as np

from myjev.data import Example
from myjev.report import align_answer

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com"
DEFAULT_MODEL = "decision-model"
ROUTE = "/compatible-mode/v1/systemone"


class BailianError(RuntimeError):
    pass


class BailianClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self._api_key = api_key or os.environ.get("DASHSCOPE_API_KEY", "")
        if not self._api_key:
            raise BailianError("DASHSCOPE_API_KEY is not set")
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def payload(self, example: Example) -> dict:
        """Bailian takes `criteria`: choice = {option: description}, score = ordered levels,
        noul = optional {"true": ..., "false": ...}."""
        question: dict = {"type": example.kind}
        if example.question:
            question["instructions"] = example.question
        if example.kind == "choice":
            question["criteria"] = {option: option for option in example.options}
        elif example.kind == "score":
            question["criteria"] = list(example.options)
        return {"model": self._model, "state": example.state, "questions": {"q": question}}

    def probabilities(self, example: Example) -> np.ndarray:
        response = self._client.post(
            f"{self._base_url}{ROUTE}",
            json=self.payload(example),
            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
        )
        if response.status_code != 200:
            raise BailianError(f"bailian returned {response.status_code}: {response.text[:300]}")
        try:
            answer = response.json()["answers"]["q"]
        except (KeyError, ValueError) as error:
            raise BailianError(f"unexpected response shape: {response.text[:300]}") from error
        return align_answer(example.kind, example.options, answer)

    def close(self) -> None:
        self._client.close()