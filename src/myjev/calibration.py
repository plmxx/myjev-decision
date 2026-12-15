"""Temperature scaling: one scalar T so that softmax(logits / T) matches observed outcomes."""

import json
import math
from pathlib import Path

import numpy as np

from myjev.readout import probabilities_from_logits

CALIBRATION_FILE = "calibration.json"
LOG_T_RANGE = (math.log(0.05), math.log(20.0))
GOLDEN = (math.sqrt(5) - 1) / 2
SEARCH_ITERATIONS = 80
PROBABILITY_FLOOR = 1e-12


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    return probabilities_from_logits(logits, temperature)


def _mean_cross_entropy(logits: list[np.ndarray], targets: list[np.ndarray], temperature: float) -> float:
    total = 0.0
    for row, target in zip(logits, targets):
        probs = apply_temperature(row, temperature)
        total -= float(np.sum(target * np.log(np.maximum(probs, PROBABILITY_FLOOR))))
    return total / len(logits)


def fit_temperature(logits: list[np.ndarray], targets: list[np.ndarray]) -> float:
    """Minimize held-out cross-entropy over T with a golden-section search on log T.

    The loss is convex in 1/T for softmax models, so a 1-D search finds the optimum.
    """
    if not logits:
        raise ValueError("need at least one calibration row")
    for row, target in zip(logits, targets, strict=True):
        if len(row) != len(target):
            raise ValueError(f"row has {len(row)} logits but {len(target)} target options")

    def loss(log_t: float) -> float:
        return _mean_cross_entropy(logits, targets, math.exp(log_t))

    low, high = LOG_T_RANGE
    a, b = high - GOLDEN * (high - low), low + GOLDEN * (high - low)
    loss_a, loss_b = loss(a), loss(b)
    for _ in range(SEARCH_ITERATIONS):
        if loss_a < loss_b:
            high, b, loss_b = b, a, loss_a
            a = high - GOLDEN * (high - low)
            loss_a = loss(a)
        else:
            low, a, loss_a = a, b, loss_b
            b = low + GOLDEN * (high - low)
            loss_b = loss(b)
    return math.exp((low + high) / 2)


def save_temperature(adapter_dir: Path, temperature: float, details: dict) -> None:
    payload = {"temperature": temperature, **details}
    (Path(adapter_dir) / CALIBRATION_FILE).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_temperature(adapter_dir: str | Path | None) -> float | None:
    """Return the stored temperature, or None when the adapter has not been calibrated."""
    if adapter_dir is None:
        return None
    path = Path(adapter_dir) / CALIBRATION_FILE
    if not path.exists():
        return None
    temperature = json.loads(path.read_text(encoding="utf-8")).get("temperature")
    if not isinstance(temperature, (int, float)) or temperature <= 0:
        raise ValueError(f"invalid temperature in {path}: {temperature!r}")
    return float(temperature)
