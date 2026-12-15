"""Backend-neutral scores: accuracy, calibration and fit to soft targets."""

from dataclasses import dataclass

import numpy as np

from myjev.data import Example

PROBABILITY_FLOOR = 1e-9
CALIBRATION_BINS = 10


@dataclass(frozen=True)
class Scores:
    accuracy: float
    expected_calibration_error: float
    cross_entropy: float
    count: int


def expected_calibration_error(confidences: np.ndarray, correct: np.ndarray, bins: int = CALIBRATION_BINS) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidences > low) & (confidences <= high)
        if in_bin.any():
            error += in_bin.mean() * abs(correct[in_bin].mean() - confidences[in_bin].mean())
    return float(error)


def score(predictions: list[np.ndarray], examples: list[Example]) -> Scores:
    """Accuracy counts a hit when the top option is a top option of the target."""
    confidences, correct, losses = [], [], []
    for probs, example in zip(predictions, examples):
        target = np.array(example.target)
        best = int(np.argmax(probs))
        confidences.append(probs[best])
        correct.append(target[best] >= target.max() - 1e-9)
        losses.append(-float(np.sum(target * np.log(np.maximum(probs, PROBABILITY_FLOOR)))))
    return Scores(
        accuracy=float(np.mean(correct)),
        expected_calibration_error=expected_calibration_error(np.array(confidences), np.array(correct, dtype=float)),
        cross_entropy=float(np.mean(losses)),
        count=len(examples),
    )
