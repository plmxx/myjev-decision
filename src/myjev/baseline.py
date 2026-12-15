"""Zero-shot baseline: how well does the untrained decider pick the right intent?"""

import argparse
import json
import random
import time
from dataclasses import dataclass

import numpy as np
from datasets import load_dataset

from myjev.decider import Decider

OPTIONS_PER_QUESTION = 8
INSTRUCTIONS = "Which intent best describes the customer's message?"


@dataclass(frozen=True)
class Result:
    accuracy: float
    expected_calibration_error: float
    median_latency_ms: float
    count: int


def humanize(label: str) -> str:
    return label.replace("_", " ").rstrip("?")


def sample_options(correct: str, all_labels: list[str], rng: random.Random) -> list[str]:
    distractors = rng.sample([label for label in all_labels if label != correct], OPTIONS_PER_QUESTION - 1)
    options = [correct, *distractors]
    rng.shuffle(options)
    return options


def expected_calibration_error(confidences: list[float], correct: list[bool], bins: int = 10) -> float:
    conf = np.array(confidences)
    hit = np.array(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (conf > low) & (conf <= high)
        if in_bin.any():
            error += in_bin.mean() * abs(hit[in_bin].mean() - conf[in_bin].mean())
    return float(error)


def run(limit: int, seed: int, use_chat_template: bool) -> Result:
    dataset = load_dataset("PolyAI/banking77", split="test").shuffle(seed=seed).select(range(limit))
    names = [humanize(n) for n in dataset.features["label"].names]
    decider = Decider(use_chat_template=use_chat_template)
    rng = random.Random(seed)
    confidences, correct, latencies = [], [], []
    for row in dataset:
        answer = names[row["label"]]
        options = sample_options(answer, names, rng)
        start = time.perf_counter()
        decision = decider.choice(row["text"], INSTRUCTIONS, options)
        latencies.append((time.perf_counter() - start) * 1000)
        confidences.append(decision.probabilities[decision.choice])
        correct.append(decision.choice == answer)
    return Result(
        accuracy=float(np.mean(correct)),
        expected_calibration_error=expected_calibration_error(confidences, correct),
        median_latency_ms=float(np.median(latencies)),
        count=limit,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--raw", action="store_true", help="skip the chat template")
    args = parser.parse_args()
    result = run(args.limit, args.seed, use_chat_template=not args.raw)
    print(json.dumps({"chat_template": not args.raw, **result.__dict__}, indent=2))


if __name__ == "__main__":
    main()
