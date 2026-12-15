"""Score a local MLX decider on the held-out typed-decision sets."""

import argparse
import json
from dataclasses import asdict

import numpy as np

from myjev.data import Example
from myjev.decider import DEFAULT_MODEL, Decider
from myjev.metrics import Scores, expected_calibration_error, score
from myjev.sources import evaluation_sets

__all__ = ["Scores", "evaluate", "evaluate_with_predictions", "expected_calibration_error", "score"]


def evaluate_with_predictions(decider: Decider, examples: list[Example]) -> tuple[Scores, list[np.ndarray]]:
    predictions = [decider.probabilities(e.state, e.question, list(e.options)) for e in examples]
    return score(predictions, examples), predictions


def evaluate(decider: Decider, examples: list[Example]) -> Scores:
    return evaluate_with_predictions(decider, examples)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="base model to load")
    parser.add_argument("--adapter", default=None, help="LoRA adapter directory; omit for the base model")
    parser.add_argument("--temperature", type=float, default=None, help="override the adapter's fitted temperature")
    parser.add_argument("--raw", action="store_true", help="skip the chat template")
    parser.add_argument("--per-set", type=int, default=300)
    parser.add_argument("--sets", default=None, help="comma-separated subset of eval sets; default is all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="write results JSON here")
    parser.add_argument("--save-predictions", default=None, help="also dump per-item probabilities for paired tests")
    args = parser.parse_args()

    decider = Decider(
        model_id=args.model,
        adapter_path=args.adapter,
        temperature=args.temperature,
        use_chat_template=not args.raw,
    )
    sets = evaluation_sets(args.per_set, args.seed)
    if args.sets:
        wanted = [s.strip() for s in args.sets.split(",") if s.strip()]
        unknown = [s for s in wanted if s not in sets]
        if unknown:
            raise SystemExit(f"unknown eval set(s): {', '.join(unknown)}; available: {', '.join(sets)}")
        sets = {name: sets[name] for name in wanted}

    results, dumped = {}, {}
    for name, examples in sets.items():
        scores, predictions = evaluate_with_predictions(decider, examples)
        results[name] = asdict(scores)
        dumped[name] = [
            {"probabilities": [round(float(p), 6) for p in row], "target": list(example.target)}
            for row, example in zip(predictions, examples)
        ]

    report = {
        "model": args.model,
        "adapter": args.adapter,
        "temperature": decider.temperature,
        "use_chat_template": decider.use_chat_template,
        "per_set": args.per_set,
        "seed": args.seed,
        "results": results,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    if args.save_predictions:
        with open(args.save_predictions, "w", encoding="utf-8") as fh:
            json.dump({"model": args.model, "adapter": args.adapter, "sets": dumped}, fh)


if __name__ == "__main__":
    main()
