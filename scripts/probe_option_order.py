"""Probe the option-order bias TypeSafe admits to ("Jev leans toward the option that comes first").

For each use case we answer every item twice with the fine-tuned model: once with the option order
as stored, once reversed. Reports accuracy under each order and how often the picked option (mapped
back to the original ordering) disagrees between the two orders. A decision model sold on
calibration should be order-invariant; this quantifies whether ours is.

    .venv/bin/python scripts/probe_option_order.py --per-set 80
"""

import argparse

import numpy as np

from myjev.decider import Decider
from myjev.sources import evaluation_sets

BASE_MODEL = "mlx-community/Qwen3.5-4B-8bit"
ADAPTER = "/tmp/myjev-mlx-adapter"
PROBED = ("guardrails", "safety_test"), ("intent_routing", "banking77_test"), ("citation_check", "vitaminc_test")


def argmax_under(decider, example, order) -> int:
    """Index, in the ORIGINAL option ordering, of the model's pick under `order`."""
    options = [example.options[i] for i in order]
    probs = decider.probabilities(example.state, example.question, options)
    return order[int(np.argmax(probs))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-set", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sets = evaluation_sets(args.per_set, args.seed)
    decider = Decider(model_id=BASE_MODEL, adapter_path=ADAPTER)
    print("| use case | items | acc original | acc reversed | pick disagreement |")
    print("|---|---|---|---|---|")
    for key, set_name in PROBED:
        examples = sets[set_name]
        forward_hits = reversed_hits = disagree = 0
        for example in examples:
            n = len(example.options)
            target = int(np.argmax(list(example.target)))
            original = argmax_under(decider, example, list(range(n)))
            reversed_pick = argmax_under(decider, example, list(range(n - 1, -1, -1)))
            forward_hits += 1 if original == target else 0
            reversed_hits += 1 if reversed_pick == target else 0
            disagree += 1 if original != reversed_pick else 0
        count = len(examples)
        print(f"| {key} | {count} | {forward_hits / count:.3f} | {reversed_hits / count:.3f} | "
              f"{disagree / count:.3f} |", flush=True)


if __name__ == "__main__":
    main()
