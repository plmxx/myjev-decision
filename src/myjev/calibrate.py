"""Fit a calibration temperature for an adapter on held-out calibration rows.

Logits are computed once; the temperature is chosen to minimize cross-entropy and saved
next to the adapter as calibration.json, where Decider picks it up automatically.
"""

import argparse
import json
import logging
from collections import defaultdict
from dataclasses import asdict

import numpy as np

from myjev.calibration import apply_temperature, fit_temperature, save_temperature
from myjev.decider import DEFAULT_MODEL, Decider
from myjev.metrics import score
from myjev.sources import calibration_set

logger = logging.getLogger("myjev.calibrate")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="adapter directory; calibration.json is written here")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="base model the adapter was trained on")
    parser.add_argument("--raw", action="store_true", help="skip the chat template")
    parser.add_argument("--per-source", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    examples = calibration_set(args.per_source, args.seed)
    decider = Decider(model_id=args.model, adapter_path=args.adapter, temperature=1.0, use_chat_template=not args.raw)
    logits = [decider.logits_for(e.state, e.question, list(e.options)) for e in examples]
    targets = [np.array(e.target) for e in examples]
    temperature = fit_temperature(logits, targets)

    by_family: dict[str, list[int]] = defaultdict(list)
    for index, example in enumerate(examples):
        family = example.source if example.source in {"banking77", "clinc_oos", "anli"} else "open_jev"
        by_family[family].append(index)
    per_family = {}
    for family, indices in sorted(by_family.items()):
        rows, row_targets = [logits[i] for i in indices], [targets[i] for i in indices]
        before = score([apply_temperature(r, 1.0) for r in rows], [examples[i] for i in indices])
        after = score([apply_temperature(r, temperature) for r in rows], [examples[i] for i in indices])
        per_family[family] = {
            "rows": len(indices),
            "own_best_temperature": round(fit_temperature(rows, row_targets), 3),
            "before": asdict(before),
            "after": asdict(after),
        }

    save_temperature(args.adapter, temperature, {"rows": len(examples), "seed": args.seed, "per_family": per_family})
    logger.info("temperature %.3f fitted on %d rows, saved to %s", temperature, len(examples), args.adapter)
    print(json.dumps({"temperature": temperature, "per_family": per_family}, indent=2))


if __name__ == "__main__":
    main()
