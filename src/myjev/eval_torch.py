"""Evaluate a saved PEFT adapter on the 12 evaluation sets without retraining.

Uses the same `evaluate()` and `evaluation_sets()` as `train_torch`, so the output
`eval.json` is directly comparable with the one written at the end of training.

    python -m myjev.eval_torch --model Qwen/Qwen3.5-9B-Base --adapter adapters/base9b_wanli
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from myjev.sources import evaluation_sets
from myjev.train_torch import predict, score

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--per-set", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="defaults to <adapter>/eval.json")
    parser.add_argument("--save-predictions", type=Path, default=None, help="per-item probabilities for significance.py")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, str(args.adapter)).eval()

    sets = evaluation_sets(args.per_set, args.seed)
    results, dumped = {}, {}
    for name, examples in sets.items():
        predictions, kept = predict(model, tokenizer, examples, device)
        results[name] = asdict(score(predictions, kept))
        dumped[name] = [
            {"probabilities": [round(float(p), 6) for p in row], "target": list(example.target)}
            for row, example in zip(predictions, kept)
        ]
        logger.info("%s: %s", name, json.dumps(results[name]))

    report = {"model": args.model, "adapter": str(args.adapter), "per_set": args.per_set,
              "seed": args.seed, "results": results}
    out = args.out or args.adapter / "eval.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("wrote %s", out)
    if args.save_predictions:
        # Same shape as evaluate.py --save-predictions, so significance.py reads it directly.
        payload = {"model": args.model, "adapter": str(args.adapter), "sets": dumped}
        args.save_predictions.write_text(json.dumps(payload), encoding="utf-8")
        logger.info("wrote %s", args.save_predictions)


if __name__ == "__main__":
    main()
