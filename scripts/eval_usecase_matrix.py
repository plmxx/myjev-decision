"""Measure our decision model on the use cases TypeSafe documents, on this Mac.

Each entry maps a TypeSafe cookbook/pattern to the closest labelled set we already load in
`myjev.sources`, then scores three runners on the same items: the majority-class baseline, the
Qwen3.5-4B base model reading option letters, and the same base with our LoRA adapter merged.
TypeSafe's own published numbers are NOT reproduced here (their API needs a key); they are quoted
separately in the write-up as unverified vendor claims.

    .venv/bin/python scripts/eval_usecase_matrix.py --per-set 200 --out /tmp/usecase_matrix.json
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from myjev.decider import Decider
from myjev.sources import evaluation_sets

BASE_MODEL = "mlx-community/Qwen3.5-4B-8bit"
ADAPTER = "/tmp/myjev-mlx-adapter"
FLIP_SAMPLE = 60  # items answered twice, for the consistency cookbook analogue

USE_CASES = (
    {"key": "guardrails", "set": "safety_test", "primitive": "noul/choice",
     "typesafe": "cookbooks/llm_guardrails, cookbooks/twitch_chat_filter"},
    {"key": "intent_routing", "set": "banking77_test", "primitive": "choice",
     "typesafe": "cookbooks/function_calling, cookbooks/pydantic_ai_banking_assistant"},
    {"key": "deep_taxonomy", "set": "clinc150_test", "primitive": "choice",
     "typesafe": "cookbooks/hierarchical_classification, cookbooks/classification_using_confidence"},
    {"key": "citation_check", "set": "vitaminc_test", "primitive": "noul",
     "typesafe": "cookbooks/citation_check, cookbooks/verify_llm_outputs"},
    {"key": "entailment_screen", "set": "anli_r3_test", "primitive": "noul",
     "typesafe": "patterns/noul-screen, cookbooks/verify_llm_outputs"},
    {"key": "passage_relevance", "set": "wanli_test", "primitive": "score/choice",
     "typesafe": "cookbooks/classifying_rag_passages, cookbooks/rerank_typesafe"},
    {"key": "quality_score", "set": "prefer_test", "primitive": "score",
     "typesafe": "primitives/score, cookbooks/intelliprompter"},
    {"key": "chinese_nli", "set": "cmnli_val", "primitive": "noul",
     "typesafe": "(domestic wedge; no TypeSafe cookbook)"},
    {"key": "chinese_paraphrase", "set": "afqmc_val", "primitive": "choice",
     "typesafe": "(domestic wedge; no TypeSafe cookbook)"},
)
OUT_OF_SCOPE = (
    {"key": "vision_box", "typesafe": "cookbooks/reading_scanned_documents, feeder_watch, ocr_confidence",
     "reason": "Box primitive needs a vision encoder; our 4B is text-only"},
)


@dataclass(frozen=True)
class RunnerResult:
    accuracy: float
    p50_ms: float
    p95_ms: float
    flip_rate: float | None = None


@dataclass
class UseCaseResult:
    key: str
    set: str
    primitive: str
    typesafe: str
    items: int
    options: int
    majority: float
    runners: dict[str, RunnerResult] = field(default_factory=dict)


def target_index(example) -> int:
    return int(np.argmax(list(example.target)))


def majority_accuracy(examples) -> float:
    counts: dict[int, int] = {}
    for example in examples:
        counts[target_index(example)] = counts.get(target_index(example), 0) + 1
    return max(counts.values()) / len(examples)


def run(decider: Decider, examples, flip_sample: int) -> RunnerResult:
    latencies, hits = [], 0
    for example in examples:
        started = time.perf_counter()
        probs = decider.probabilities(example.state, example.question, list(example.options))
        latencies.append((time.perf_counter() - started) * 1000.0)
        hits += 1 if int(np.argmax(probs)) == target_index(example) else 0
    flips, checked = 0, min(flip_sample, len(examples))
    for example in examples[:checked]:
        first = int(np.argmax(decider.probabilities(example.state, example.question, list(example.options))))
        second = int(np.argmax(decider.probabilities(example.state, example.question, list(example.options))))
        flips += 1 if first != second else 0
    ordered = np.array(latencies)
    return RunnerResult(
        accuracy=hits / len(examples),
        p50_ms=float(np.percentile(ordered, 50)),
        p95_ms=float(np.percentile(ordered, 95)),
        flip_rate=flips / checked if checked else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-set", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    sets = evaluation_sets(args.per_set, args.seed)
    results = [
        UseCaseResult(
            key=case["key"], set=case["set"], primitive=case["primitive"], typesafe=case["typesafe"],
            items=len(sets[case["set"]]), options=len(sets[case["set"]][0].options),
            majority=majority_accuracy(sets[case["set"]]),
        )
        for case in USE_CASES
    ]
    # Loading the 4B dominates the runtime (~45 s per load on this Mac), so each runner is loaded
    # once and answers every use case before the next runner is loaded.
    for name, kwargs in (("base", {}), ("finetuned", {"adapter_path": ADAPTER})):
        decider = Decider(model_id=BASE_MODEL, **kwargs)
        for result in results:
            result.runners[name] = run(decider, sets[result.set], FLIP_SAMPLE)
            print(f"{name:10s} {result.key:20s} acc={result.runners[name].accuracy:.3f} "
                  f"p50={result.runners[name].p50_ms:.0f}ms", flush=True)
        del decider

    payload = {
        "base_model": BASE_MODEL,
        "adapter": ADAPTER,
        "out_of_scope": list(OUT_OF_SCOPE),
        "use_cases": [
            {**{k: v for k, v in asdict(r).items() if k != "runners"},
             "runners": {name: asdict(rr) for name, rr in r.runners.items()}}
            for r in results
        ],
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        print(f"wrote {args.out}")

    print("\n| use case | items | options | majority | base 4B | + LoRA | lift | p50 ms (LoRA) | flip |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        base, ft = r.runners["base"], r.runners["finetuned"]
        print(f"| {r.key} | {r.items} | {r.options} | {r.majority:.2f} | {base.accuracy:.3f} | "
              f"{ft.accuracy:.3f} | {ft.accuracy - base.accuracy:+.3f} | {ft.p50_ms:.0f} | "
              f"{ft.flip_rate:.2f} |")


if __name__ == "__main__":
    main()
