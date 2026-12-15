"""Paired significance tests between two evaluated arms that share the same test rows.

Both arms must come from `evaluate.py --save-predictions` with the same seed, so each
row of a set is the same question in both files.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

BOOTSTRAP_SAMPLES = 2000
EPS = 1e-9


def is_correct(probabilities: list[float], target: list[float]) -> bool:
    """A hit when the top option is also a top option of the (possibly soft) target."""
    probs = np.asarray(probabilities)
    tgt = np.asarray(target)
    best = int(np.argmax(probs))
    return bool(tgt[best] >= tgt.max() - EPS)


def correctness(rows: list[dict]) -> np.ndarray:
    return np.array([is_correct(r["probabilities"], r["target"]) for r in rows], dtype=bool)


def confidences(rows: list[dict]) -> np.ndarray:
    return np.array([max(r["probabilities"]) for r in rows])


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> tuple[float, float]:
    """Test whether two paired classifiers differ; returns (chi2, p_value)."""
    if len(correct_a) != len(correct_b):
        raise ValueError(f"arms disagree on row count: {len(correct_a)} vs {len(correct_b)}")
    b_only = int(np.sum(correct_b & ~correct_a))
    c_only = int(np.sum(correct_a & ~correct_b))
    if b_only + c_only == 0:
        return 0.0, 1.0
    chi2 = (abs(b_only - c_only) - 1) ** 2 / (b_only + c_only)
    p = math.erfc(math.sqrt(chi2 / 2))
    return float(chi2), float(min(p, 1.0))


def _ece(conf: np.ndarray, hit: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (conf > low) & (conf <= high)
        if in_bin.any():
            error += in_bin.mean() * abs(hit[in_bin].mean() - conf[in_bin].mean())
    return float(error)


def bootstrap_diff(
    rows_a: list[dict], rows_b: list[dict], samples: int = BOOTSTRAP_SAMPLES, seed: int = 0
) -> dict:
    """Bootstrap CIs for accuracy and ECE differences (B minus A) over paired rows."""
    rng = np.random.default_rng(seed)
    conf_a, conf_b = confidences(rows_a), confidences(rows_b)
    hit_a, hit_b = correctness(rows_a), correctness(rows_b)
    n = len(rows_a)
    acc_diffs, ece_diffs = [], []
    for _ in range(samples):
        idx = rng.integers(0, n, n)
        acc_diffs.append(hit_b[idx].mean() - hit_a[idx].mean())
        ece_diffs.append(_ece(conf_b[idx], hit_b[idx]) - _ece(conf_a[idx], hit_a[idx]))
    acc_diffs, ece_diffs = np.array(acc_diffs), np.array(ece_diffs)
    return {
        "accuracy_diff": float(hit_b.mean() - hit_a.mean()),
        "accuracy_ci95": [float(np.percentile(acc_diffs, 2.5)), float(np.percentile(acc_diffs, 97.5))],
        "ece_diff": float(_ece(conf_b, hit_b) - _ece(conf_a, hit_a)),
        "ece_ci95": [float(np.percentile(ece_diffs, 2.5)), float(np.percentile(ece_diffs, 97.5))],
    }


def load_arm(paths: list[str]) -> dict[str, list[dict]]:
    """Merge several prediction files into one arm, keyed by eval set name."""
    merged: dict[str, list[dict]] = {}
    for path in paths:
        sets = json.loads(Path(path).read_text(encoding="utf-8"))["sets"]
        merged.update(sets)
    return merged


def compare(arm_a: dict, arm_b: dict) -> dict:
    report = {}
    for name in sorted(set(arm_a) & set(arm_b)):
        rows_a, rows_b = arm_a[name], arm_b[name]
        if len(rows_a) != len(rows_b):
            raise ValueError(f"set {name}: {len(rows_a)} vs {len(rows_b)} rows; seeds must match")
        chi2, p = mcnemar(correctness(rows_a), correctness(rows_b))
        report[name] = {
            "rows": len(rows_a),
            "accuracy_a": float(correctness(rows_a).mean()),
            "accuracy_b": float(correctness(rows_b).mean()),
            "mcnemar_chi2": round(chi2, 3),
            "mcnemar_p": round(p, 5),
            **{k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v]) for k, v in bootstrap_diff(rows_a, rows_b).items()},
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", action="append", required=True, help="prediction file(s) for arm A")
    parser.add_argument("--b", action="append", required=True, help="prediction file(s) for arm B")
    parser.add_argument("--label-a", default="A")
    parser.add_argument("--label-b", default="B")
    args = parser.parse_args()
    report = compare(load_arm(args.a), load_arm(args.b))
    print(json.dumps({"arm_a": args.label_a, "arm_b": args.label_b, "sets": report}, indent=2))


if __name__ == "__main__":
    main()
