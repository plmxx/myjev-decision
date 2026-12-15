"""Send every saved TypeSafe case to Jev (live) and to our local server, and list the differences.

    set -a; . ./.env.typesafe; set +a
    /tmp/tsvenv/bin/python -I scripts/compare_typesafe_cases.py data/typesafe_cases/cases \
        --local http://127.0.0.1:8765 --out data/typesafe_cases/comparison.json

Jev answers are cached next to the cases (`jev_answers.json`) so a rerun does not spend the key's
quota again. The API key is read from TYPESAFE_API_KEY and never written anywhere.

A difference is reported per question when:
* choice / score: the picked option differs, or
* noul: the two sides fall on different sides of 0.5, or
* any kind: the top probability differs by more than PROB_GAP (same pick, different certainty).
"""

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

from typesafe_sdk import TypeSafeClient

JEV_MODEL = "jev-1.14.0"
PROB_GAP = 0.25
COMPAT_PATH = "/v1/typesafe/systemone"


def call_local(base: str, request: dict) -> tuple[dict, float]:
    data = json.dumps(request, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(base + COMPAT_PATH, data=data,
                                 headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:  # noqa: S310 (local URL from CLI)
        body = json.loads(resp.read())
    return body, (time.perf_counter() - started) * 1000


def call_jev(client: TypeSafeClient, request: dict) -> tuple[dict, float]:
    started = time.perf_counter()
    resp = client.system_one(state=request["state"], questions=request["questions"], model=JEV_MODEL)
    return resp.model_dump(mode="json", exclude_none=True), (time.perf_counter() - started) * 1000


def pick(answer: dict) -> tuple[str, float]:
    """Comparable (decision, certainty) for one answer of either side."""
    kind = answer.get("type")
    if kind == "noul":
        p = float(answer["noul"])
        return ("yes" if p >= 0.5 else "no"), max(p, 1 - p)
    probs = answer.get("probabilities") or {}
    if kind == "score":
        best = max(probs, key=probs.get) if probs else str(round(answer.get("score", 0)))
        return best, float(probs.get(best, 0.0))
    return str(answer.get("choice")), float(probs.get(answer.get("choice"), 0.0))


def diff_case(case: dict, jev: dict, ours: dict) -> list[dict]:
    rows = []
    for name, question in case["request"]["questions"].items():
        a, b = jev["answers"].get(name), ours["answers"].get(name)
        if a is None or b is None:
            rows.append({"question": name, "kind": question.get("type"), "status": "missing"})
            continue
        (jp, jc), (op, oc) = pick(a), pick(b)
        if question.get("type") == "noul":
            jev_value, our_value = a["noul"], b["noul"]
        elif question.get("type") == "score":
            jev_value, our_value = a.get("score"), b.get("score")
        else:
            jev_value, our_value = jp, op
        status = "agree"
        if jp != op:
            status = "different decision"
        elif abs(jc - oc) > PROB_GAP:
            status = "same decision, different certainty"
        rows.append({"question": name, "kind": question.get("type"), "status": status,
                     "jev": jev_value, "jev_pick": jp, "jev_certainty": round(jc, 2),
                     "ours": our_value, "our_pick": op, "our_certainty": round(oc, 2)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--local", default="http://127.0.0.1:8765")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cache_path = args.cases.parent / "jev_answers.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    client = TypeSafeClient(api_key=os.environ["TYPESAFE_API_KEY"], timeout=120.0)

    results = []
    for path in sorted(args.cases.glob("*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        if case["id"] in cache:
            jev, jev_ms = cache[case["id"]]["response"], cache[case["id"]]["ms"]
        else:
            try:
                jev, jev_ms = call_jev(client, case["request"])
            except Exception as exc:  # report and move on; one bad case must not stop the run
                print(f"jev failed on {case['id']}: {type(exc).__name__}: {exc}")
                continue
            cache[case["id"]] = {"response": jev, "ms": round(jev_ms)}
            cache_path.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
        try:
            ours, our_ms = call_local(args.local, case["request"])
        except Exception as exc:
            print(f"local failed on {case['id']}: {type(exc).__name__}: {exc}")
            continue
        rows = diff_case(case, jev, ours)
        results.append({"id": case["id"], "source_url": case["source_url"], "jev_ms": round(jev_ms),
                        "our_ms": round(our_ms), "questions": rows})
        flagged = sum(1 for r in rows if r["status"] != "agree")
        print(f"{case['id']:58s} {len(rows):2d} q  {flagged} diff  jev {jev_ms:5.0f}ms  ours {our_ms:6.0f}ms",
              flush=True)

    args.out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    total = sum(len(r["questions"]) for r in results)
    by = {}
    for r in results:
        for q in r["questions"]:
            by[q["status"]] = by.get(q["status"], 0) + 1
    print(f"\n{len(results)} cases, {total} questions: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))


if __name__ == "__main__":
    main()
