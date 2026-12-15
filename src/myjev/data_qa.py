"""Pre-flight check for customer data: schema plus label plausibility heuristics.

Usage: python -m myjev.data_qa --data customer.jsonl --out reports/data_qa.md

The heuristics are deliberately conservative; a flag means "a human should look", not
"this row is wrong". Nothing here trains or calls a model.
"""

import argparse
import re
from collections import Counter
from pathlib import Path

from myjev.customer_data import load_examples
from myjev.data import Example

ORDINAL = re.compile(r"第\s*[一二三四五六七八九十0-9]+\s*[个家]|^选择?第")
ATTRIBUTES = {
    "温度": ("热", "冰", "去冰", "常温"),
    "杯型": ("超大杯", "大杯", "中杯", "小杯"),
    "浓度": ("加浓",),
}
MIN_OVERLAP = 2


def _shares(option: str, state: str, size: int = MIN_OVERLAP) -> bool:
    return any(option[i : i + size] in state for i in range(max(0, len(option) - size + 1)))


def flags_for(example: Example, seen: Counter) -> list[str]:
    flags: list[str] = []
    target_top = max(range(len(example.target)), key=lambda i: example.target[i])
    answer = example.options[target_top]
    state = example.state
    if answer == example.options[0]:
        flags.append("answer_is_first")
    if ORDINAL.search(state):
        flags.append("ordinal_utterance")
    for option in example.options:
        if option != answer and len(option) >= 3 and option in state:
            flags.append("named_option_mismatch")
            break
    for words in ATTRIBUTES.values():
        said = [w for w in words if w in state]
        if not said:
            continue
        if not any(w in answer for w in said) and any(any(w in o for w in said) for o in example.options if o != answer):
            flags.append("attribute_conflict")
            break
    if not _shares(answer, state):
        flags.append("no_overlap")
    key = (example.state, example.options)
    if seen[key]:
        flags.append("duplicate")
    seen[key] += 1
    return flags


def audit(examples: list[Example]) -> dict:
    seen: Counter = Counter()
    rows = [{"index": i + 1, "state": e.state, "answer": e.options[max(range(len(e.target)), key=lambda i: e.target[i])],
             "options": len(e.options), "flags": flags_for(e, seen)} for i, e in enumerate(examples)]
    counts = Counter(flag for row in rows for flag in row["flags"])
    clean = sum(1 for row in rows if not row["flags"])
    return {"rows": len(rows), "clean": clean, "flagged": len(rows) - clean, "counts": dict(counts), "details": rows}


def render(audit_result: dict, lang: str = "zh") -> str:
    zh = lang == "zh"
    lines = ["# 数据自检 / Data QA", ""]
    lines.append(f"- {'总行数' if zh else 'Rows'}: {audit_result['rows']}")
    lines.append(f"- {'无标记' if zh else 'Clean'}: {audit_result['clean']}")
    lines.append(f"- {'有标记' if zh else 'Flagged'}: {audit_result['flagged']}")
    lines.append("")
    labels = {
        "answer_is_first": ("答案是第一个选项", "answer is the first option"),
        "ordinal_utterance": ("序数说法，缺上一轮列表", "ordinal utterance, missing prior list"),
        "named_option_mismatch": ("用户点名了某选项但答案不是它", "user names an option that is not the answer"),
        "attribute_conflict": ("属性冲突（热/冰、杯型、浓度）", "attribute conflict (hot/ice, size, strength)"),
        "no_overlap": ("答案与用户说法无任何两字重叠", "answer shares no 2-char string with the utterance"),
        "duplicate": ("重复行", "duplicate row"),
    }
    if audit_result["counts"]:
        lines += ["## 标记统计 / Flag counts", "", "| 标记 | 数量 |", "|---|---|"]
        for flag, count in sorted(audit_result["counts"].items(), key=lambda kv: -kv[1]):
            lines.append(f"| {labels.get(flag, (flag, flag))[0 if zh else 1]} | {count} |")
        lines.append("")
    flagged = [r for r in audit_result["details"] if r["flags"]]
    if flagged:
        title = "## 需要人工看的行" if zh else "## Rows to review"
        lines += [title, "", "| # | 用户说法 | 标注答案 | 标记 |" if zh else "| # | utterance | answer | flags |", "|---|---|---|---|"]
        for row in flagged:
            state = row["state"].replace("|", "/")[:40]
            answer = row["answer"].replace("|", "/")[:24]
            marks = ", ".join(labels.get(f, (f, f))[0 if zh else 1] for f in row["flags"])
            lines.append(f"| {row['index']} | {state} | {answer} | {marks} |")
    else:
        lines.append("没有需要人工看的行。" if zh else "Nothing needs review.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="reports/data_qa.md")
    parser.add_argument("--lang", choices=["zh", "en"], default="zh")
    args = parser.parse_args()
    result = audit(load_examples(args.data))
    text = render(result, args.lang)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"written to {out}")


if __name__ == "__main__":
    main()