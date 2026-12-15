"""Compare our decision model against a baseline on a customer's own labelled data.

Produces a markdown report plus JSON: accuracy, calibrated ECE, cross-entropy, latency and a
paired McNemar test with bootstrap confidence intervals, split by the `source` field.

Usage:
  python -m myjev.report --data customer.jsonl \
    --local-backend mlx --local-adapter adapters/commercial_v1_mlx \
    --baseline bailian
"""

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

from myjev.customer_data import load_examples
from myjev.data import Example
from myjev.metrics import score
from myjev.significance import bootstrap_diff, mcnemar

OVERALL = "overall"
LOWERCASE_YES = "yes"


def align_answer(kind: str, options: tuple[str, ...] | list[str], answer: dict) -> np.ndarray:
    """Turn one API answer into a probability vector in the order of `options`."""
    options = list(options)
    probs = np.zeros(len(options), dtype=float)
    stated = answer.get("probabilities")
    if isinstance(stated, dict) and stated:
        if all(str(k).isdigit() for k in stated):
            # Bailian's score answers key probabilities by level index and add a `legend`.
            legend = answer.get("legend") or {}
            for key, value in stated.items():
                label = legend.get(str(key))
                index = options.index(label) if label in options else int(key)
                if 0 <= index < len(options):
                    probs[index] = float(value)
        else:
            for i, option in enumerate(options):
                probs[i] = float(stated.get(option, 0.0))
    elif kind == "noul" and "noul" in answer:
        p_yes = float(answer["noul"])
        yes_index = next((i for i, o in enumerate(options) if o.strip().lower() == LOWERCASE_YES), 0)
        for i in range(len(options)):
            probs[i] = p_yes if i == yes_index else (1.0 - p_yes) / max(1, len(options) - 1)
    else:
        chosen = answer.get("choice") or answer.get("level")
        if chosen is None:
            raise ValueError(f"answer has no probabilities and no choice/level: {answer!r}")
        probs[options.index(chosen)] = 1.0
    total = probs.sum()
    if total <= 0:
        raise ValueError(f"answer yields no probability mass for options {options}: {answer!r}")
    return probs / total


def evaluate_arm(decider, examples: list[Example]) -> list[np.ndarray]:
    return [np.asarray(decider.probabilities(e.state, e.question, list(e.options)), dtype=float) for e in examples]


def _rows(predictions: list[np.ndarray], examples: list[Example]) -> list[dict]:
    return [{"probabilities": p.tolist(), "target": list(e.target)} for p, e in zip(predictions, examples)]


def _group(examples: list[Example]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for i, example in enumerate(examples):
        groups.setdefault(example.source, []).append(i)
    groups[OVERALL] = list(range(len(examples)))
    return groups


def run_report(examples: list[Example], arms: dict[str, list[np.ndarray]]) -> dict:
    """Score every arm, then compare the first two arm by arm, per source."""
    if not arms:
        raise ValueError("at least one arm is required")
    names = list(arms)
    for name in names:
        if len(arms[name]) != len(examples):
            raise ValueError(f"arm {name!r} has {len(arms[name])} predictions for {len(examples)} rows")
    groups = _group(examples)
    report: dict = {
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "rows": len(examples),
        "sources": {name: len(idx) for name, idx in groups.items() if name != OVERALL},
        "arms": {},
        "by_source": {},
        "verdict": [],
    }
    for name in names:
        rows = _rows(arms[name], examples)
        report["arms"][name] = score(arms[name], examples).__dict__
        report["by_source"][name] = {
            source: score([arms[name][i] for i in idx], [examples[i] for i in idx]).__dict__
            for source, idx in groups.items()
        }
    if len(names) >= 2:
        a, b = names[0], names[1]
        for source, idx in groups.items():
            correct_a = np.array([np.argmax(arms[a][i]) == np.argmax(examples[i].target) for i in idx])
            correct_b = np.array([np.argmax(arms[b][i]) == np.argmax(examples[i].target) for i in idx])
            _, p_value = mcnemar(correct_a, correct_b)
            diff = bootstrap_diff([_rows(arms[a], examples)[i] for i in idx], [_rows(arms[b], examples)[i] for i in idx])
            delta = diff["accuracy_diff"]
            significant = p_value < 0.05 and (diff["accuracy_ci95"][0] > 0 or diff["accuracy_ci95"][1] < 0)
            winner = "tie" if not significant else (b if delta > 0 else a)
            report["verdict"].append(
                {
                    "source": source,
                    "n": len(idx),
                    "winner": winner,
                    "accuracy_a": float(correct_a.mean()),
                    "accuracy_b": float(correct_b.mean()),
                    "diff_b_minus_a": round(float(delta), 4),
                    "ci95": [round(float(x), 4) for x in diff["accuracy_ci95"]],
                    "p_value": round(float(p_value), 6),
                    "significant": bool(significant),
                }
            )
    return report


def render_markdown(report: dict, lang: str = "zh") -> str:
    names = list(report["arms"])
    a, b = (names + [None, None])[:2]
    zh = lang == "zh"
    lines: list[str] = []
    title = "决策模型对比评测报告" if zh else "Decision model comparison report"
    lines += [f"# {title}", "", f"- {'生成时间' if zh else 'Generated'}: {report['generated_at']}",
              f"- {'样本数' if zh else 'Rows'}: {report['rows']}", ""]
    if zh:
        lines += ["## 总体指标", "", f"| 模型 | 准确率 | 校准误差 ECE | 交叉熵 | 样本数 |", "|---|---|---|---|---|"]
    else:
        lines += ["## Overall", "", f"| arm | accuracy | ECE | cross-entropy | rows |", "|---|---|---|---|---|"]
    for name in names:
        m = report["arms"][name]
        lines.append(f"| {name} | {m['accuracy']:.3f} | {m['expected_calibration_error']:.3f} | {m['cross_entropy']:.3f} | {m['count']} |")
    lines.append("")

    if report.get("by_source"):
        head = "## 分场景" if zh else "## By source"
        cols = "| 场景 | 模型 | 准确率 | ECE |" if zh else "| source | arm | accuracy | ECE |"
        lines += [head, "", cols, "|---|---|---|---|"]
        for source in report["by_source"][names[0]]:
            for name in names:
                m = report["by_source"][name][source]
                lines.append(f"| {source} | {name} | {m['accuracy']:.3f} | {m['expected_calibration_error']:.3f} |")
        lines.append("")

    if report["verdict"] and a and b:
        head = f"## 对比结论（{a} vs {b}）" if zh else f"## Comparison ({a} vs {b})"
        cols = "| 场景 | n | 结果 | 差值 [95% CI] | McNemar p |" if zh else "| source | n | winner | diff [95% CI] | McNemar p |"
        lines += [head, "", cols, "|---|---|---|---|---|"]
        for v in report["verdict"]:
            if v["winner"] == "tie":
                result = "无显著差异" if zh else "no significant difference"
            else:
                result = f"**{v['winner']} 胜**" if zh else f"**{v['winner']} wins**"
            ci = f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
            lines.append(f"| {v['source']} | {v['n']} | {result} | {v['diff_b_minus_a']:+.3f} {ci} | {v['p_value']:.4f} |")
        lines.append("")

    if zh:
        lines += [
            "## 说明与边界", "",
            "- 准确率＝模型最高概率选项也属于标注中概率最高的选项；ECE 为温度校准后的期望校准误差，越低越好。",
            "- 差值方向为「第二个模型 − 第一个模型」；95% 置信区间由 bootstrap 得到，McNemar 检验基于逐题配对。",
            f"- 结论仅代表这 {report['rows']} 条样本。样本少于 300 条时，一个百分点的差异通常不显著，请以置信区间为准。",
            "- 未覆盖的场景（超长文本、超过 26 个选项、合同条款等）不在本次结论范围内。",
            "- 不同模型的提示词格式、温度与后处理可能不同，这里只比较最终概率分布。",
        ]
    else:
        lines += [
            "## Scope and caveats", "",
            "- Accuracy: the highest-probability option is also a highest-probability target option. ECE is measured after temperature calibration; lower is better.",
            "- The difference is (second arm − first arm); the 95% CI comes from a bootstrap, and McNemar uses paired per-row outcomes.",
            f"- These conclusions cover only the {report['rows']} rows evaluated. Below ~300 rows a one-point gap is usually not significant; read the interval.",
            "- Long text, more than 26 options and contract clauses are outside this sample's scope.",
            "- Arms may use different prompt formats and temperatures; only the final probability distributions are compared.",
        ]
    return "\n".join(lines) + "\n"


def _build_decider(args, which: str):
    backend = getattr(args, f"{which}_backend")
    model = getattr(args, f"{which}_model")
    adapter = getattr(args, f"{which}_adapter") or None
    if backend == "mlx":
        from myjev.decider import Decider

        return Decider(model_id=model, adapter_path=adapter)
    from myjev.torch_decider import TorchConfig, TorchDecider

    return TorchDecider(TorchConfig(model=model, adapter=adapter, device=args.device))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="customer JSONL (kind/state/question/options/target)")
    parser.add_argument("--out", default="reports/latest", help="directory for report.md and report.json")
    parser.add_argument("--lang", choices=["zh", "en"], default="zh")
    parser.add_argument("--local-backend", choices=["mlx", "torch"], default="torch")
    parser.add_argument("--local-model", default="Qwen/Qwen3.5-4B-Base")
    parser.add_argument("--local-adapter", default=None)
    parser.add_argument("--device", default=None, help="torch device, e.g. cuda or cpu")
    parser.add_argument("--baseline", choices=["bailian", "local", "none"], default="bailian")
    parser.add_argument("--baseline-model", default="Qwen/Qwen3.5-4B-Base")
    parser.add_argument("--baseline-adapter", default=None)
    parser.add_argument("--baseline-backend", choices=["mlx", "torch"], default="torch")
    parser.add_argument("--bailian-model", default="decision-model")
    parser.add_argument("--bailian-base", default="https://dashscope.aliyuncs.com")
    parser.add_argument("--bailian-key-env", default="DASHSCOPE_API_KEY")
    args = parser.parse_args()

    examples = load_examples(args.data)
    arms: dict[str, list[np.ndarray]] = {}
    arms["local"] = evaluate_arm(_build_decider(args, "local"), examples)

    if args.baseline == "local":
        arms["baseline"] = evaluate_arm(_build_decider(args, "baseline"), examples)
    elif args.baseline == "bailian":
        import os

        from myjev.bailian import BailianClient

        key = os.environ.get(args.bailian_key_env, "")
        if not key:
            raise SystemExit(f"set {args.bailian_key_env} to call the Bailian baseline, or pass --baseline none")
        client = BailianClient(api_key=key, model=args.bailian_model, base_url=args.bailian_base)
        arms["bailian"] = [client.probabilities(e) for e in examples]

    report = run_report(examples, arms)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text(render_markdown(report, args.lang), encoding="utf-8")
    print(render_markdown(report, args.lang))
    print(f"written to {out}/report.md and {out}/report.json")


if __name__ == "__main__":
    main()