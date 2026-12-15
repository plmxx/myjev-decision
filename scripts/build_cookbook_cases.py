"""Turn two self-contained TypeSafe cookbooks into case files, request for request.

twitch_chat_filter and llm_guardrails define their questions as module constants and their inputs as
small in-repo lists/text files, so the exact request each cookbook sends can be rebuilt from the
source without running the notebook or calling any API. The question objects are converted with the
SDK's own `model_dump(mode="json", exclude_none=True)`, the same call the cookbooks use.

    /tmp/tsvenv/bin/python -I scripts/build_cookbook_cases.py \
        data/typesafe_cases/cookbook_cache data/typesafe_cases/cases

The cookbook modules are parsed with `ast` and only their constant definitions are executed, so no
download, cache read or API request happens here.
"""

import argparse
import ast
import json
from pathlib import Path

from typesafe_sdk import Choice, Noul, NoulCriteria, Score

SOURCE = "https://docs.typesafe.ai/cookbooks/"
SDK_NAMES = {"Choice": Choice, "Noul": Noul, "NoulCriteria": NoulCriteria, "Score": Score}


def load_constants(script: Path, names: set[str]) -> dict:
    """Execute only the top-level assignments and defs that build `names`, in source order."""
    tree = ast.parse(script.read_text(encoding="utf-8"))
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in {"noul"}:
            keep.append(node)
        elif isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & names:
                keep.append(node)
    namespace = dict(SDK_NAMES)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(script), "exec"), namespace)  # noqa: S102
    return namespace


def dump(questions: dict) -> dict:
    return {key: q.model_dump(mode="json", exclude_none=True) for key, q in questions.items()}


def load_messages(path: Path) -> dict[str, str]:
    """llm_guardrails' prompts.txt / replies.txt: blocks of 'id: name' + text, split by '====='."""
    messages = {}
    for block in path.read_text(encoding="utf-8").split("====="):
        lines = block.strip().splitlines()
        if lines and lines[0].startswith("id:"):
            messages[lines[0][3:].strip()] = "\n".join(lines[1:]).strip()
    return messages


def write(out: Path, case_id: str, cookbook: str, state, questions: dict) -> None:
    case = {"id": case_id, "source_url": SOURCE + cookbook,
            "request": {"state": state, "questions": questions}, "typesafe_response": None}
    (out / f"{case_id}.json").write_text(json.dumps(case, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")


def twitch(root: Path, out: Path) -> int:
    ns = load_constants(root / "twitch_chat_filter.py", {"CHAT", "STREAM", "QUESTIONS"})
    questions = dump(ns["QUESTIONS"])
    for n, (user, text) in enumerate(ns["CHAT"], start=1):
        state = {"stream": ns["STREAM"], "message": {"user": user, "text": text}}
        write(out, f"cookbook_twitch_chat_filter__{n:02d}", "twitch_chat_filter", state, questions)
    return len(ns["CHAT"])


def guardrails(root: Path, out: Path) -> int:
    ns = load_constants(root / "llm_guardrails.py", {"SEVERITY", "INPUT_BATTERY", "OUTPUT_BATTERY"})
    count = 0
    for side, battery, source in (("input", "INPUT_BATTERY", "prompts.txt"),
                                  ("output", "OUTPUT_BATTERY", "replies.txt")):
        questions = dump(ns[battery])
        for name, text in load_messages(root / source).items():
            write(out, f"cookbook_llm_guardrails__{side}_{name}", "llm_guardrails", text, questions)
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("twitch_chat_filter:", twitch(args.cache_dir / "twitch_chat_filter", args.out_dir))
    print("llm_guardrails:", guardrails(args.cache_dir / "llm_guardrails", args.out_dir))


if __name__ == "__main__":
    main()
