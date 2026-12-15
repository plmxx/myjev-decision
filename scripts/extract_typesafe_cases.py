"""Extract the request examples embedded in TypeSafe's documentation pages into one file per case.

TypeSafe's docs (Mintlify) render each runnable example from an MDX component prop shaped like
``example:{state:`...`,questions:{...}}``: a JavaScript object literal with backtick strings and bare
keys. This script finds every such literal in the saved HTML pages, converts it to JSON, and pairs
it with the Jev response the page prints right after it (the next JSON code block that contains
``"answers"``), when there is one.

    python3 scripts/extract_typesafe_cases.py data/typesafe_cases/raw data/typesafe_cases/cases

The raw/ folder is a crawl cache and is not committed; fetch the pages first.

Output: one ``<page>__<n>.json`` per example with keys ``id``, ``source_url``, ``request`` (state,
questions) and ``typesafe_response`` (the documented Jev answer, or null). Standard library only.
"""

import argparse
import html as html_lib
import json
import re
import sys
from pathlib import Path

DOCS_BASE = "https://docs.typesafe.ai/"
EXAMPLE_MARKER = re.compile(r"\bexample:\{")
BARE_KEY = re.compile(r"(?<=[{,])\s*([A-Za-z_$][\w$]*)\s*:")


def unescape_page(text: str) -> str:
    """The MDX bundle sits inside a JSON string, so its own quotes arrive escaped once more."""
    return text.replace('\\"', '"')


def read_balanced(text: str, start: int) -> str:
    """Return the object literal starting at text[start] == '{', honouring backtick/quote strings."""
    depth, i, quote = 0, start, None
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "`\"'":
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
        i += 1
    raise ValueError("unbalanced object literal")


ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "`": "`", '"': '"', "'": "'", "\\": "\\", "$": "$", "/": "/"}


def js_literal_to_json(literal: str) -> object:
    """Convert a JS object literal (backtick strings, bare keys) produced by the MDX compiler to JSON."""
    out, i = [], 0
    while i < len(literal):
        ch = literal[i]
        if ch in "`\"'":
            quote, j, buf = ch, i + 1, []
            while literal[j] != quote:
                if literal[j] == "\\":
                    nxt = literal[j + 1]
                    if nxt == "u":
                        buf.append(chr(int(literal[j + 2:j + 6], 16)))
                        j += 6
                        continue
                    buf.append(ESCAPES.get(nxt, nxt))
                    j += 2
                    continue
                buf.append(literal[j])
                j += 1
            out.append(json.dumps("".join(buf), ensure_ascii=False))
            i = j + 1
            continue
        out.append(ch)
        i += 1
    joined = "".join(out)
    # Quote bare keys only outside strings: strings are already JSON-encoded, so split on them.
    parts = re.split(r'("(?:[^"\\]|\\.)*")', joined)
    for k in range(0, len(parts), 2):
        parts[k] = BARE_KEY.sub(lambda m: f'"{m.group(1)}":', parts[k])
        parts[k] = re.sub(r"\bnull\b", "null", parts[k])
        parts[k] = re.sub(r"!0\b", "true", parts[k])
        parts[k] = re.sub(r"!1\b", "false", parts[k])
    return json.loads("".join(parts))


def rendered_response_blocks(text: str) -> list[dict]:
    """Every server-rendered code block (Shiki <pre>) that parses as a Jev response with answers.

    Requests live in the page's JS bundle and responses in its static HTML, so offsets cannot pair
    them; `extract_page` pairs them by the set of question ids instead.
    """
    found = []
    for match in re.finditer(r"<pre[^>]*>(.*?)</pre>", text, flags=re.S):
        block = html_lib.unescape(re.sub(r"<[^>]+>", "", match.group(1))).strip()
        if '"answers"' not in block:
            continue
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("answers"), dict):
            found.append(parsed)
    return found


def page_url(stem: str) -> str:
    """Saved files flatten the first path separator to '_' (cookbooks_citation_check)."""
    section, sep, rest = stem.partition("_")
    if sep and section in {"primitives", "cookbooks", "patterns", "concepts", "demos", "introduction"}:
        return DOCS_BASE + section + "/" + rest
    return DOCS_BASE + stem


def extract_page(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    text = unescape_page(raw)
    page = path.stem
    responses = rendered_response_blocks(raw)
    claimed: set[int] = set()
    cases = []
    for n, marker in enumerate(EXAMPLE_MARKER.finditer(text), start=1):
        brace = marker.end() - 1
        try:
            literal = read_balanced(text, brace)
            example = js_literal_to_json(literal)
        except (ValueError, json.JSONDecodeError) as exc:
            print(f"skip {page} #{n}: {exc}", file=sys.stderr)
            continue
        questions = example.get("questions") or {}
        if not questions:
            continue
        response = None
        for index, candidate in enumerate(responses):
            if index not in claimed and set(candidate["answers"]) == set(questions):
                response, _ = candidate, claimed.add(index)
                break
        cases.append({
            "id": f"{page}__{n}",
            "source_url": page_url(page),
            "request": {"state": example.get("state"), "questions": questions},
            "typesafe_response": response,
        })
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    total = with_response = 0
    seen: set[str] = set()
    for path in sorted(args.raw_dir.glob("*.html")):
        for case in extract_page(path):
            key = json.dumps(case["request"], sort_keys=True, ensure_ascii=False)
            if key in seen:  # the same example is often repeated across overview pages
                continue
            seen.add(key)
            (args.out_dir / f"{case['id']}.json").write_text(
                json.dumps(case, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            total += 1
            with_response += 1 if case["typesafe_response"] else 0
    print(f"wrote {total} cases ({with_response} with a documented Jev response) to {args.out_dir}")


if __name__ == "__main__":
    main()
