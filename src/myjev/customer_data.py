"""Load a customer's labelled decisions from JSONL and validate them."""

import json
import math
from pathlib import Path

from myjev.data import Example
from myjev.prompt import MAX_OPTIONS

KINDS = ("choice", "noul", "score")
SUM_TOLERANCE = 1e-4
DEFAULT_SOURCE = "customer"


class CustomerDataError(ValueError):
    """The customer file is malformed; the message names the line and the problem."""


def _parse_row(row: object, line: int) -> Example:
    where = f"line {line}"

    def fail(message: str) -> None:
        raise CustomerDataError(f"{where}: {message}")

    if not isinstance(row, dict):
        fail("row must be a JSON object")
    kind = row.get("kind")
    if kind not in KINDS:
        fail(f"kind must be one of {', '.join(KINDS)}")
    state, question = row.get("state"), row.get("question")
    if not isinstance(state, str) or not state.strip():
        fail("state must be a non-empty string")
    if not isinstance(question, str) or not question.strip():
        fail("question must be a non-empty string")
    options = row.get("options")
    if not isinstance(options, list) or not all(isinstance(o, str) and o.strip() for o in options):
        fail("options must be a list of non-empty strings")
    if not 2 <= len(options) <= MAX_OPTIONS:
        fail(f"options must have 2..{MAX_OPTIONS} entries")
    if len(set(options)) != len(options):
        fail("options must be unique")
    target = row.get("target")
    if not isinstance(target, list) or not all(isinstance(t, (int, float)) for t in target):
        fail("target must be a list of numbers")
    if len(target) != len(options):
        fail(f"target has {len(target)} values for {len(options)} options")
    if any(t < 0 for t in target):
        fail("target must not contain negative values")
    if not math.isclose(float(sum(target)), 1.0, abs_tol=SUM_TOLERANCE):
        fail(f"target must sum to 1, got {sum(target):.4f}")
    source = row.get("source")
    if not isinstance(source, str) or not source.strip():
        source = DEFAULT_SOURCE
    return Example(
        kind=kind,
        source=source.strip(),
        state=state.strip(),
        question=question.strip(),
        options=tuple(options),
        target=tuple(float(t) for t in target),
    )


def load_examples(path: str | Path) -> list[Example]:
    """Parse and validate a JSONL file; raises CustomerDataError with the offending line."""
    examples: list[Example] = []
    text = Path(path).read_text(encoding="utf-8")
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise CustomerDataError(f"line {line_no}: invalid JSON ({error.msg})") from error
        examples.append(_parse_row(row, line_no))
    if not examples:
        raise CustomerDataError("the file contains no rows")
    return examples