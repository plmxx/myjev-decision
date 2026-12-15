"""Build multiple-choice prompts whose answer is a single option letter."""

from string import ascii_uppercase

MAX_OPTIONS = len(ascii_uppercase)
ANSWER_CUE = "Answer:"


def option_labels(count: int) -> tuple[str, ...]:
    """Return the letters used to label `count` options (A, B, C, ...)."""
    if count < 1:
        raise ValueError("a question needs at least one option")
    if count > MAX_OPTIONS:
        raise ValueError(f"a question can have at most {MAX_OPTIONS} options, got {count}")
    return tuple(ascii_uppercase[:count])


def build_choice_prompt(state: str, instructions: str, options: list[str]) -> str:
    """Format a state, a question and its options so the next token is the answer letter."""
    labels = option_labels(len(options))
    option_lines = "\n".join(f"{label}. {text}" for label, text in zip(labels, options))
    return (
        "Read the state and answer the question with the letter of the best option.\n\n"
        f"State:\n{state}\n\n"
        f"Question: {instructions}\n\n"
        f"Options:\n{option_lines}\n\n"
        f"{ANSWER_CUE}"
    )


def build_noul_prompt(state: str, instructions: str) -> str:
    """A yes/no question is a two-option choice: A = Yes, B = No."""
    return build_choice_prompt(state, instructions, ["Yes", "No"])
