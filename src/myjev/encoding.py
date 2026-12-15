"""Backend-neutral tokenization shared by the MLX and PyTorch code paths."""

import random
from collections.abc import Iterator
from dataclasses import dataclass

from myjev.data import Example
from myjev.prompt import build_choice_prompt, option_labels

LENGTH_BUCKET_BATCHES = 50


@dataclass(frozen=True)
class EncodedExample:
    tokens: tuple[int, ...]
    letter_ids: tuple[int, ...]
    target: tuple[float, ...]


def supports_chat_template(tokenizer) -> bool:
    return bool(getattr(tokenizer, "chat_template", None))


def effective_chat_template(tokenizer, requested: bool) -> bool:
    """Chat format only applies when asked for AND the tokenizer actually ships a template."""
    return requested and supports_chat_template(tokenizer)


def encode_prompt(tokenizer, prompt: str, use_chat_template: bool = True) -> list[int]:
    """Tokenize so the next token after the result is the option letter."""
    if not effective_chat_template(tokenizer, use_chat_template):
        return tokenizer.encode(prompt)
    question, cue = prompt.rsplit("\n\n", 1)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(text + cue, add_special_tokens=False)


def letter_token_ids(tokenizer, labels: tuple[str, ...]) -> list[int]:
    """Token id of " A", " B", ... — each must be exactly one token."""
    ids = []
    for label in labels:
        encoded = tokenizer.encode(f" {label}", add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"option label {label!r} is not a single token: {encoded}")
        ids.append(encoded[0])
    return ids


def encode_example(tokenizer, example: Example, max_tokens: int) -> EncodedExample | None:
    """Return the encoded example, or None if the prompt exceeds `max_tokens`."""
    labels = option_labels(len(example.options))
    prompt = build_choice_prompt(example.state, example.question, list(example.options))
    tokens = encode_prompt(tokenizer, prompt)
    if len(tokens) > max_tokens:
        return None
    return EncodedExample(tuple(tokens), tuple(letter_token_ids(tokenizer, labels)), example.target)


def length_bucketed(
    examples: list[EncodedExample], batch_size: int, rng: random.Random
) -> Iterator[list[EncodedExample]]:
    """Yield one shuffled epoch of batches, grouping similar lengths to reduce padding."""
    order = rng.sample(examples, len(examples))
    bucket_size = batch_size * LENGTH_BUCKET_BATCHES
    chunks = []
    for start in range(0, len(order), bucket_size):
        bucket = sorted(order[start : start + bucket_size], key=lambda e: len(e.tokens))
        chunks.extend(bucket[i : i + batch_size] for i in range(0, len(bucket), batch_size))
    rng.shuffle(chunks)
    yield from chunks
