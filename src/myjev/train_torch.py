"""Train and evaluate the decision LoRA on an NVIDIA GPU with PyTorch.

Same data, prompt and loss as the MLX trainer, without its memory limits: every layer
can be trained and long examples are kept.
"""

import argparse
import json
import logging
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from myjev.data import Example
from myjev.encoding import EncodedExample, encode_example, length_bucketed
from myjev.metrics import Scores, score
from myjev.sources import MixtureConfig, evaluation_sets, training_mixture

logger = logging.getLogger("myjev.train_torch")

DEFAULT_MODEL = "Qwen/Qwen3.5-2B"
# Anchored on decoder layers so the vision tower is never adapted.
LORA_TARGETS = (
    r".*layers\.\d+\.("
    r"self_attn\.(q|k|v|o)_proj"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)"
    r"|mlp\.(up|down|gate)_proj"
    r")"
)
MASKED_LOGIT = -1e9
MAX_GRAD_NORM = 1.0
WARMUP_FRACTION = 0.03
EVAL_BATCH_SIZE = 16
EVAL_MAX_TOKENS = 4096
BYTES_PER_GB = 1e9


@dataclass(frozen=True)
class Batch:
    tokens: torch.Tensor
    attention_mask: torch.Tensor
    last_positions: torch.Tensor
    letter_ids: torch.Tensor
    target: torch.Tensor
    mask: torch.Tensor


@dataclass(frozen=True)
class TrainConfig:
    epochs: float
    batch_size: int
    learning_rate: float
    max_tokens: int
    save_every: int
    log_every: int
    seed: int


def soft_cross_entropy(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy against soft targets; padded option slots are False in `mask`."""
    masked = logits.float().masked_fill(~mask, MASKED_LOGIT)
    log_probs = torch.log_softmax(masked, dim=-1)
    return -(target * log_probs).masked_fill(~mask, 0.0).sum(dim=-1).mean()


def collate(examples: list[EncodedExample], pad_token_id: int, device: str | torch.device) -> Batch:
    """Right-pad; the model is causal, so padding cannot affect the last real position."""
    max_length = max(len(e.tokens) for e in examples)
    max_options = max(len(e.letter_ids) for e in examples)

    def padded(values: tuple, length: int, fill: float | int) -> list:
        return [*values, *([fill] * (length - len(values)))]

    return Batch(
        tokens=torch.tensor([padded(e.tokens, max_length, pad_token_id) for e in examples], device=device),
        attention_mask=torch.tensor(
            [[1] * len(e.tokens) + [0] * (max_length - len(e.tokens)) for e in examples], device=device
        ),
        last_positions=torch.tensor([len(e.tokens) - 1 for e in examples], device=device),
        letter_ids=torch.tensor([padded(e.letter_ids, max_options, 0) for e in examples], device=device),
        target=torch.tensor([padded(e.target, max_options, 0.0) for e in examples], device=device),
        mask=torch.tensor([[i < len(e.letter_ids) for i in range(max_options)] for e in examples], device=device),
    )


def text_backbone(model: torch.nn.Module) -> torch.nn.Module:
    """Return the decoder stack for both the text-only and the vision-language class."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = base.model
    return inner.language_model if hasattr(inner, "language_model") else inner


def option_logits(model: torch.nn.Module, batch: Batch) -> torch.Tensor:
    """Project only the last real position to the vocabulary, which saves most of the memory."""
    hidden = text_backbone(model)(
        input_ids=batch.tokens, attention_mask=batch.attention_mask, use_cache=False
    ).last_hidden_state
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    last_hidden = hidden[rows, batch.last_positions]
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    logits = base.get_output_embeddings()(last_hidden)
    return logits.gather(1, batch.letter_ids)


def add_lora(model: torch.nn.Module, rank: int, alpha: int, dropout: float) -> torch.nn.Module:
    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGETS, bias="none")
    return get_peft_model(model, config)


def encode_all(tokenizer, examples: list[Example], max_tokens: int) -> list[EncodedExample]:
    encoded = [e for e in (encode_example(tokenizer, x, max_tokens) for x in examples) if e is not None]
    logger.info("encoded %d of %d examples (max_tokens=%d)", len(encoded), len(examples), max_tokens)
    return encoded


def train(model, tokenizer, examples: list[Example], config: TrainConfig, out_dir: Path, device: str) -> float:
    """Train and return the mean loss of the last logging window."""
    encoded = encode_all(tokenizer, examples, config.max_tokens)
    if len(encoded) < config.batch_size:
        raise ValueError(f"only {len(encoded)} usable examples for batch size {config.batch_size}")
    steps = math.ceil(len(encoded) * config.epochs / config.batch_size)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config.learning_rate)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(steps * WARMUP_FRACTION), steps)
    rng = random.Random(config.seed)

    def stream():
        while True:
            yield from length_bucketed(encoded, config.batch_size, rng)

    model.train()
    batches = stream()
    window_loss, window_steps, window_rows, last_mean = 0.0, 0, 0, math.nan
    window_start = time.perf_counter()
    for step in range(1, steps + 1):
        chunk = next(batches)
        batch = collate(chunk, tokenizer.pad_token_id, device)
        loss = soft_cross_entropy(option_logits(model, batch), batch.target, batch.mask)
        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError(f"loss became {value} at step {step}; the last saved adapter is unchanged")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        scheduler.step()

        window_loss += value
        window_steps += 1
        window_rows += len(chunk)
        if step % config.log_every == 0 or step == steps:
            last_mean = window_loss / window_steps
            memory = torch.cuda.max_memory_allocated() / BYTES_PER_GB if torch.cuda.is_available() else 0.0
            speed = window_rows / (time.perf_counter() - window_start)
            logger.info("step %d/%d loss %.4f | %.1f examples/s | peak %.2f GB", step, steps, last_mean, speed, memory)
            window_loss, window_steps, window_rows = 0.0, 0, 0
            window_start = time.perf_counter()
        if step % config.save_every == 0:
            model.save_pretrained(out_dir)
    model.save_pretrained(out_dir)
    return last_mean


@torch.no_grad()
def predict(model, tokenizer, examples: list[Example], device: str) -> tuple[list[np.ndarray], list[Example]]:
    """Per-item option probabilities, plus the examples they belong to (over-long ones are dropped)."""
    model.eval()
    encoded = [encode_example(tokenizer, e, EVAL_MAX_TOKENS) for e in examples]
    kept = [(x, e) for x, e in zip(examples, encoded) if e is not None]
    if len(kept) != len(examples):
        logger.warning("skipped %d over-long evaluation examples", len(examples) - len(kept))
    predictions: list[np.ndarray] = []
    for start in range(0, len(kept), EVAL_BATCH_SIZE):
        chunk = [e for _, e in kept[start : start + EVAL_BATCH_SIZE]]
        batch = collate(chunk, tokenizer.pad_token_id, device)
        logits = option_logits(model, batch).float().masked_fill(~batch.mask, MASKED_LOGIT)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        predictions.extend(row[: len(item.letter_ids)] for row, item in zip(probs, chunk))
    return predictions, [x for x, _ in kept]


def evaluate(model, tokenizer, examples: list[Example], device: str) -> Scores:
    return score(*predict(model, tokenizer, examples, device))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=Path("adapters/cloud"))
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None, help="use only this many training examples")
    parser.add_argument("--eval-per-set", type=int, default=300, help="0 skips evaluation")
    parser.add_argument("--grad-checkpoint", action="store_true", help="trade speed for much less memory")
    parser.add_argument("--commercial", action="store_true", help="drop non-commercial datasets (ANLI, VitaminC, CLUE)")
    parser.add_argument("--zh-intent", type=int, default=4000, help="Chinese MASSIVE intent rows (0 disables them)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    logger.info("device %s, model %s", device, args.model)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = add_lora(model, args.rank, args.alpha, args.dropout)
    model.print_trainable_parameters()

    examples = training_mixture(
        MixtureConfig(seed=args.seed, commercial=args.commercial, zh_intent=args.zh_intent)
    )
    selected = examples[: args.limit] if args.limit else examples
    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_tokens=args.max_tokens,
        save_every=args.save_every,
        log_every=args.log_every,
        seed=args.seed,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    final_loss = train(model, tokenizer, selected, config, args.out, device)
    logger.info("training done: final loss %.4f, adapter in %s", final_loss, args.out)

    if args.eval_per_set > 0:
        sets = evaluation_sets(args.eval_per_set, args.seed)
        results = {name: asdict(evaluate(model, tokenizer, ex, device)) for name, ex in sets.items()}
        report = {"adapter": str(args.out), "per_set": args.eval_per_set, "results": results}
        (args.out / "eval.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        logger.info("evaluation: %s", json.dumps(results))


if __name__ == "__main__":
    main()
