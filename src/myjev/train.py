"""Fine-tune a LoRA so one forward pass yields a calibrated distribution over option letters."""

import argparse
import json
import logging
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers

from myjev.data import Example
from myjev.decider import DEFAULT_MODEL
from myjev.encoding import EncodedExample, encode_example, length_bucketed
from myjev.loss import soft_cross_entropy

logger = logging.getLogger("myjev.train")

LORA_KEYS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_b",
    "linear_attn.in_proj_a",
    "linear_attn.out_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "mlp.gate_proj",
)
ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapters.safetensors"
BYTES_PER_GB = 1e9
MAX_GRAD_NORM = 1.0


@dataclass(frozen=True)
class Batch:
    tokens: mx.array
    last_positions: mx.array
    letter_ids: mx.array
    target: mx.array
    mask: mx.array


@dataclass(frozen=True)
class TrainConfig:
    steps: int
    batch_size: int
    learning_rate: float
    num_layers: int
    rank: int
    scale: float
    dropout: float
    max_tokens: int
    save_every: int
    log_every: int
    use_grad_checkpoint: bool
    seed: int


def collate(examples: list[EncodedExample], pad_token_id: int) -> Batch:
    """Right-pad; the model is causal, so padding cannot affect the last real position."""
    max_length = max(len(e.tokens) for e in examples)
    max_options = max(len(e.letter_ids) for e in examples)

    def padded(values: tuple, length: int, fill: float | int) -> list:
        return [*values, *([fill] * (length - len(values)))]

    return Batch(
        tokens=mx.array([padded(e.tokens, max_length, pad_token_id) for e in examples]),
        last_positions=mx.array([len(e.tokens) - 1 for e in examples]),
        letter_ids=mx.array([padded(e.letter_ids, max_options, 0) for e in examples]),
        target=mx.array([padded(e.target, max_options, 0.0) for e in examples], dtype=mx.float32),
        mask=mx.array([[i < len(e.letter_ids) for i in range(max_options)] for e in examples]),
    )


def save_adapter_config(
    path: Path, num_layers: int, rank: int, scale: float, dropout: float, keys: tuple[str, ...]
) -> None:
    config = {
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "lora_parameters": {"rank": rank, "scale": scale, "dropout": dropout, "keys": list(keys)},
    }
    (Path(path) / ADAPTER_CONFIG).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def load_config_summary(path: Path) -> str:
    config = json.loads((Path(path) / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    return f"{config['fine_tune_type']} layers={config['num_layers']} rank={config['lora_parameters']['rank']}"


def option_logits(model: nn.Module, batch: Batch) -> mx.array:
    """Project only the last real position to the vocabulary, which saves most of the memory."""
    text_model = model.language_model
    hidden = text_model.model(batch.tokens)
    rows = mx.arange(hidden.shape[0])
    last_hidden = hidden[rows, batch.last_positions]
    if text_model.args.tie_word_embeddings:
        logits = text_model.model.embed_tokens.as_linear(last_hidden)
    else:
        logits = text_model.lm_head(last_hidden)
    return mx.take_along_axis(logits, batch.letter_ids, axis=1)


def batches(examples: list[EncodedExample], batch_size: int, pad_token_id: int, rng: random.Random):
    """Yield batches forever, one shuffled epoch after another."""
    while True:
        for chunk in length_bucketed(examples, batch_size, rng):
            yield collate(chunk, pad_token_id)


def prepare_model(model_id: str, config: TrainConfig) -> tuple[nn.Module, object]:
    model, tokenizer = load(model_id)
    model.freeze()
    linear_to_lora_layers(
        model,
        config.num_layers,
        {"rank": config.rank, "scale": config.scale, "dropout": config.dropout, "keys": list(LORA_KEYS)},
    )
    if config.use_grad_checkpoint:
        grad_checkpoint(model.layers[0])
    model.train()
    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    logger.info("trainable parameters: %.2fM", trainable / 1e6)
    return model, tokenizer


def save_adapter(model: nn.Module, out_dir: Path) -> None:
    mx.save_safetensors(str(out_dir / ADAPTER_WEIGHTS), dict(tree_flatten(model.trainable_parameters())))


def train(model: nn.Module, tokenizer, examples: list[Example], config: TrainConfig, out_dir: Path) -> float:
    """Train for `config.steps` and return the mean loss over the last logging window."""
    out_dir.mkdir(parents=True, exist_ok=True)
    save_adapter_config(out_dir, config.num_layers, config.rank, config.scale, config.dropout, LORA_KEYS)

    encoded = [e for e in (encode_example(tokenizer, x, config.max_tokens) for x in examples) if e is not None]
    logger.info("encoded %d of %d examples (max_tokens=%d)", len(encoded), len(examples), config.max_tokens)
    if len(encoded) < config.batch_size:
        raise ValueError(f"only {len(encoded)} usable examples for batch size {config.batch_size}")

    schedule = optim.cosine_decay(config.learning_rate, config.steps)
    optimizer = optim.Adam(learning_rate=schedule)

    def loss_fn(current: nn.Module, batch: Batch) -> mx.array:
        return soft_cross_entropy(option_logits(current, batch), batch.target, batch.mask)

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    stream = batches(encoded, config.batch_size, tokenizer.pad_token_id, random.Random(config.seed))

    window_loss, window_rows, last_mean = 0.0, 0, math.nan
    window_start = time.perf_counter()
    for step in range(1, config.steps + 1):
        batch = next(stream)
        loss, grads = loss_and_grad(model, batch)
        grads, _ = optim.clip_grad_norm(grads, MAX_GRAD_NORM)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss)

        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError(f"loss became {value} at step {step}; the adapter was not overwritten")
        window_loss += value
        window_rows += batch.tokens.shape[0]

        if step % config.log_every == 0 or step == config.steps:
            elapsed = time.perf_counter() - window_start
            last_mean = window_loss / (window_rows / config.batch_size)
            logger.info(
                "step %d/%d loss %.4f | %.1f examples/s | peak memory %.2f GB",
                step,
                config.steps,
                last_mean,
                window_rows / elapsed,
                mx.get_peak_memory() / BYTES_PER_GB,
            )
            window_loss, window_rows = 0.0, 0
            window_start = time.perf_counter()
        if step % config.save_every == 0:
            save_adapter(model, out_dir)

    save_adapter(model, out_dir)
    return last_mean


def main() -> None:
    from myjev.sources import MixtureConfig, training_mixture

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=Path("adapters/run"))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--scale", type=float, default=2.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="use only this many training examples")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    mx.random.seed(args.seed)
    config = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_layers=args.num_layers,
        rank=args.rank,
        scale=args.scale,
        dropout=args.dropout,
        max_tokens=args.max_tokens,
        save_every=args.save_every,
        log_every=args.log_every,
        use_grad_checkpoint=args.grad_checkpoint,
        seed=args.seed,
    )
    examples = training_mixture(MixtureConfig(seed=args.seed))
    logger.info("training mixture: %d examples", len(examples))
    selected = examples[: args.limit] if args.limit else examples
    model, tokenizer = prepare_model(args.model, config)
    final_loss = train(model, tokenizer, selected, config, args.out)
    logger.info("done: final loss %.4f, adapter in %s", final_loss, args.out)


if __name__ == "__main__":
    main()
