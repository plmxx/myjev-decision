"""A PyTorch decider for NVIDIA GPUs, CPUs and containers: same interface as the MLX Decider.

It reads the logits of the option letters (" A", " B", ...) after a multiple-choice prompt and turns
them into a temperature-scaled distribution. Nothing is generated.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from myjev.calibration import load_temperature
from myjev.answer import Decision
from myjev.prompt import build_choice_prompt, option_labels

logger = logging.getLogger("myjev.torch_decider")

DEFAULT_MODEL = "Qwen/Qwen3.5-4B-Base"
DEFAULT_TEMPERATURE = 1.411
MASKED_LOGIT = -1e9


@dataclass(frozen=True)
class TorchConfig:
    model: str = DEFAULT_MODEL
    adapter: str | None = None
    temperature: float | None = None
    device: str | None = None
    dtype: str | None = None


class TorchDecider:
    """Base model + optional LoRA adapter; merges the adapter so serving needs one set of weights."""

    def __init__(self, config: TorchConfig):
        self._config = config
        self._load()
        fitted = load_temperature(config.adapter) if config.adapter else None
        self._temperature = config.temperature or fitted or DEFAULT_TEMPERATURE
        self.name = f"{config.model}+{config.adapter}" if config.adapter else config.model

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        config = self._config
        device = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device=cuda requested but CUDA is not available")
        dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}.get(
            config.dtype or ("bfloat16" if device == "cuda" else "float32")
        )
        logger.info("loading %s on %s as %s", config.model, device, dtype)
        self._tokenizer = AutoTokenizer.from_pretrained(config.model)
        model = AutoModelForCausalLM.from_pretrained(config.model, dtype=dtype)
        if config.adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, config.adapter)
            model = model.merge_and_unload()
            logger.info("merged adapter %s", config.adapter)
        self._model = model.to(device).eval()
        self._device = device
        self._torch = torch

    @property
    def temperature(self) -> float:
        return self._temperature

    def build_prompt(self, state: str, instructions: str, options: list[str]) -> str:
        return build_choice_prompt(state, instructions, options)

    def _text(self, prompt: str) -> str:
        question, cue = prompt.rsplit("\n\n", 1)
        templated = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return templated + cue

    def letter_ids(self, count: int) -> list[int]:
        ids = []
        for label in option_labels(count):
            encoded = self._tokenizer.encode(f" {label}", add_special_tokens=False)
            if len(encoded) != 1:
                raise ValueError(f"option label {label!r} is not a single token: {encoded}")
            ids.append(encoded[0])
        return ids

    def option_logits(self, prompt: str, count: int) -> np.ndarray:
        """Logits at the single answer position for each of the `count` option letters."""
        torch = self._torch
        ids = self._tokenizer(self._text(prompt), add_special_tokens=False, return_tensors="pt").input_ids
        ids = ids.to(self._device)
        letter_ids = torch.tensor(self.letter_ids(count), device=self._device)
        with torch.no_grad():
            row = self._model(ids).logits[0, -1]
        return row[letter_ids].float().cpu().numpy()

    def probabilities(self, state: str, instructions: str, options: list[str]) -> np.ndarray:
        logits = self.option_logits(self.build_prompt(state, instructions, options), len(options))
        scaled = logits / self._temperature
        exp = np.exp(scaled - scaled.max())
        return exp / exp.sum()

    def choice(self, state: str, instructions: str, options: list[str]) -> Decision:
        probs = self.probabilities(state, instructions, options)
        best = int(np.argmax(probs))
        return Decision(choice=options[best], probabilities={o: float(p) for o, p in zip(options, probs)})

    def noul(self, state: str, instructions: str) -> float:
        return self.choice(state, instructions, ["Yes", "No"]).probabilities["Yes"]

    def close(self) -> None:
        """Release the model so a container can exit cleanly."""
        self._model = None