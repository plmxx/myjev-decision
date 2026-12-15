"""Run a local model as a System-One style decider: one forward pass, no generated text."""

from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load

from myjev.answer import Decision
from myjev.calibration import load_temperature
from myjev.encoding import effective_chat_template, encode_prompt, letter_token_ids
from myjev.prompt import build_choice_prompt, option_labels
from myjev.readout import probabilities_from_logits

DEFAULT_MODEL = "mlx-community/Qwen3.5-2B-8bit"


class Decider:
    """Reads next-token logits of the option letters after the prompt.

    `temperature=None` uses the adapter's fitted temperature (calibration.json) if present, else 1.0.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        temperature: float | None = None,
        use_chat_template: bool = True,
        adapter_path: str | Path | None = None,
    ):
        self._model, self._tokenizer = load(model_id, adapter_path=str(adapter_path) if adapter_path else None)
        self._model.eval()
        self._temperature = temperature if temperature is not None else (load_temperature(adapter_path) or 1.0)
        self._use_chat_template = effective_chat_template(self._tokenizer, use_chat_template)

    @property
    def temperature(self) -> float:
        return self._temperature

    @property
    def use_chat_template(self) -> bool:
        """The prompt format actually in effect, for recording in result files."""
        return self._use_chat_template

    def option_logits(self, prompt: str, labels: tuple[str, ...]) -> np.ndarray:
        tokens = mx.array([encode_prompt(self._tokenizer, prompt, self._use_chat_template)])
        last = self._model(tokens)[0, -1]
        picked = last[mx.array(letter_token_ids(self._tokenizer, labels))].astype(mx.float32)
        return np.array(picked)

    def logits_for(self, state: str, instructions: str, options: list[str]) -> np.ndarray:
        labels = option_labels(len(options))
        return self.option_logits(build_choice_prompt(state, instructions, options), labels)

    def probabilities(self, state: str, instructions: str, options: list[str]) -> np.ndarray:
        return probabilities_from_logits(self.logits_for(state, instructions, options), self._temperature)

    def choice(self, state: str, instructions: str, options: list[str]) -> Decision:
        probs = self.probabilities(state, instructions, options)
        best = int(np.argmax(probs))
        return Decision(choice=options[best], probabilities={opt: float(p) for opt, p in zip(options, probs)})

    def noul(self, state: str, instructions: str) -> float:
        """Probability that the answer to a yes/no question is yes."""
        return self.choice(state, instructions, ["Yes", "No"]).probabilities["Yes"]
