"""Convert a PEFT LoRA adapter trained on a GPU into the layout mlx-lm loads on a Mac."""

import argparse
import json
import re
from pathlib import Path

PEFT_KEY = re.compile(r"^base_model\.model\.model\.(?:language_model\.)?layers\.(\d+)\.(.+)\.lora_([AB])\.weight$")
MLX_KEY = re.compile(r"^language_model\.model\.layers\.(\d+)\.(.+)\.lora_[ab]$")
PEFT_WEIGHTS = "adapter_model.safetensors"
PEFT_CONFIG = "adapter_config.json"
MLX_WEIGHTS = "adapters.safetensors"
MLX_CONFIG = "adapter_config.json"
DEFAULT_TOTAL_LAYERS = 24


def convert_key(key: str) -> str:
    match = PEFT_KEY.match(key)
    if match is None:
        raise ValueError(f"unexpected tensor in PEFT adapter: {key}")
    layer, module, side = match.groups()
    return f"language_model.model.layers.{layer}.{module}.lora_{side.lower()}"


def mlx_adapter_config(peft_config: dict, mlx_keys: list[str], total_layers: int) -> dict:
    """mlx-lm applies LoRA to the last `num_layers` blocks; `scale` equals PEFT's alpha / r."""
    matches = [MLX_KEY.match(key) for key in mlx_keys]
    if not all(matches):
        raise ValueError("adapter contains keys outside the decoder layers")
    layers = [int(m.group(1)) for m in matches]
    first_layer, last_layer = min(layers), max(layers)
    if last_layer >= total_layers:
        raise ValueError(
            f"adapter touches layer {last_layer} but --total-layers is {total_layers}; "
            "pass the base model's real layer count (e.g. 32 for Qwen3.5-4B)"
        )
    return {
        "fine_tune_type": "lora",
        "num_layers": total_layers - first_layer,
        "lora_parameters": {
            "rank": peft_config["r"],
            "scale": peft_config["lora_alpha"] / peft_config["r"],
            "dropout": peft_config["lora_dropout"],
            "keys": sorted({m.group(2) for m in matches}),
        },
    }


def convert(source: Path, destination: Path, total_layers: int) -> int:
    """Write the MLX adapter and return how many tensors were converted."""
    import mlx.core as mx

    peft_config = json.loads((source / PEFT_CONFIG).read_text(encoding="utf-8"))
    tensors = mx.load(str(source / PEFT_WEIGHTS))
    # PEFT stores lora_A as [r, in] and lora_B as [out, r]; MLX wants [in, r] and [r, out].
    converted = {convert_key(key): value.T.astype(mx.float32) for key, value in tensors.items()}
    config = mlx_adapter_config(peft_config, list(converted), total_layers)
    destination.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(destination / MLX_WEIGHTS), converted)
    (destination / MLX_CONFIG).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return len(converted)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="PEFT adapter directory")
    parser.add_argument("destination", type=Path, help="output directory for the MLX adapter")
    parser.add_argument("--total-layers", type=int, default=DEFAULT_TOTAL_LAYERS)
    args = parser.parse_args()
    count = convert(args.source, args.destination, args.total_layers)
    print(f"converted {count} tensors into {args.destination}")


if __name__ == "__main__":
    main()
