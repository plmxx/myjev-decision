"""Merge a PEFT LoRA adapter into its base model, for self-contained serving images.

Usage: python -m myjev.merge_adapter --model Qwen/Qwen3.5-4B-Base --adapter <peft-dir-or-repo> --out /models/merged
"""

import argparse
import logging
from pathlib import Path

logger = logging.getLogger("myjev.merge_adapter")


def merge(model: str, adapter: str, out: Path, dtype: str | None = None) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        None: torch.bfloat16,
    }[dtype]
    logger.info("loading base %s as %s", model, torch_dtype)
    base = AutoModelForCausalLM.from_pretrained(model, dtype=torch_dtype)
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out)
    AutoTokenizer.from_pretrained(model).save_pretrained(out)
    calibration = Path(adapter) / "calibration.json"
    if calibration.exists():
        (out / "calibration.json").write_bytes(calibration.read_bytes())
        logger.info("copied calibration.json next to the merged weights")
    logger.info("merged weights written to %s", out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    merge(args.model, args.adapter, args.out, args.dtype)


if __name__ == "__main__":
    main()