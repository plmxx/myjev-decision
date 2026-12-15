"""Latency and throughput probe for the torch decider on a given GPU.

    python scripts/bench_latency.py --model <base> --adapter <peft> --requests 100

Reports p50/p95/mean per decision for three shapes (4-option choice, noul, 26-option choice)
and the peak VRAM, so a customer's card can be sized from real numbers instead of guesses.
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np

from myjev.torch_decider import TorchConfig, TorchDecider

TICKET_STATE = "订单 9932 的耳机三天了还没发货，物流一直不更新，能帮我看看吗？"
TICKET_OPTIONS = ["账单", "技术支持", "账户安全", "物流"]
MENU_OPTIONS = [f"选项{i:02d}" for i in range(1, 27)]


def one_decision(decider: TorchDecider, kind: str) -> None:
    if kind == "choice4":
        decider.choice(TICKET_STATE, "这个工单应该交给哪个团队？", TICKET_OPTIONS)
    elif kind == "noul":
        decider.noul("我要求今天就把重复扣的那笔钱退回来，这已经是第二次了。", "用户是否在要求退款？")
    else:
        decider.choice(TICKET_STATE, "26 个选项里选一个", MENU_OPTIONS)


def percentiles(times_ms: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(times_ms, dtype=float)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95)), float(arr.mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    import torch

    decider = TorchDecider(TorchConfig(model=args.model, adapter=args.adapter, dtype=args.dtype))
    print(f"device={decider._device} dtype={args.dtype} temperature={decider.temperature}")

    for kind in ("choice4", "noul", "choice26"):
        for _ in range(args.warmup):
            one_decision(decider, kind)
        times = []
        for _ in range(args.requests):
            started = time.perf_counter()
            one_decision(decider, kind)
            times.append((time.perf_counter() - started) * 1000)
        p50, p95, mean = percentiles(times)
        print(f"{kind:8} n={args.requests}  p50={p50:6.1f}ms  p95={p95:6.1f}ms  mean={mean:6.1f}ms"
              f"  {1000.0 / mean:6.1f} decisions/s")

    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"vram peak={peak_gb:.1f}GB of {total_gb:.0f}GB")


if __name__ == "__main__":
    main()
