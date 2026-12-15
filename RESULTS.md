# Results

> 权重 / Weights: https://huggingface.co/zhangleibj/myjev-4b-decision  
> 代码 / Code: https://github.com/plmxx/myjev-decision

All numbers are held-out test sets, 1000 rows per set (900 for `open_jev_ood`), seed 0.
Accuracy counts a hit when the model's top option is also a top option of the (possibly soft) target.
ECE = expected calibration error after temperature scaling (lower is better).
Mac rows use the 8-bit MLX build; GPU rows use bf16 PyTorch. Parity was verified ≤0.003 accuracy.

## v0.3.0 — v0.2.0 mixture + six capability datasets (tag `v0.3.0`)

Adds 26,000 rows: defeasible-nli, vitaminc, Aegis-2.0, HelpSteer2, clue cmnli, clue afqmc
(mixture 59,374 rows). Same base (Qwen3.5-4B-Base), recipe and seed as v0.2.0, so the only
variable is the new data. Temperature 1.41 fitted on 2,200 held-out rows.

Before/after on the same paired rows (Mac 8-bit, 1000/set); * marks McNemar p < 0.05:

| test set | before | after | diff [CI95] | p |
|---|---|---|---|---|
| vitaminc (verification) | 0.686 | **0.897** | +0.211 [+0.183,+0.240] | <0.00001 * |
| cmnli (Chinese NLI) | 0.705 | **0.849** | +0.144 [+0.118,+0.172] | <0.00001 * |
| defeasible-nli (belief update) | 0.783 | **0.880** | +0.097 [+0.069,+0.125] | <0.00001 * |
| aegis (safety) | 0.785 | **0.854** | +0.069 [+0.045,+0.093] | <0.00001 * |
| helpsteer2 (score, exact level) | 0.417 | 0.445 | +0.028 [+0.000,+0.057] | 0.064 |
| afqmc (Chinese paraphrase) | 0.738 | 0.755 | +0.017 [−0.009,+0.043] | 0.218 |
| wanli | 0.749 | 0.758 | +0.009 [−0.010,+0.027] | 0.391 |
| anli_r3 | 0.648 | 0.628 | −0.020 [−0.046,+0.004] | 0.140 (noise, not a regression) |
| banking77 | 0.964 | 0.968 | +0.004 | 0.480 |
| clinc150 | 0.984 | 0.986 | +0.002 | 0.752 |
| open_jev_test | 0.935 | 0.932 | −0.003 | 0.766 |
| open_jev_ood | 0.932 | 0.931 | −0.001 | 1.000 |

No catastrophic forgetting: every pre-existing set is flat within noise. Calibrated ECE
improved on 10 of 12 sets (anli 0.135→0.105, vitaminc 0.060→0.025, cmnli 0.087→0.041).
Adapters: the published `zhangleibj/myjev-4b-decision` (MLX and PEFT layouts).

## v0.2.0 — 4B trained on Open-Jev + intents + ANLI + WANLI (tag `v0.2.0`)

Training: 33,374 rows, 1 epoch, LoRA rank 16 / alpha 32 on all decoder layers, batch 8,
gradient checkpointing, max 1024 tokens, seed 0, RTX 5090. Temperature fitted on 1,500 held-out rows.

| test set | 2B zero | 2B trained (old data) | 4B-Base zero | 4B-Instruct zero | 4B-Base trained | 4B-Instruct trained |
|---|---|---|---|---|---|---|
| banking77 | 0.847 | 0.933 | 0.897 | 0.902 | **0.964** | 0.962 |
| clinc150 | 0.831 | 0.980 | 0.880 | 0.891 | 0.984 | **0.986** |
| anli_r3 | 0.435 | 0.557 | 0.514 | 0.560 | 0.648 | **0.651** |
| wanli | – | 0.637 | 0.533 | 0.581 | 0.749 | **0.765** |
| open_jev_test | 0.580 | 0.930 | 0.644 | 0.602 | **0.935** | 0.934 |
| open_jev_ood | 0.677 | 0.896 | 0.628 | 0.669 | **0.932** | 0.931 |

Calibrated ECE (4B-Base / 4B-Instruct): banking 0.023/0.026, clinc 0.012/0.014, anli 0.135/0.151,
wanli 0.033/0.022, open_jev_test 0.035/0.037, ood 0.022/0.032. Temperatures 1.53 / 1.55.

Paired McNemar, Base-trained vs Instruct-trained: only `wanli` differs (+0.016, p=0.030);
the other five sets are indistinguishable (p ≥ 0.75). Base vs Instruct is a cost/license choice, not accuracy.

Key effects (all significant, p < 0.00001, 95% CI excludes 0):
- Adding WANLI to a 4B-Base: wanli +0.216, anli +0.134 (cross-dataset transfer), ood +0.304.
- Training 2B on the old mixture beat zero-shot 4B on every set.

Adapters: local training runs, not redistributed. Prediction dumps for the paired tests were
generated locally and are not in the repository.

## v0.1.0 — first cloud run (tag `v0.1.0`)

2B instruct, 25,374 rows (no WANLI), 24/24 layers, same recipe. banking 0.933, clinc 0.980,
anli 0.557, open_jev_test 0.927, ood 0.896; temperature 2.04.
