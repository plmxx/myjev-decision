# myjev

**中文** | [English](#english)

训练一个本地可跑的**判断模型**：给它一段文本和一道带固定选项的问题，**一次前向计算、不生成文字**，直接输出每个选项的校准概率。
思路来自 TypeSafe 的 Jev（所谓 System One 模型）；本项目从零复现并在开源数据上训练、评测。

Train a small model to make **calibrated multiple-choice decisions in one forward pass, without generating text**,
in the spirit of TypeSafe's Jev ("System One" models). This repo is the full pipeline: data, training, evaluation,
calibration and serving.

- 模型权重 / Model weights: **https://huggingface.co/zhangleibj/myjev-4b-decision**

## 效果概览 / Results at a glance

4B 基座 + LoRA，留出集各 1000 条（详见 [RESULTS.md](RESULTS.md)）：

| 能力 / capability | 准确率 / accuracy |
|---|---|
| 意图分类 / intent classification (banking77, clinc150) | 0.968 / 0.986 |
| 事实核查 / claim verification (vitaminc) | 0.897 |
| 信念更新 / belief update (defeasible-nli) | 0.880 |
| 提示安全 / prompt safety (aegis 2.0) | 0.854 |
| 中文推理 / Chinese NLI (clue cmnli) | 0.849 |
| 对抗推理 / adversarial NLI (anli r3, wanli) | 0.628 / 0.758 |
| 5 档精确打分 / exact 0–4 rating | 0.445 |

实验结论 / What we learned:
1. **数据比模型大小更有效。** 2B 训练后超过 4B 零样本；新增 6 类数据带来 +7 到 +21 个点的显著提升。
2. **训练后 Base 与 Instruct 基座等价**（六组测试中五组无法区分）。
3. **校准需要单独拟合温度**，全局温度对推理题仍是折中。

## 结构 / Layout

```text
src/myjev/
  data.py, sources.py     # 把 12 个公开数据集转成统一的判断题格式（混合、拆分、去泄漏）
  prompt.py, encoding.py  # 选择题提示词 + 只读选项字母的 token
  train.py                # MLX 训练（Apple 芯片）
  train_torch.py          # PyTorch 训练（NVIDIA GPU）
  lora_convert.py         # PEFT adapter -> MLX 格式
  evaluate.py             # 15 个留出测试集
  calibration.py, calibrate.py  # 温度校准
  significance.py         # 配对检验（McNemar + bootstrap 置信区间）
  decision_api.py         # 共享的请求解析 / 答案格式 / API Key 校验
  torch_decider.py        # PyTorch 推理后端（NVIDIA GPU / CPU）
  service.py              # FastAPI 服务（鉴权、健康检查、并发控制）
  fc_entry.py             # 阿里云函数计算（FC）入口
  server.py               # 仅限本机的轻量入口（标准库，无鉴权）
scripts/                  # 云上自动训练/关机脚本、评测与对比脚本
tests/                    # 单元测试
```

## 快速开始 / Quick start

先取权重：本仓库不包含模型文件。发布的适配器在 Hugging Face 上，基座从 Qwen 下载。

```bash
uv sync                       # macOS：会装 MLX；NVIDIA 机器上用 uv sync --extra torch
uvx --from huggingface_hub hf download zhangleibj/myjev-4b-decision --local-dir adapters/myjev-4b

# macOS：把 4B 基座量化成 8 bit（约 4 GB）；NVIDIA 机器可以跳过，直接用 bf16
uv run mlx_lm.convert --hf-path Qwen/Qwen3.5-4B-Base -q --q-bits 8 --mlx-path models/Qwen3.5-4B-Base-8bit
```

```bash
# 1) 用留出集评测（不训练）
uv run python -m myjev.evaluate --model models/Qwen3.5-4B-Base-8bit \
    --adapter adapters/myjev-4b/mlx --per-set 1000

# 2) 从头训练（59,374 条，1 epoch；NVIDIA，需要 --extra torch）
uv run --extra torch python -m myjev.train_torch --model Qwen/Qwen3.5-4B-Base \
    --out adapters/run --epochs 1 --batch-size 8 --grad-checkpoint

# 3) 拟合温度并本地启动服务
uv run python -m myjev.calibrate --adapter adapters/myjev-4b/mlx
uv run python -m myjev.server --adapter adapters/myjev-4b/mlx
curl -s localhost:8765/v1/systemone -H 'Content-Type: application/json' --data-binary @examples/request_zh.json
```

数据格式见 [`examples/train_data_template.jsonl`](examples/train_data_template.jsonl)；字段说明和注意事项在模型卡里。

`scripts/*.sh` 里的训练与关机脚本是 Vast.ai 专用的（固定了 `/workspace` 和 `/venv/main`），换别的平台要改路径。
`scripts/compare_typesafe_cases.py` 和 `build_cookbook_cases.py` 需要 `typesafe-sdk` 和 TypeSafe 的 key，不在默认依赖里。

## 数据与许可 / Data and licensing

训练数据全部来自公开数据集：

| 数据集 | 条数 | 许可证 |
|---|---|---|
| ZefanCai/Open-Jev | ~15,400 | CC0-1.0（部分上游描述未核实） |
| PolyAI/banking77 | 3,000 | CC-BY-4.0 |
| clinc/clinc_oos | 3,000 | CC-BY-3.0 |
| facebook/anli | 3,000 | **CC-BY-NC-4.0（禁止商用）** |
| alisawuffles/WANLI | 8,000 | CC-BY-4.0 |
| tasksource/defeasible-nli | 4,000 | Apache-2.0 |
| tals/vitaminc | 6,000 | CC-BY-SA-3.0 |
| nvidia/Aegis-AI-Content-Safety-Dataset-2.0 | 3,000 | CC-BY-4.0 |
| nvidia/HelpSteer2 | 3,000 | CC-BY-4.0 |
| AmazonScience/massive (zh-CN) | 4,000 | CC-BY-4.0 |
| clue/clue（cmnli、afqmc） | 10,000 | 未注明 |

评测集另外用到 `Muennighoff/xwinograd`（中文 504 条，CC-BY-4.0）和 `thu-coai/SafetyBench`
（dev 中文 35 条，MIT；官方只公开 dev 标签，test 需线上提交）。

因为 ANLI 是非商用许可，发布的权重标注为**仅供研究**。要做商用版本，用
`python -m myjev.train_torch --commercial` 重训，它会剔除 ANLI、VitaminC 和 CLUE。
`data/typesafe_cases/` 只包含 TypeSafe 文档里的 `state` 和问题（用于对比评测），不含对方的回答。

代码许可证见 [LICENSE](LICENSE)。

## 对比数据 / Comparison data

`data/typesafe_cases/` 的 74 个案例、245 个问题取自 docs.typesafe.ai 上可以直接运行的示例，
是对照用的题目，不是独立基准。一致率在 2026-12-08 用官方接口实测得到；对方的回答没有随仓库发布，
要重跑请用 `scripts/compare_typesafe_cases.py` 配自己的 key。

## 局限 / Limitations

推理题（ANLI R3）只有 0.63 且校准最差；5 档精确打分偏弱；只支持文本；对提示词格式敏感。
不是通用助手：它只回答问题中给定的选项，不会生成解释。

## English

A pipeline for training and serving a small **typed-decision model**: text state + a question with 2–26 options in,
one forward pass out, calibrated probability per option, no generated text.

- Weights: https://huggingface.co/zhangleibj/myjev-4b-decision — not in this repository; fetch them with
  `uvx --from huggingface_hub hf download zhangleibj/myjev-4b-decision --local-dir adapters/myjev-4b`.
- Dependencies: Python 3.12, `uv sync` (MLX on macOS) or `uv sync --extra torch` on an NVIDIA box.
- Training data: ten public datasets, listed with their licences in the Data and licensing section above.
- Two trainers share the same encoding/metrics: `train.py` (MLX, Apple silicon) and `train_torch.py` (PyTorch, NVIDIA).
  `lora_convert.py` moves a PEFT adapter to the MLX layout; 8-bit MLX and bf16 PyTorch agree to within 0.003 accuracy.
- Evaluation covers 12 held-out sets; `significance.py` runs paired McNemar tests and bootstrap CIs.
- `server.py` exposes the model at `POST /v1/systemone` with `choice` / `noul` / `score` questions.

Findings: data beats model size (a trained 2B beat zero-shot 4B on every set), base and instruct bases are
equivalent after training, and temperature calibration is still a compromise for adversarial NLI.
Weights are **research-only** because ANLI is non-commercial; code is under the license in [LICENSE](LICENSE), and [NOTICE](NOTICE) spells out which licence covers which part.