# 在 AutoDL 上训练 myjev（中文配额已接入）

目标：在租来的 GPU 上重训一版带中文数据的 LoRA，拿到 `massive_zh_test`、`xwinograd_zh` 的数字后关机。
代码用公开仓库 `plmxx/myjev-decision`（只有模型/评测，不含网站）。

## 0. 成本与机型

| 机型 | 显存 | 适合 | 参考价（按量） |
|------|------|------|----------------|
| RTX 4090 | 24 GB | 2B / 4B，batch 16 + 梯度检查点 | ¥1.6–2.6/小时 |
| A100-40G | 40 GB | 9B，或想跑大 batch | ¥4–6/小时 |

一次 4B 全量混合（约 4 万条 + 8000 条中文意图）在 4090 上约 1.5–2.5 小时，**合计 ¥4–8**。
数据下载（模型 4 GB + HF 数据集缓存）另算 10–20 分钟。

## 1. 开实例

- 镜像：选带 **CUDA 12.x 的 PyTorch 镜像**（Python 3.11+）。
- 系统盘 30 GB，数据盘 50 GB 起；训练产物和大文件都放 `/root/autodl-tmp`（数据盘不计入系统盘）。
- 计费方式选「按量」，不用了直接关机。

## 2. 联网（国内访问 HF 的关键）

AutoDL 自带的学术加速：

```bash
source /etc/network_turbo
```

不生效时退回镜像站：

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
```

`AmazonScience/massive` 走的是 `hf://` 协议，同样受 `HF_ENDPOINT` 控制，不需要额外配置。

## 3. 拉代码、装依赖

```bash
cd /root/autodl-tmp
git clone https://github.com/plmxx/myjev-decision.git
cd myjev-decision
pip install uv
uv sync --extra torch
```

镜像里已有匹配的 torch 时，`uv sync` 会直接复用，不会重装几个 GB。

## 4. 先跑 100 条冒烟（5 分钟）

```bash
source .venv/bin/activate
python -m myjev.train_torch \
  --model Qwen/Qwen3.5-2B --out adapters/smoke \
  --limit 100 --epochs 0.1 --batch-size 2 --grad-checkpoint \
  --eval-per-set 0 --log-every 10
```

冒烟能跑通再开全量。第一次会下载模型和所有数据集，耐心等。

## 5. 全量训练

```bash
bash scripts/run_autodl.sh
```

默认参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MODEL` | `Qwen/Qwen3.5-4B-Base` | 与已发布的 4B 权重同一基座 |
| `TAG` | `zh4b` | 输出目录 `adapters/zh4b` |
| `ZH_INTENT` | 8000 | 中文意图条数（MASSIVE train 共 11,514，可调到 11000） |
| `EPOCHS` | 1 | |
| `BATCH` | 8 | 4090 够用；OOM 时脚本会逐次减半（8→4→2→1），最后再试 512 token |

脚本做的事：
1. 打开学术加速、设置 HF 缓存到数据盘；
2. 用 `--commercial` 训练（剔除 ANLI / VitaminC / CLUE，权重可商用）；
3. 训练完跑 15 个留出集，结果写到 `adapters/<TAG>/eval.json`；
4. 写 `/root/autodl-tmp/DONE` 并打印提示。

**注意**：`--commercial` 会同时丢掉 CLUE 的中文 NLI（cmnli/afqmc），所以这一版的
中文能力来自 **MASSIVE 意图分类**，中文 NLI 要等翻译集补上（见 `docs/chinese_datasets.md`）。
如果只是想先看一个含中文 NLI 的对比数字，去掉脚本里的 `--commercial` 再跑一次，但那份权重不能商用。

## 6. 看结果

```bash
python - <<'PY'
import json
r = json.load(open("adapters/zh4b/eval.json"))
for name in ("massive_zh_test", "xwinograd_zh", "safetybench_zh_dev", "banking77_test", "clinc150_test"):
    print(name, r["results"][name]["accuracy"])
PY
```

`safetybench_zh_dev` 只有 35 条，只能当冒烟参考，别写进对外材料。

## 7. 取回产物并关机

在本地 Mac 上：

```bash
scp -P <端口> -r root@<实例地址>:/root/autodl-tmp/myjev-decision/adapters/zh2b ./adapters/
```

取完再关机：AutoDL 控制台 → 实例 → 关机。**关机仍然收数据盘存储费**，长期不用就销毁实例。
AutoDL 没有开放 API，脚本无法像 Vast.ai 那样自动停机，别让它空转过夜。

## 8. 常见问题

| 现象 | 处理 |
|------|------|
| `Cannot find dataset AmazonScience/massive` | 没设 `HF_ENDPOINT` 或加速没开；MASSIVE 只走 parquet 分支，代码已处理 |
| `401` / `gated` | 该数据集需要登录或已下架；跳过后重跑 |
| `CUDA out of memory` | 脚本会自动降 batch；仍 OOM 就加 `GRAD_CHECKPOINT=1` 或换 4B→2B |
| 数据集下载卡住 | `source /etc/network_turbo` 后重试；已下载的在 `HF_HOME` 缓存里，不会重复下 |
| 训练很慢 | 确认 `nvidia-smi` 占用率；`--max-tokens 512` 可提速（会截断长样本） |
| 想换输出目录 | `TAG=zh4b` |

## 9. 训练完要做什么

1. 把 `eval.json` 的中文数字和英文数字对比，确认中文意图准确率没有把英文拖垮；
2. 通过后把 adapter 传到 Hugging Face（私有的先传私有仓库），再更新 README 的结果表；
3. 商用结论要等中文 NLI/评分补上再下，别提前宣称"中文能力已就绪"。