# 中文训练 / 评测数据集选型（商用可落地）

> 目标：给 myjev 的决策模型补上中文能力，同时保证训练出的权重可以商用。
> 结论先行：**不存在一个"CLUE 的商用替代版"可以直接替换**。CLUE 的许可证未声明，这正是 `--commercial` 把它整个丢掉的原因——代价是商用配方里目前一条中文数据都没有。
> 可行路线是三条腿：`MASSIVE(zh)`（原生中文、许可干净）+ **把许可清晰的英文集翻译成中文** + **自建 held-out 评测集**。

核查日期：2026-12-18。许可证信息取自各数据集的 Hugging Face 数据卡 front matter（原始声明），并标注了上游出处风险。

---

## 0. 现状：商用配方里的中文缺口

`src/myjev/sources.py` 中，中文只来自两处，且都挂在 `commercial=False` 分支：

| 来源 | 任务 | 被排除的原因 |
|------|------|--------------|
| `clue/clue` → `cmnli` | 3 分类 NLI（choice） | 许可证 not stated |
| `clue/clue` → `afqmc` | 释义判断（choice） | 同上 |

所以 `--commercial` 训练出来的模型，在中文上等于零样本迁移。下面的选型就是补这个口子。

---

## 1. 直接可用：许可清晰 + 原生中文

| 数据集 | 规模 | 任务 | myjev 中的映射 | 许可证 | 商用 | 建议用途 |
|--------|------|------|----------------|--------|------|----------|
| `AmazonScience/massive` (`zh-CN`) | 11,514 train / 2,033 dev / 2,974 test | 60 意图 × 18 领域分类 | `from_intent`（choice，8 选 1） | CC BY 4.0 | ✅ | **主力训练 + held-out 测试**；zh-CN 由专业译者从 en-US 本地化，不是机翻 |
| `thu-coai/SafetyBench` | 11,435 道选择题（en + zh 各一套） | 7 类安全知识 MCQ | 需新增 `from_safetybench`（choice） | MIT | ✅ | **官方只公开 dev 的 35 条标签**，test 标签在服务器上按提交计分。35 条只能做冒烟测试，不能当统计意义上的评测集 |
| `Muennighoff/xwinograd` (`zh`) | 仅测试集，数百条 | 指代 / 常识 Wino 题 | 需新增 `from_xwinograd`（choice） | CC BY 4.0 | ✅ | 小样本 held-out 评测，防止"只会意图分类" |
| `hfl/cmrc2018` | ~2 万 | 中文阅读理解（抽取式） | 可改造成"证据是否支持结论"（choice） | CC BY-SA 4.0 | ⚠️ 可用，衍生物须同许可发布 | 只在愿意按 BY-SA 发布衍生数据时使用 |
| `BAAI/COIG` | 数十万条，多子集 | 中文指令 / 对话 | 非 choice 任务，不适合本模型 | Apache-2.0 | ⚠️ 卡片是 Apache，但部分子集来自知乎/小红书等站的抓取，平台条款另论 | SFT / 风格参考，逐子集看出处 |
| `OpenAssistant/oasst2` (`zh`) | 中文子集约 1–2k | 对话 | 非 choice | Apache-2.0 | ✅ | 评分任务的中文候选回复来源 |
| 中文维基百科 dump | — | 纯文本 | 用于合成 NLI / 评分对 | CC BY-SA 4.0 | ⚠️ 合成产物按 BY-SA 发布 | 合成数据的原料，需人工抽检 |

**接入注意**：`AmazonScience/massive` 在 HF 上只有 loading script，`datasets` v5 会拒绝脚本类数据集（和 `shibing624/nli_zh` 当初踩的是同一个坑）。已验证 parquet 分支存在，直接这样加载：

```python
load_dataset(
    "AmazonScience/massive", "zh-CN", split="train",
    revision="refs/convert/parquet",
)
```

parquet 分片已确认：`zh-CN/train/0000.parquet`（约 710 KB）、`validation`、`test`。

---

## 2. 不要用：许可证挡住商用（或未声明）

| 数据集 | 声明许可证 | 问题 |
|--------|------------|------|
| `clue/clue`（CMNLI / AFQMC / TNEWS…） | **unknown** | 已在 `COMMERCIAL_EXCLUDED` 中；无声明 = 无授权 |
| `ceval/ceval-exam` | CC BY-NC-SA 4.0 | 非商用 + 传染 |
| `haonan-li/cmmlu` | CC BY-NC 4.0 | 非商用 |
| `facebook/xnli` | CC BY-NC 4.0 | 非商用 |
| `google-research-datasets/paws-x` | other | 条款不明，按不可商用处理 |
| `shibing624/nli_zh` | 自称 CC BY 4.0 | **上游是 ATEC / BQ / LCQMC / PAWSX / STS-B，全部是研究用途、许可未声明**。上传者无权改写上游许可，属于典型的 license laundering，不能作为商用依据 |
| `c-s-ale/alpaca-gpt4-data-zh` | 自称 CC BY 4.0 | 源自 Stanford Alpaca 数据（CC BY-NC 4.0），NC 属性会传染 |
| `BelleGroup/train_0.5M_CN` | GPL-3.0 | 传染性许可，不要并入权重训练 |
| CBLUE / FinEval / LawBench / AlignBench / CValues 等中文榜单 | HF 上多为 gated 或未声明 | 逐个找作者确认；默认按"研究用途"处理，别默认能商用 |

**判断原则**：只看 HF front matter 不够，要看**原始出处**。上传者标 CC BY 4.0 但上游是 NC 或未声明，等于没授权。

---

## 3. 主线方案：翻译许可清晰的英文集，补齐每一类任务

这是成本最低、法律最干净的路子：CC BY 4.0 明确允许衍生作品（含翻译），只需署名；模型权重不受 CC BY 的传染。现有商用配方的 5 类英文源全部是 CC BY 或 Apache，可以合法翻成中文。

| myjev 任务 | 现有商用英文源 | 原许可证 | 中文补齐方式 |
|------------|----------------|----------|--------------|
| 意图分类（choice） | `PolyAI/banking77`、`clinc/clinc_oos` | CC BY 4.0 / CC BY 3.0 | 优先用 MASSIVE zh 原生数据；再翻 banking77（77 类银行意图）补业务域 |
| NLI（3 分类 choice） | `alisawuffles/WANLI` | CC BY 4.0 | 翻译 premise / hypothesis，**标签不动** |
| 可废止推理（choice） | `tasksource/defeasible-nli` | Apache-2.0 | 翻译，注意 Update / UpdateType 的语义不能丢 |
| 安全判定（choice） | `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` | CC BY 4.0 | 翻译 prompt + response，标签不动；SafetyBench 做 held-out |
| 1–5 打分（score） | `nvidia/HelpSteer2` | CC BY 4.0 | 翻译 prompt / response，保留 helpfulness、correctness 分数 |
| 释义判断（choice） | CLUE AFQMC（不可商用） | — | 用 MASSIVE 的同义改写句对替代，或翻译 QQP（需再确认上游许可） |

**质量门槛（别直接信机翻）**

1. 抽 200 条做人工双盲：翻译是否保住了标签成立的前提（尤其否定、让步、数字、主体）。
2. 用 MASSIVE 做锚点：同一批意图句，中文得分 vs 英文得分的漂移应 < 2 个点；漂移大说明翻译或分布有问题。
3. 反向回译 50 条，人工看是否语义等价。

**产出物要求**：翻译数据作为独立数据集发布，带原始许可证、原始 URL、翻译模型版本、抽检记录。这既是合规证据，也是开源仓库的可信度。

---

## 4. 自建 held-out 评测集（最重要，也最防抄）

公开榜单会进别人的训练集，只有自有评测集能长期反映真实能力。

- **规模**：首版 300–500 条，之后每月 +50。
- **配比**：通用选择 60、NLI 60、否定/让步 40、意图 50、安全 50、1–5 评分 40、OOD 40、中文成语/歧义 20。
- **来源**：myjev 自己的 contact 表单、GitHub issue、用户问题（脱敏 + 授权）；每天攒 10 条，一个月就够。
- **纪律**：与训练集做 13-gram 近似去重；版本冻结；随 release 一起发布（和现有 `evaluation_sets` 一样的形态：state / options / label）。

---

## 5. 落地步骤（对应仓库改动）

已完成（本次改动，`src/myjev/data.py` + `src/myjev/sources.py`）：

- `from_massive_intent`：60 类意图，选项文本用中文标签（`MASSIVE_INTENTS_ZH`），走 parquet 分支，绕开 loading script。
- `from_safetybench`：官方只公开 dev 的 35 条标签，因此这条只能做冒烟测试，不做统计评测。
- `from_xwinograd`：504 条中文指代题，仅测试集，用于 held-out。
- `MixtureConfig.zh_intent` 默认 4000 条，`mixture_plan` 中始终保留（`--commercial` 不影响它）。
- `evaluation_sets` 新增 `massive_zh_test`、`xwinograd_zh`、`safetybench_zh_dev`；`calibration_set` 新增 MASSIVE validation 行。

后续待做：

1. 新增 `scripts/translate_zh.py`
   - 输入英文集 + 许可证元数据，输出 jsonl + manifest（源、许可、模型、日期）。
   - 内置抽样与回译检查。
2. `src/myjev/report.py`
   - 评测按语言分组输出（en / zh），避免中文被英文均值淹没。
3. 去污染脚本
   - 训练集 vs 所有测试集做 13-gram 重叠检查，命中即剔除。
4. 文档
   - `docs/datasets_zh.md`：每个来源的许可证、URL、获取日期、处理方式 → 商用合规证据链。

---

## 6. 工时与成本估算

| 事项 | 时间 | 现金成本 |
|------|------|----------|
| 接入 MASSIVE zh（含 parquet revision） | 2–4 小时 | 0 |
| 新增 3 个 converter + 测试 | 4–6 小时 | 0 |
| 翻译 5 个英文集（约 3 万条） | 半天跑批 + 抽检 | ¥100–300（API）或 0（本地 8B 模型） |
| 人工抽检（200 条双盲 + 回译） | 4–6 小时 | 0 |
| 自建 300 条评测集 | 10–15 小时 | 0 |
| 律师复核（仅在做企业版/对外售卖权重时需要） | — | ¥2,000–5,000 |

**先做哪一步**：MASSIVE zh 接入 + SafetyBench/XWinograd 评测（约 1 天），就能让商用模型第一次有中文数字可看；翻译集放在第二周。

---

## 7. 一句话总结

中文不是"缺一个 CLUE"，而是缺**许可证干净的标签**。原生可用的只有 MASSIVE（意图）、SafetyBench（安全评测）、XWinograd（指代评测）；NLI、可废止、评分这三类，用 CC BY 4.0 的英文集翻译补齐，法律上比任何"自称 CC BY"的中文搬运集都稳。最后用自有 300 条评测集兜底——这部分别人永远拿不到。