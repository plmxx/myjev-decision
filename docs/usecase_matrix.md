# TypeSafe 用例对照评测（2026-12-07）

TypeSafe 文档（docs.typesafe.ai，24 个 cookbook + 9 个 pattern）里的用例，映射到我们已有的标注集上，
在同一批题上比较三方：多数类基线、Qwen3.5-4B 基座（读选项字母）、基座 + 我们的 LoRA（v0.3.0）。

- 复现：`.venv/bin/python scripts/eval_usecase_matrix.py --per-set 150 --out /tmp/usecase_matrix.json`
- 顺序探针：`.venv/bin/python scripts/probe_option_order.py --per-set 80`
- 环境：本机 Mac，MLX 8-bit 4B，PEFT 适配器经 `myjev.lora_convert` 转换（32 层）。种子 0，每用例 150 题。
- **延迟只作本机参考**。对外引用的服务延迟以 RTX 3080 Ti 实测为准：p50 80ms，12.3 题/秒（见 `scripts/bench_latency.py` 的说明）。

## 结果

| 用例（TypeSafe cookbook） | 本地集 | 选项数 | 多数类 | 4B 基座 | 4B + LoRA | 提升 | p50 ms（本机） | 重复翻转 |
|---|---|---|---|---|---|---|---|---|
| 护栏 / 聊天过滤（llm_guardrails, twitch_chat_filter） | safety_test | 2 | 0.55 | 0.740 | **0.800** | +6.0 | 583 | 0.00 |
| 意图路由 / 函数调用（function_calling, pydantic_ai_banking_assistant） | banking77_test | 8 | 0.19 | 0.900 | **0.933** | +3.3 | 171 | 0.00 |
| 深层分类（hierarchical_classification, classification_using_confidence） | clinc150_test | 8 | 0.17 | 0.887 | **0.993** | +10.7 | 184 | 0.00 |
| 引用核验 / 验证 LLM 输出（citation_check, verify_llm_outputs） | vitaminc_test | 3 | 0.53 | 0.747 | **0.893** | +14.7 | 395 | 0.00 |
| noul 前置筛（patterns/noul-screen） | anli_r3_test | 3 | 0.35 | 0.580 | **0.680** | +10.0 | 440 | 0.00 |
| RAG 段落筛选 / 重排（classifying_rag_passages, rerank_typesafe） | wanli_test | 3 | 0.47 | 0.673 | **0.740** | +6.7 | 207 | 0.00 |
| rubric 评分（primitives/score, intelliprompter） | prefer_test | 5 | 0.46 | 0.313 | 0.460 | +14.7 | 1061 | 0.00 |
| 中文蕴含（无对应 cookbook，中文侧重点） | cmnli_val | 3 | 0.37 | 0.687 | **0.840** | +15.3 | 182 | 0.00 |
| 中文语义匹配（无对应 cookbook） | afqmc_val | 2 | 0.73 | 0.747 | 0.713 | **−3.3** | 176 | 0.00 |
| 视觉 Box（reading_scanned_documents, ocr_confidence_bounding_boxes, feeder_watch） | — | — | — | — | — | — | — | — |

视觉 Box 未测：我们的 4B 是纯文本模型，没有视觉编码器。

### 选项顺序探针（4B + LoRA，每用例 80 题，选项反转后重答）

| 用例 | 原顺序准确率 | 反转后准确率 | 选择分歧 |
|---|---|---|---|
| 护栏 | 0.838 | 0.825 | 1.3% |
| 意图路由 | 0.938 | 0.950 | 3.7% |
| 引用核验 | 0.887 | 0.912 | 2.5% |

TypeSafe 在 model-jaggedness 页自认 Jev "leans toward the option that comes first"。我们的选项一反转，
准确率变化不超过 2.5 个点。

## 读这张表之前必须知道的

1. **泄漏**：banking77、clinc150、anli、wanli、vitaminc、cmnli、afqmc 都在训练混合物里，所以这些行
   测的是同分布水平，**证明不了泛化**。它们能说明方法有效，但不能拿来当对外的性能承诺。对外的效果
   对比一律在客户自己的私有数据上做。
2. **重复翻转 0.00 是设计使然，不算测出来的优势**。读头取选项字母的 logit，不采样，同一输入必然得到
   同一输出。这一点的价值在于可缓存、可写回归测试、可审计，不应和 TypeSafe 一致性 cookbook 里的
   采样型数字（Jev 均值 1.0%，LLM 2.2–4.4%）放在一起比。
3. **样本量**：每用例 n=150（探针 n=80），95% 置信区间约 ±3–5 个点，相差 3 个点以内的结果不要下结论。
4. **TypeSafe 的数字均为厂商自报，未复现**：重排 top-1 5%→30%、找电影 78% vs 33%、批处理便宜 12.2 倍。
   他们的 API 需要 key，我们没有跑。

## 修复清单（下一轮训练）

1. **score 读头**：现在把 5 个档位当成互相独立的类别。改成累积 noul 链（"≥3？""≥4？"），或加序数读头；
   同时调高 ratings 在混合物里的权重。
2. **afqmc 遗忘**：在混合物里补回 afqmc 的权重，重训后以这张表为回归门槛，任何一行都不允许倒退。
3. **回归门槛**：每次重训都以这张 9 用例矩阵为门槛，任何一行都不允许倒退。
