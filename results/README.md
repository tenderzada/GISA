# GISA Benchmark 评估实验

基于 [cabeza](https://github.com/qhjqhj00/cabeza) (SAM重构版) 的 GISA benchmark 评估实验。

## 实验目标

在 GISA benchmark (373道结构化信息检索题) 上评估不同 LLM 的 agentic search 能力。

## 环境配置

| 项 | 值 |
|---|---|
| 模型 | xiaomi/mimo-v2.5-pro |
| API格式 | Anthropic Messages API (支持 tool_use + thinking) |
| Base URL | http://model.mify.ai.srv/anthropic |
| 搜索工具 | Serper API (Google Search) |
| 网页访问 | Jina Reader API (当前不可用) |
| 运行环境 | WSL (Windows Subsystem for Linux) |
| 评分方式 | 确定性 TSV/CSV 对比 (无需 judge 模型) |

## GISA 数据概况

- 总计 373 道题，4 种类型:
  - table: 253 题 (结构化表格)
  - set: 50 题 (集合)
  - list: 48 题 (有序列表)
  - item: 22 题 (单项)
- 每道题要求模型通过网页搜索收集信息，输出 TSV 格式的结构化答案
- Gold answer 存放在 `data/gisa/answer/{id}.csv`

## 遇到的问题

### 1. 网络问题

**Jina Reader API DNS 污染**
- `r.jina.ai` 被 DNS 污染，解析到 157.240.17.35 (Facebook IP)
- SSL 证书不匹配，连接失败
- 结果: 只能使用 SearchTool，无法使用 VisitTool
- Agent 只能从搜索摘要中提取信息，无法读取网页全文

**Serper API 间歇性超时**
- 切换网络环境前 `google.serper.dev` 不可达
- 切换网络后恢复正常
- 需要稳定的网络环境

### 2. 模型行为问题 — Mimo-v2.5-pro 不停止搜索

**症状:**
- 模型在 max_steps (10→15) 用完后仍未输出最终答案
- 3 道题全部以 "Max steps reached without final answer" 结束
- 模型会幻想调用不存在的工具 (`open`)，尽管 system prompt 明确只有 `search`

**根因分析:**
- 模型认为仅靠搜索摘要信息不够充分（没有 visit 工具读全文）
- Mimo-v2.5-pro 的 tool-use 遵循性不够强，会自造工具名
- 缺乏"信息足够时主动停止"的判断能力

**临时修复:**
- 在最后 2 步撤掉 tools 定义，强制模型输出最终答案
- 在 system prompt 中强调"8-10 次搜索后必须汇总输出"

### 3. 代码 Bug

| Bug | 表现 | 修复 |
|-----|------|------|
| execute_tool KeyError | 模型传参格式异常 (`visit` 缺 `url` 字段) 导致崩溃 | 改用 `.get()` + 友好错误提示 |
| stats 全零 | Serper 超时异常被外层 try/except 捕获，stats 未累加 | 异常前的 stats 已正确记录 |
| 未知工具无提示 | 模型调用 `open` 等不存在工具，返回不明确 | 返回明确错误 + 可用工具列表 |

## 消耗数据

### 试跑结果 (3题, 仅 search 工具, max_steps=15)

| 指标 | 值 |
|------|-----|
| 总 Serper 调用 | 30 次 |
| 总 input tokens | 23,366 |
| 总 output tokens | 2,337 |
| 每题平均搜索次数 | ~10-15 次 |
| 每题平均 API 调用 | 15 次 |
| 成功输出答案 | 0/3 ❌ |

### 额度估算

| API | 免费额度 | 每题消耗 | 全量(373题)预估 |
|-----|----------|----------|----------------|
| Serper | 2500次/月 | 10-15次搜索 | ~4000-5600次 ❌ 不够 |
| Jina | 100万token/月 | (不可用) | — |

## 后续计划

1. **解决 Jina DNS 问题** — 配代理/改hosts/换用其他网页抓取方式
2. **换用更强模型** — 等 DeepSeek v4 key，对比 agent 行为
3. **优化 prompt** — 让模型更早停止搜索、输出答案
4. **对比 context management 策略** — SAM 论文核心贡献
5. **控制额度消耗** — 先跑 20-50 题子集验证效果

## 文件结构

```
.
├── README.md                  # 本文件 (results目录说明)
├── run_gisa.py                # 评估脚本 (独立，不依赖cabeza库)
├── data/gisa/
│   ├── eval.jsonl             # 373道题目
│   ├── encrypted_question.jsonl  # 题目元数据 (answer_type等)
│   └── answer/                # Gold answers (373个CSV文件)
├── results/
│   └── gisa_mimo_v2.5_pro.jsonl  # 模型输出
└── src/cabeza/                # cabeza 源码 (参考实现)
```

## 参考

- SAM 原始仓库: https://github.com/namespace-ERI/SAM
- Cabeza (重构版): https://github.com/qhjqhj00/cabeza
- GISA 官方: https://github.com/RUC-NLPIR/GISA
