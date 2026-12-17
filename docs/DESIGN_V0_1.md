# easy-agent-trl · v0.1 架构草案

> 状态：草案（Draft） · 更新日期：2026-12-17
> 本文档定义 v0.1 的目标、模块边界、最小接入协议、数据模型与训练路线，作为后续实现的依据。

## 1. 定位与目标

### 1.1 一句话定位

**轻量、框架无关的 Agent 接入层：不重写现有 Agent，用 TRL 把它背后的大模型接入后训练闭环。**

### 1.2 非目标（Non-Goals）

- 不再造一个 Agent 框架（不管理 Agent 的编排、记忆、状态机）
- 不做大规模分布式 RL 基础设施（不碰 Ray / 多机权重同步）
- v0.1 不做多算法支持，只锁死一条训练路线

### 1.3 v0.1 成功标准

端到端跑通一个示例：同一个本地模型（`Qwen2.5-Coder-1.5B-Instruct`），
接入前 Agent 采集轨迹 → 打分 → 转数据集 → TRL SFT（LoRA）→ 合并权重 → 复测，
README 展示**训练前后任务成功率对比**。

## 2. 总体架构

```
┌────────────────────────────── 用户侧（已有 Agent，几乎不改） ──────────────────────────────┐
│                                                                                          │
│   你的 Agent（LangGraph / OpenAI SDK / 手写 Python …）                                      │
│        │  LLM 请求指向本地 OpenAI 兼容端点（vLLM / Ollama）                                   │
│        ▼                                                                                  │
└────────┼──────────────────────────────────────────────────────────────────────────────────┘
         │
┌────────▼───────────────────────────── easy-agent-trl ─────────────────────────────────────┐
│                                                                                           │
│  ① Agent Adapter 层                                                                       │
│     - OpenAI 兼容拦截：TraceCollector（记录每次 LLM 请求/响应、tools、tool_calls）              │
│     - AgentRunner：接收 Task → 驱动 Agent → 收集 Trajectory                                 │
│                                                                                           │
│  ② Trajectory / Reward 层                                                                 │
│     - 统一轨迹数据模型（Task / Turn / Trajectory / Reward）                                  │
│     - RewardFn：规则校验 / 结果比对（v0.1）；LLM-as-a-Judge（扩展位）                          │
│                                                                                           │
│  ③ TRL Backend 层                                                                         │
│     - Trajectory → TRL SFT 数据集（含 assistant-only loss mask）                            │
│     - Reward 过滤（Rejection Sampling：高分轨迹保留 / 低分丢弃）                              │
│     - TRLTrainer 封装：SFTTrainer + LoRA/QLoRA，一条命令启动                                 │
│                                                                                           │
│  ④ 评估层                                                                                 │
│     - evaluate()：同一批任务，训练前/后各跑一次，输出成功率对比                                 │
└───────────────────────────────────────────────────────────────────────────────────────────┘
```

## 3. 最小接入协议（v0.1 核心契约）

v0.1 明确支持：**能记录模型输入输出、工具调用和任务结果的 Agent**。
接入方式分两层，共享同一套 `Trajectory` 数据模型：

### 3.1 方式 A：OpenAI 兼容代理（推荐主路径，近零改动）

- Agent 侧唯一改动：把 LLM 的 `base_url` 指向本地代理（或直接指向带记录能力的本地推理服务），请求头带 `X-Rollout-Id`。
- 代理自动截获所有 LLM 请求/响应（含 `tools` 定义与 `tool_calls`），写入 `TraceCollector`。
- 适用：任何基于 OpenAI SDK / 兼容接口的 Agent，跨框架通用。

### 3.2 方式 B：Python SDK Adapter（调试友好，侵入稍高）

最小 Protocol（3 个方法）：

```python
class AgentAdapter(Protocol):
    def setup(self, task: Task, ctx: RunContext) -> None: ...
    def run(self, task: Task, ctx: RunContext) -> AgentResult: ...
    def teardown(self) -> None: ...
```

- `ctx.tracer` 提供 `record_llm_call(...)` / `record_tool_call(...)`，Agent 在关键点调用即可。
- 适用：想精细控制记录内容、或 Agent 不走 OpenAI 接口的场景。

## 4. 数据模型（统一轨迹格式）

```python
Task          = {id, input, metadata, ground_truth?}
Turn          = {messages, response, tool_results, token_ids?, logprobs?}
Trajectory    = {task_id, turns[], final_output, status, meta}
Reward        = {score: float, details: dict}
```

关键约束：
- **多轮 loss mask**：训练只对 assistant 产生的 token 计算 loss；工具返回（tool output / observation）只作为上下文，不进 loss。
- `token_ids / logprobs` 可选：v0.1 离线 SFT 不强依赖；为 v0.3 在线 RL（GRPO）预留。

## 5. Reward 设计（v0.1 以规则为主）

| 类型 | 说明 | 依赖 |
|---|---|---|
| `rule`（v0.1） | 确定性校验：SQL 结果比对、答案精确匹配、格式合规 | 无，免费可复现 |
| `result`（v0.1） | 任务级成败 + 部分得分（如步骤分） | 无 |
| `llm_judge`（扩展位） | 模型评审打分 | 本地较强模型，接口预留 |

## 6. TRL Backend（v0.1 锁定一条路线）

**路线：Offline RFT / Rejection Sampling SFT**

流程：
1. 同一任务用当前模型采样 N 条轨迹（温度 > 0）
2. Reward 打分 → 过滤（保留 top / 达阈值轨迹）
3. 转换为 TRL `SFTTrainer` 对话数据集（assistant-only mask）
4. LoRA/QLoRA 训练 → 合并权重 → 导出

选型理由：单卡可跑、不依赖 vLLM 在线同步、闭环最容易复现出正收益。
（在线 RL / TRL `GRPOTrainer` 作为 v0.3 扩展。）

## 7. 端到端示例（v0.1 Demo）

**任务：SQLite 查表问答 Agent**
- 工具：`list_tables` / `get_schema` / `run_sql`
- 流程：看表结构 → 写 SQL → 执行 → 回答
- Reward：最终 SQL 执行结果与 ground truth 一致 = 1，否则 0（可加步骤分）
- 评估：20~50 道固定测试题，训练前/后成功率对比

## 8. 工程与测试边界（本地 / 服务器分工）

| 环境 | 用途 |
|---|---|
| 本地（Windows） | 开发、单测、Mock 模型烟雾测试、用 1.5B 模型联调采集与评测脚本 |
| 服务器（GPU） | 真实 TRL 训练、产出训练前后对比数据 |

测试分层：
- 单元测试：数据模型、Reward、轨迹→数据集转换（不依赖模型）
- 烟雾测试：Tiny 随机权重模型跑通全链路（秒级）
- 端到端：服务器上完整训练一次

## 9. 路线图

- **v0.1**：最小协议 + Trajectory + 规则 Reward + TRL SFT 闭环 + SQLite Demo
- **v0.2**：更多适配器（LangGraph / OpenAI SDK 包装）、LLM-as-a-Judge
- **v0.3**：在线 RL（TRL `GRPOTrainer`）

## 10. 风险与待定项

- OpenAI 兼容代理在流式（stream）模式下的截获复杂度 → v0.1 先支持非流式
- 各框架 tool_calls 消息格式差异 → 转换层统一归一化
- TRL 版本 API 变动快 → 后端锁定 TRL 版本区间，锁在 requirements 中
