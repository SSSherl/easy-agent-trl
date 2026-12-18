# easy-agent-trl · v0.1 架构设计

> 状态：设计定稿（v0.1） · 更新日期：2026-12-17
>
> 阅读提示：本文档假设你是一名疲惫的工程师。每个概念第一次出现时都有一句人话解释；
> 所有"为什么这么设计"都给出理由；有争议的地方明确标注。

---

## 0. TL;DR

我们要做的是：**让已有的 Agent 不改代码（或改几行），就能把"干活过程"录下来，
打分后喂给 TRL 训练，让模型变强，再用同一套题验证效果。**

- 不做 Agent 框架，不做分布式 RL 基础设施
- v0.1 只做一条训练路线：离线 SFT（拿高分轨迹做微调）
- 纯本地模型，零 API token；开发联调用 Qwen2.5-Coder-1.5B，训练在服务器

---

## 1. 问题定义

现有 Agent（LangGraph / OpenAI SDK / 手写 Python）会犯错：调错工具、参数填错、绕弯路。
想让背后的模型通过后训练变聪明，通常要把 Agent 逻辑拆掉塞进重型 RL 框架。

我们的方案是一条四步流水线：

```
录音 → 打分 → 培训 → 考试
(记录轨迹)  (reward)  (TRL 训练)  (前后对比)
```

这条流水线已被 Microsoft Agent Lightning 和 OpenPipe ART 验证可行；
我们做的是**单机单卡、零 API 费用的轻量版**（定位差异见 §9）。

---

## 2. 总体架构

```
┌─────────────────────────── 用户侧（已有 Agent） ───────────────────────────┐
│                                                                           │
│   你的 Agent（逻辑一行不改）                                                 │
│        │  LLM 请求指向：本地代理（方式A）或 包装后的 client（方式B）              │
│        ▼                                                                  │
└────────┼──────────────────────────────────────────────────────────────────┘
         │
┌────────▼────────────────────── easy-agent-trl ────────────────────────────┐
│                                                                           │
│  ① 接入层                                                                 │
│     proxy.py    OpenAI 兼容代理：转发 + 录音（方式A）                          │
│     runner.py   AgentRunner：跑任务 + 收轨迹（方式B）                         │
│     collector.py 按 rollout_id 聚合记录 → Trajectory                         │
│                                                                           │
│  ② 数据层                                                                 │
│     types.py    Task / Turn / Trajectory / Reward（全项目唯一数据定义）        │
│     reward/     规则打分（v0.1）；LLM 评审留插槽（v0.2）                       │
│                                                                           │
│  ③ 训练层（TRL Backend）                                                    │
│     filter.py   Rejection Sampling：留下高分轨迹，扔掉低分                     │
│     to_sft.py   轨迹 → 训练样本（手工 loss mask）                             │
│     trainer.py  SFTTrainer + LoRA，一条命令启动                               │
│                                                                           │
│  ④ 评估层                                                                 │
│     evaluate.py 同一批任务，训练前/后各跑一次 → 成功率对比表                     │
└───────────────────────────────────────────────────────────────────────────┘
```

工作流显式分成两步（借鉴 ART 的 gather / train 划分）：

- **gather_step**：跑一批任务，产出轨迹文件（JSONL）
- **train_step**：读轨迹 → 打分 → 过滤 → 转数据集 → 训练 → 导出权重

两步解耦的好处：今天离线 SFT，以后换在线 GRPO（v0.3），采集侧代码不用动。

---

## 3. 核心概念（人话定义）

| 概念 | 人话解释 |
|---|---|
| **Task** | 一道题。包含输入、可选标准答案（ground_truth）、元数据 |
| **Rollout** | Agent 对一道题的一次完整执行。同一次训练里，一道题可以跑多次（采多条轨迹） |
| **Turn** | 一次 LLM 调用 = 一个回合。记录模型看到了什么、说了什么、触发了哪些工具、工具回了什么 |
| **Trajectory** | 一场录音。一个 rollout 的所有 Turn 按顺序拼起来 + 最终答案 + 成败状态 |
| **Reward** | 一个分数（float）+ 明细（dict）。由 RewardFn 对 Trajectory 打出 |

关键设计决定：

1. **Turn 以 LLM 调用为原子**，工具返回挂在触发它的那一轮后面。
   → 转 TRL 数据时天然知道：模型自己说的话进 loss，环境返回的不进。
2. **Trajectory 是唯一数据格式**，SFT（v0.1）和在线 RL（v0.3）共用。
   → 借鉴 ART：它的 SFT 和 GRPO 就是用同一套 Trajectory，验证了这条路走得通。
   → v0.1 不做任何"只对 SFT 友好"的简化，防止以后推翻。
3. **轨迹里预留 token_ids / logprobs 字段（可选）**。
   → 原因见 §7.4（重切词漂移），v0.1 可以不填，但字段从第一天就存在。

---

## 4. 接入方式

两种方式并存，共享同一套 Trajectory。用户按口味选。

### 4.1 方式 A：本地代理（推荐给"一行都不想改"的用户）

原理：你的 Agent 打给模型的电话，改走我们提供的"总机"。总机一边转发一边录音。

```
Agent ──(base_url=http://localhost:8000)──▶ easyagent proxy ──转发──▶ vLLM/Ollama
                                                │
                                                └─ 记录每对请求/响应 → collector
```

- 用户侧唯一改动：把 `base_url` 指向本地代理。启动方式：`python -m easyagent.proxy --port 8000`
- **rollout_id 放在 URL 路径里**（借鉴 Agent Lightning；有些 SDK 不方便加自定义 header）：

  ```
  POST /proxy/rollout/{rollout_id}/v1/chat/completions
  ```

  同时兼容 header `X-Rollout-Id` 作为后备。
- 代理只做三件事：**透传、记录、按 rollout_id 聚合落盘**。不改请求体。
- 轨迹结束判定：Agent 调 `POST /rollout/{rollout_id}/finish`（带 final_output 和 status），
  或超时自动封存。
- **v0.1 只支持非流式**。流式截获复杂度高，留到后续版本（见 §11 风险）。

### 4.2 方式 B：Python SDK（推荐给想精确控制记录的用户）

借鉴 ART 的 API 人体工学：**Trajectory 对象直接交到用户手里**，而不是让用户到处埋点。

```python
from easyagent import Runner

runner = Runner(agent=my_existing_agent_fn)   # 包一层，不改 agent 内部
traj = runner.run(task)                        # 返回 Trajectory 对象
# traj 里已自动记录所有 LLM 调用与工具结果（通过包装 OpenAI client 实现）
```

底层协议（留给不走 OpenAI 接口的 Agent）：

```python
class AgentAdapter(Protocol):
    def setup(self, task: Task, ctx: RunContext) -> None: ...
    def run(self, task: Task, ctx: RunContext) -> AgentResult: ...
    def teardown(self) -> None: ...
```

`ctx.tracer` 提供 `record_llm_call()` / `record_tool_call()`。

两种方式对比：

| | 方式 A（代理） | 方式 B（SDK） |
|---|---|---|
| 用户改动 | 1 行配置 | 几行代码 |
| 额外进程 | 需要（常驻代理） | 不需要 |
| 框架兼容 | 任何走 OpenAI 接口的 | Python 写的都行 |
| 调试难度 | 记录在服务端，排查稍绕 | 对象在手边，直观 |

---

## 5. 数据模型（types.py，全项目唯一事实来源）

```python
class ToolCall(BaseModel):
    call_id: str
    name: str
    arguments: dict

class ToolResult(BaseModel):
    call_id: str
    name: str
    content: str
    is_error: bool = False

class Turn(BaseModel):
    request_messages: list[dict]     # 本轮完整上下文（system / 历史 / 工具返回）
    tools: list[dict] | None         # 本轮可见的工具定义
    response_message: dict           # 模型输出（content + tool_calls）
    tool_results: list[ToolResult] = []
    # v0.3 在线 RL 用，v0.1 可为空：
    prompt_token_ids: list[int] | None = None
    response_token_ids: list[int] | None = None

class Reward(BaseModel):
    score: float                     # 主分，任务成败 / 规则得分
    details: dict = {}               # 过程指标 + 分项得分（见 §6.2）

class Trajectory(BaseModel):
    task_id: str
    rollout_id: str                  # 全局唯一；一道题跑 N 次就有 N 个
    turns: list[Turn]
    final_output: str | None
    status: Literal["success", "failed", "error", "timeout"]
    reward: Reward | None = None

class Task(BaseModel):
    id: str
    input: Any                       # 用户输入（自然语言指令等）
    ground_truth: Any | None = None  # 有标准答案的任务填这个
    metadata: dict = {}
```

- 序列化用 **pydantic v2**：校验 + JSON 互转都顺手，落盘格式是 JSONL（每行一条 Trajectory）。
- 自定义事件（append-only 语义，借鉴 AGL）：Trajectory 上留 `events: list[dict]`，
  v0.1 至少两类对齐 AGL 最小集——`model_request`（自动记）与 `reward`（结束时记）。

---

## 6. Reward 设计

### 6.1 总原则（定案）

> **能跑程序验证的任务用死规则；开放任务才用 LLM 评审。**

- "像不像 RL"与谁来打分无关——RL 只关心"分数信号去更新策略"，分数来源不重要。
- 打分人只看四条：准不准、稳不稳、贵不贵、能不能被钻空子。

| | 死规则（程序验证） | LLM 评审 |
|---|---|---|
| 准确性 | 100%（答案对就是对） | 有噪声，同份答卷两次打分可能不同 |
| 稳定性 | 确定、可复现 | 有偏好（偏爱长答案、措辞） |
| 成本 | 零 | 占一张卡（且本地小模型评审能力不足） |
| 抗作弊 | 钻不了空子 | **可被钻**：模型可能学会讨好评委而非做对题 |

行业实证：Agent Lightning 训编程 Agent 的 reward 就是"仓库测试跑没跑过"（本质是死规则）；
Claude Cookbook 的 tool evaluation 例子，最终得分也是 `actual == expected` 纯字符串精确匹配。
LLM 评审（如 ART 的 RULER）只在"没有标准答案"的场景才上。

**结论：v0.1 只实现死规则；LLM-as-a-Judge 留插槽给 v0.2 的开放任务，
文档中注明其噪声与被钻空子的风险。**

### 6.2 主分与过程指标（借鉴 Claude Cookbook）

- **主分**（`score`）：任务成败。SQL demo = 最终查询结果与 ground_truth 一致得 1，否则 0。
- **过程指标**（进 `details`，不影响主分）：
  - `tool_call_count`：调了几次工具
  - `retry_count`：重试了几次（工具报错后又调的次数）
  - `duration`：总耗时
- 价值：做对一道题可能用 1 步也可能用 8 步。只看对错区分不出这两种"对"；
  记录过程指标既便于诊断 Agent 笨在哪，也给以后"高效完成加细水长流的小分"留了数据基础。

### 6.3 最终输出约定（借鉴 Claude Cookbook 的信封技巧）

Agent 最终回答常混着解释文字（"我算了三步……所以答案是 4.46"），
死规则做字符串比对会被冤枉判错。对策：

- 任务提示词里约定：最终答案放进 `<response>...</response>` 标签
- 打分程序用正则抠出标签内内容；**抠不到直接判 0**（解析失败 = 失败，不宽容）
- SQL demo 同理：最终答案 + 执行结果都走结构化通道比对

### 6.4 v0.1 内置 RewardFn

| 名称 | 逻辑 |
|---|---|
| `exact_match` | final_output 与 ground_truth 精确匹配（归一化后） |
| `sql_result_match` | 执行轨迹里的最终 SQL，结果集与 ground_truth 顺序无关比对 |

---

## 7. TRL Backend（v0.1 锁定离线 SFT / RFT）

### 7.1 流程

```
轨迹 JSONL → 打分 → Rejection Sampling 过滤 → 转 SFT 数据集 → SFTTrainer(LoRA) → 合并权重 → 导出
```

- **Rejection Sampling 规则**：每任务采 N 条（默认 N=4，温度 > 0）→ 按 reward 排序 →
  保留达到阈值的；若全都低于阈值，保留 top-1（保证没有任务被整组丢掉）。
- **LoRA/QLoRA**：1.5B~7B 模型单卡可跑；训练完合并权重导出，推理侧无需装 peft。

### 7.2 Loss mask（多轮对话最关键的坑）

**决定：手工构造 labels，不依赖 TRL 的 `assistant_only_loss`。**

原因：`assistant_only_loss` 要求 chat template 里有 `{% generation %}` 标记，
Qwen2.5 官方模板没有，强行改模板引入新变量。

做法：把 `turns` 展平成完整对话 → tokenizer 编码 → **手工把所有非 assistant 段的
labels 置 -100**（system、user、tool 消息全部 mask）。模型只学"自己说的话"，
工具返回只当上下文。约 100 行编码逻辑，自己维护，换取完全可控。

### 7.3 采样数默认值

N=4（1.5B 模型 + 服务器单卡可承受）。过滤策略默认"阈值全留，无则留 top1"，两者皆可配。

### 7.4 重切词漂移（Retokenization Drift）——从 Agent Lightning 吸收的最重要经验

问题：OpenAI 接口只吐字符串。训练时要重新 tokenize，而"先拆成字再重新切"不保证
还原出相同 token 序列（同一文本生成时是 `H+AVING`，重切可能变 `HAV+ING`）。
tool_calls 的 JSON 解析-再渲染还会引入空格/格式差异，甚至自动"纠错"掩盖模型真实错误。

后果：训练优化的不是模型实际采样的序列 → 隐性 off-policy → RL 曲线不稳。

对策（v0.1 就落实）：

1. **记录侧尽量存 token IDs**：后端是 vLLM ≥ 0.10.2 时，请求带 `return_token_ids: true`，
   响应里的 `prompt_token_ids` / `token_ids` 直接存进 Turn 的预留字段；文本只是 fallback。
2. **合并规则**：相邻两次 LLM 调用，**只有 token 历史严格连续时才合并成一条训练样本**，
   否则切段。转换层照抄 AGL 的这条规则。
3. v0.1 是离线 SFT，本来就是 off-policy，对漂移容忍度高；这套机制主要为 v0.3 在线 RL 打底。

---

## 8. 评估

`evaluate(model, tasks) -> {success_rate, per_task_detail}`

- 任务集固定存 `examples/sqlite_agent/tasks.jsonl`（20~50 题不重样）
- 训练前（base 模型）与训练后（合并 LoRA 后）**跑同一份任务集**
- 报告除成功率外，附上 `details` 里的过程指标对比（平均工具调用次数等）
- 目标产出：README 里一张真实的对比表（例如 45% → 78%）

### 端到端 Demo：SQLite 查表问答 Agent

- 工具：`list_tables` / `get_schema` / `run_sql`
- 流程：看表结构 → 写 SQL → 执行 → 按信封约定输出答案
- Reward：`sql_result_match`（顺序无关比对）+ 过程指标
- 模型：`Qwen2.5-Coder-1.5B-Instruct`（原生支持 tool calling，训练前明显会犯错，
  训练后提升肉眼可见——这正是 demo 需要的）

---

## 9. 与相关工作的关系（防"重复造轮子"）

| | Agent Lightning | ART | easy-agent-trl（我们） |
|---|---|---|---|
| 接入 | URL 路径代理，零改动 | SDK 包装 client | 两种都做，协议对齐两者 |
| 算法 | 在线 RL（verl + GRPO） | 在线 GRPO（Unsloth + LoRA） | **离线 SFT/RFT（TRL）**，v0.3 才上 GRPO |
| 基建 | verl + vLLM + K8s | 自家 server / Serverless 服务 | 单机 TRL + transformers，零外部服务 |
| 目标用户 | 有集群的团队 | 愿意装其客户端的团队 | 个人开发者 / 消费级显卡 |

- 我们的生存空间：**两者都没覆盖的低门槛区间**（离线起步、单机、零 API 费用）。
- 协议设计刻意向两者靠拢（rollout_id 进 URL、事件流语义、Trajectory 一等公民），
  将来用户想升级到 AGL/ART，概念能平滑迁移。

---

## 10. 里程碑与测试分层

| 里程碑 | 内容 | 验收标准 |
|---|---|---|
| M1 | types.py + reward/（rules.py） | 单测全绿，不依赖任何模型 |
| M2 | collector + runner（方式B）+ JSONL 落盘 | Mock agent 跑通采集，单测覆盖 |
| M3 | to_sft.py + filter.py + trainer.py | Tiny 随机权重模型跑通 1~2 个训练 step |
| M4 | 1.5B 联调：gather + evaluate 脚本 | 本地出训练前评测报告 |
| M5 | 服务器真训练 + 前后对比 | README 出对比表 |
| v0.2 | 方式A 代理、llm_judge 插槽 | — |
| v0.3 | TRL GRPOTrainer 在线 RL | — |

测试分层：

- **单测**：数据模型、Reward、轨迹→数据集转换（无模型依赖，本地秒跑）
- **烟雾测试**：Tiny 随机权重模型全链路（秒级，防"架构对了但拼装错了"）
- **端到端**：服务器真训练一次

环境分工：本地（Windows）开发联调；服务器（GPU）真训练出数据。

---

## 11. 风险与待定项

| 风险 | 对策 |
|---|---|
| 代理流式（stream）截获复杂 | v0.1 只支持非流式，文档明示 |
| 各框架 tool_calls 格式差异 | 转换层统一归一化为 ToolCall/ToolResult |
| TRL 版本 API 变动快 | requirements 锁定版本区间 |
| 手工 loss mask 有 bug | 单测里用 tokenizer 逐 token 断言 mask 边界 |
| 1.5B 模型 demo 不出提升 | 备选任务：计算器多步推理；或换 3B 模型 |

---

## 12. 设计决定变更记录

| 日期 | 决定 | 来源 |
|---|---|---|
| 2026-12-17 | rollout_id 放 URL 路径，header 兼容 | Agent Lightning |
| 2026-12-17 | Trajectory 增加 append-only events（model_request / reward） | Agent Lightning |
| 2026-12-17 | 记录侧尽量存 token IDs；token 连续才合并样本 | Agent Lightning（vLLM 博客） |
| 2026-12-17 | SDK 模式下 Trajectory 对象直接交给用户持有 | ART |
| 2026-12-17 | gather / train 显式两步 | ART |
| 2026-12-17 | SFT 与 RL 共用同一 Trajectory 格式 | ART |
| 2026-12-17 | 死规则优先；LLM 评审只留插槽并注明风险 | 用户定则 + 业界实证 |
| 2026-12-17 | reward.details 记过程指标（调用数/重试/耗时） | Claude Cookbook tool evaluation |
| 2026-12-17 | 最终输出用 `<response>` 信封约定，解析失败判 0 | Claude Cookbook tool evaluation |
