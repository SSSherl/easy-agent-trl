# easy-agent-trl

> 轻量、框架无关的 Agent 接入层：不重写你的 Agent，就能把它背后的大模型接入 TRL 后训练闭环。

[![Tests](https://img.shields.io/badge/tests-79%20passed-brightgreen)]()
[![Backend](https://img.shields.io/badge/backend-HuggingFace%20TRL-yellow)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()
[![Status](https://img.shields.io/badge/status-M1--M4%20done%2C%20M5%20pending-orange)]()

## 这是什么（一段话）

你的 Agent（LangGraph / OpenAI SDK / 手写循环都行）干活会犯错。想让背后的模型变聪明，
通常要把 Agent 拆掉塞进重型 RL 框架。**easy-agent-trl 不碰你的 Agent 逻辑**：它把 Agent 的
干活过程录下来、按规则打分、转成 TRL 训练数据、跑 LoRA 微调，再用同一套题验证效果。
流水线（录音 → 打分 → 培训 → 考试）已被 Microsoft Agent Lightning 和 OpenPipe ART 验证；
我们做的是**单机单卡、零 API 费用、纯本地模型**的轻量版。

```
┌─────────────────────────── 你的 Agent（逻辑不改） ───────────────────────────┐
│   方式A: base_url 指向录音代理      方式B: SDK 包一层 client                  │
└──────────────────────────────┬───────────────────────────────────────────────┘
                               ▼
  ① 接入层(录音)  →  ② 打分(规则)  →  ③ TRL SFT(LoRA)  →  ④ 前后对比评测
     collector.py      reward/rules.py     backend/train.py     eval_gather.py
```

## 快速开始

```bash
# 1. 安装（开发环境）
uv sync --extra dev          # 或 pip install -e ".[dev]"

# 2. 跑测试（无需 GPU，无需模型）
uv run pytest                # 79 个测试

# 3. 跑 SQLite demo 评测（需要任意 OpenAI 兼容模型端点）
uv run python examples/sqlite_agent/setup_data.py
uv run python examples/sqlite_agent/eval_gather.py \
    --base-url http://localhost:11434/v1 --api-key ollama --model qwen2.5-coder:1.5b

# 4. 采集训练数据（同上，但每题采多条轨迹并打分）

# 5. 训练（GPU 服务器上）
uv sync --extra gpu
uv run python -m easyagent.backend.train \
    --trajectories traj.jsonl --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
    --output ./checkpoints --epochs 2

# 6. 对比训练前后
uv run python examples/sqlite_agent/compare.py \
    --before eval_before.jsonl --after eval_after.jsonl
```

## 两种接入方式

### 方式 A：录音代理（近零改动）

```bash
pip install easy-agent-trl
python -m easyagent.proxy --port 8000 --upstream http://localhost:11434/v1
```

```python
client = OpenAI(base_url="http://localhost:8000/proxy/rollout/<rollout_id>/v1")
# 之后所有调用自动录音；结束时 POST /rollout/<rollout_id>/finish 封存轨迹
```

### 方式 B：Python SDK（推荐，最直观）

```python
from easyagent.adapter import Runner

runner = Runner(agent=my_agent, client=openai_client, trajectory_path="traj.jsonl")
trajectories = runner.gather(tasks)      # 自动录音 + 落盘，Agent 逻辑零改动
```

Agent 就是一个普通函数 `def my_agent(task, ctx) -> str`：用 `ctx.client`
调模型（自动录音），用 `ctx.collector.attach_tool_results(...)` 挂工具结果。
完整示例见 [`examples/sqlite_agent/agent.py`](examples/sqlite_agent/agent.py)（约 60 行）。

## 核心设计

| 决定 | 理由 | 来源 |
|---|---|---|
| 打分用死规则，不用 AI 评委 | 确定、免费、防作弊；有标准答案的任务业界都这么干（AGL 用测试通过率，Claude Cookbook 用精确匹配） | 定案 |
| LLM 评审只留插槽（v0.2） | 评审有噪声、可被钻空子，只配开放任务 | 定案 |
| 手工 loss mask，不用 TRL assistant_only_loss | Qwen 模板无 `{% generation %}` 标记；前缀差分法对任何模板都稳 | 设计 |
| 轨迹预留 token_ids 字段 | 防"重切词漂移"（文本重新 tokenize 不保证还原同一序列），在线 RL 的命门 | Agent Lightning |
| rollout_id 放 URL 路径 | 有些 SDK 加不了自定义 header | Agent Lightning |
| SFT 与 RL 共用同一 Trajectory 格式 | v0.1 做 SFT 不堵死 v0.3 GRPO 的路 | ART |
| 高分轨迹过滤 + 保底 top1 | 没任务会被整组丢掉；难题也有"最不坏的样本"可学 | 定案 |

详细版：[`docs/DESIGN_V0_1.md`](docs/DESIGN_V0_1.md)（含完整理由、人话解释、决策记录）。

## 项目结构

```
easyagent/
├── types.py            # Task/Turn/Trajectory/Reward（唯一数据定义）
├── collector.py        # TraceCollector：LLM调用+工具结果 → 轨迹
├── storage.py          # JSONL 读写
├── answer.py           # <response> 信封解析（缺信封=失败，不宽容）
├── adapter/
│   ├── openai_client.py  # 方式B：包装 OpenAI client 自动录音
│   ├── runner.py         # 跑任务+采轨迹+落盘
│   └── proxy.py          # 方式A：录音代理（URL 路径 rollout_id）
├── reward/
│   └── rules.py        # exact_match / sql_result_match + 过程指标
└── backend/
    ├── flatten.py      # 多轮轨迹 → 一份对话（尾部去重）
    ├── to_sft.py       # 编码 + 手工 assistant-only loss mask
    ├── filter.py       # Rejection Sampling（阈值/top-k/保底）
    └── train.py        # TRL SFTTrainer + LoRA 一条命令
examples/sqlite_agent/  # 端到端 demo：20 题 SQL 问答
tests/                  # 79 个测试（含 Tiny 模型真训练烟雾测试）
```

## 与相关工作的定位

| | Agent Lightning | ART | easy-agent-trl |
|---|---|---|---|
| 接入 | URL 代理，零改动 | SDK 包装 | 两种都有 |
| 算法 | 在线 GRPO (verl) | 在线 GRPO (Unsloth) | **离线 SFT (TRL)** |
| 基建 | K8s 级 | 自家 server | 单机单卡 |
| 适合 | 有集群的团队 | 绑定其平台 | 个人开发者 / 消费级卡 |

## 当前状态

- [x] **M1** 数据模型 + 规则打分（42 tests）
- [x] **M2** 录音机 + SDK 接入 + JSONL（61 tests）
- [x] **M3** TRL SFT 后端，Tiny 模型真跑通训练 step（79 tests）
- [x] **M4** SQLite demo + 真模型端到端评测（Standard 基线 20/20）
- [x] 代理模式（方式A）+ 训练前后对比工具
- [ ] **M5** 服务器真训练：1.5B 模型训练前后对比表（待服务器）

## License

MIT
