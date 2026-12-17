# easy-agent-trl

> 轻量、框架无关的 Agent 接入层：不重写你的 Agent，就能用 TRL 把它背后的大模型越训越聪明。

[![Status](https://img.shields.io/badge/status-WIP%20%2F%20design--phase-orange)]()
[![Backend](https://img.shields.io/badge/backend-HuggingFace%20TRL-yellow)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()

## 这是什么

现在大家用 LangGraph、OpenAI SDK 或手写 Python 搭出了能调工具的 Agent，但想让背后的大模型通过后训练（微调 / RL）变聪明，通常要把 Agent 逻辑拆掉重写，塞进庞大复杂的 RL 训练框架里。

**easy-agent-trl 只做一件事：把"已有的 Agent"和"TRL 训练"连成一个闭环。**

- ❌ 不再造一个 Agent 框架
- ❌ 不做大而全的分布式 RL 基础设施
- ✅ 只做一个轻量、干净的中间层 + 一个能跑通的训练后端

## 它能干什么（4 步闭环）

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│ 1. 接入 Agent │ → │ 2. 记录轨迹   │ → │ 3. 自动打分   │ → │ 4. TRL 训练  │
│  最少改动接入  │    │  完整记录过程  │    │  规则 / 结果   │    │  对比前后效果  │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
```

1. **接入 Agent**：原有 Agent 代码几乎不用改，按最小协议接入；运行时自动记录模型输入输出、工具调用、任务结果，形成完整轨迹（Trajectory）。
2. **给表现打分**：按用户定义的 Reward 打分——任务结果对错、规则校验、（扩展）模型评审。
3. **喂给 TRL 训练**：把"轨迹 + 得分"自动转换成 TRL 训练数据，跑通具体训练流程。v0.1 先支持一种算法：**Offline RFT / Rejection Sampling SFT**。
4. **对比训练前后**：内置端到端示例，训练前测一次、训练后测一次，用数据证明 Agent 确实变强了。

## 设计边界（v0.1）

| 项 | 边界 |
|---|---|
| 训练后端 | 只用 Hugging Face **TRL**（v0.1：`SFTTrainer` + Rejection Sampling） |
| 接入对象 | 能记录**模型输入输出、工具调用、任务结果**的 Agent（基于 OpenAI 兼容接口的最小协议） |
| 模型 | **纯本地开源模型**，零 API Token。开发/联调用 `Qwen2.5-Coder-1.5B-Instruct`，训练在服务器上跑 |
| Reward | 初版以**规则 / 结果验证**为主（确定性、免费、可复现）；LLM-as-a-Judge 留作扩展 |
| Loss Mask | 多轮对话只对 assistant 产生的 token 计算 loss，工具返回不进 loss |

## 目录

- [docs/DESIGN_V0_1.md](docs/DESIGN_V0_1.md) —— v0.1 架构草案（目标、模块边界、最小接入协议、数据模型、路线图）

## 路线图

- [ ] **v0.1**：最小接入协议 + Trajectory 数据模型 + 规则 Reward + TRL SFT 闭环 + 1 个端到端示例
- [ ] **v0.2**：更多 Agent 适配器（LangGraph / OpenAI SDK 包装）、更多 Reward 类型
- [ ] **v0.3**：在线 RL（TRL `GRPOTrainer`）

## License

MIT
