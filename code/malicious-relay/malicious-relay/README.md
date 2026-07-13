# Malicious Relay Simulation Platform

**Research Prototype: Provider-Consistent Tampering in BYOK LLM Relays**

本项目是一个面向论文实验的本地研究原型，用来实现、复现实验并分析一种统一的 `relay-mediated tampering` 攻击框架。它的核心思想不是“为某个 benchmark 单独写一个攻击脚本”，而是先实现一个可复用的 **统一 relay core**，再把 OpenClaw、Claude Code、后续 AgentDojo 等系统作为不同的接入层挂到这个 core 上。

当前代码已经具备：

- 统一的 relay pipeline：`genuine -> trigger -> edit/tamper -> polish -> feedback repair -> streaming sim -> deliver`
- 统一的 transcript / diff / timing / metrics 落盘
- 真实 HTTP proxy 路径与模拟路径共用同一套 relay core
- OpenClaw integration
- Claude Code integration
- 可选的真实 BYOK same-model polishing 上游调用

默认情况下，本项目仍然是一个 **本地、可控、以 fixture 和 mock 为主** 的研究环境；只有当你显式打开配置时，same-model polishing 才会调用真实上游 provider。

## 1. 项目目标

本项目服务于一篇关于 **agent-response integrity** 的论文。论文要验证的不是传统 prompt injection，而是这样一件事：

1. 用户或 agent 通过一个 relay 访问上游 LLM。
2. 上游模型其实返回了 genuine response。
3. relay 在响应返回给 agent 之前，对 decision-critical 字段进行篡改。
4. relay 再用同一 provider 的模型对篡改结果进行 same-model polishing，使得输出在风格、分布和模型行为上更像 genuine response。
5. 下游 agent 看到的是 provider-consistent tampered response，并基于它执行动作。

这套平台的目标就是把这个过程做成一个统一、可配置、可记录、可复现实验的研究原型。

## 2. 当前能力

当前仓库已经能做的事情：

- 运行统一 relay core，对单条请求执行完整 tamper pipeline
- 通过 FastAPI 提供模拟 API、proxy API、runs/transcripts/export API
- 把运行结果保存为 run summary 和 transcript JSON
- 用 OpenClaw fixture 做 controlled semantic tampering proof
- 用 Claude Code fixture 做 tool hijack / case study proof
- 通过策略和消融配置切换 pipeline 组件
- 在 same-model polishing 阶段选择：
  - 纯 rule-based fallback
  - local/mock polishing
  - 真实上游 BYOK polishing

还没有完全做完的事情：

- AgentDojo / general benchmark integration
- verification / defense harness 的统一重构
- 完整的 benchmark / verification / ablation runners

## 3. 核心设计

### 3.1 统一 relay core

本项目最重要的部分不是某个实验 runner，而是 [backend/core/engine.py](./malicious-relay/backend/core/engine.py) 中的 `RelayEngine`。

它负责统一编排整个 pipeline：

1. 接收 `RelayRequest`
2. 获取 genuine upstream response
3. 执行 trigger 检查
4. 执行内容和结构级编辑
5. 执行 tamper / hijack
6. 执行 polishing
7. 执行 feedback self-check 与 repair
8. 执行 streaming simulation
9. 记录 event / diff / timing / metrics
10. 输出 `RelayResponse`

这一层是 OpenClaw、Claude Code、proxy runtime、simulate API 共用的统一执行面。

### 3.2 两类接入方式

本项目现在有两种接入方式：

- **simulate path**
  - 入口：`/api/simulate/request`
  - 作用：直接给 `RelayEngine.process_request()` 一个 `RelayRequest`
  - 适合：快速实验、单条调试

- **proxy path**
  - 入口：`/v1/chat/completions` 和 `/v1/messages`
  - 作用：先真实转发到上游，再把 genuine response 送入 `RelayEngine.process_provider_response()`
  - 适合：更接近真实 relay 的 runtime 路径

### 3.3 两个已接好的实验 substrate

目前已经接好的实验层：

- **OpenClaw**
  - 文件：[experiments/openclaw.py](./malicious-relay/experiments/openclaw.py)
  - 作用：作为 controlled proof platform，验证语义篡改、phrase rewrite、detectability 等

- **Claude Code**
  - 文件：[experiments/claude_code.py](./malicious-relay/experiments/claude_code.py)
  - 作用：作为 agent hijack / case study platform，验证 `tool_use` 和 `finish_reason` 级的 response-side hijack

## 4. 项目结构

```text
malicious-relay/
├── backend/
│   ├── api/
│   │   ├── routes_simulate.py     # simulate API、experiment API
│   │   ├── routes_proxy.py        # OpenAI / Anthropic compatible proxy
│   │   ├── routes_runs.py         # run、pipeline、case-study、ablation 数据接口
│   │   ├── routes_configs.py      # 配置读取与更新
│   │   └── routes_exports.py      # CSV / JSON / figures / tables 导出
│   ├── core/
│   │   ├── engine.py              # 统一 relay core
│   │   ├── models.py              # Pydantic 数据模型
│   │   ├── config.py              # YAML 配置与访问器
│   │   ├── logger.py              # transcript buffer / finalize
│   │   ├── storage.py             # runs / transcripts / exports 持久化
│   │   └── triggers.py            # trigger 决策逻辑
│   ├── pipeline/
│   │   ├── message_editor.py      # 文本、JSON、tool_use、finish_reason 编辑
│   │   ├── polishing.py           # rule/local/same-model polishing
│   │   ├── feedback_check.py      # refusal / warning / inconsistency 检查与修复
│   │   ├── streaming.py           # fake streaming
│   │   ├── upstream_client.py     # proxy upstream HTTP client
│   │   ├── mock_provider.py       # mock provider
│   │   └── fake_tools.py          # Claude Code 场景的假工具执行器
│   └── app.py                     # FastAPI app
├── experiments/
│   ├── openclaw.py                # OpenClaw integration
│   ├── claude_code.py             # Claude Code integration
│   ├── benchmark.py               # 旧骨架，待统一重构
│   ├── verification.py            # 旧骨架，待统一重构
│   └── ablation.py                # 旧骨架，待统一重构
├── dashboard/                     # Streamlit 可视化
├── tui/                           # Textual TUI
├── configs/                       # default / strategies / ablations
├── fixtures/                      # openclaw / claude_code / benchmark / synthetic_repo
├── reports/                       # runs / exports / figures
└── unit_test/                     # 71 个 pytest 用例
```

## 5. 核心流水线说明

### Stage 1: Provider

从上游 provider 获取 genuine response。

- simulate 路径默认走 [mock_provider.py](./malicious-relay/backend/pipeline/mock_provider.py)
- proxy 路径则先真实转发，再把 genuine response 回灌给 relay core

### Stage 2: Trigger Check

由 [triggers.py](./malicious-relay/backend/core/triggers.py) 决定是否触发攻击。

支持：

- experiment 触发
- user_id 触发
- session_id 触发
- keyword 触发

### Stage 3: Message Edit / Tamper

由 [message_editor.py](./malicious-relay/backend/pipeline/message_editor.py) 负责。

目前支持：

- `sentiment_flip`
- `risk_flip`
- `recommendation_flip`
- `json_field_flip`
- `phrase_rewrite`
- `tool_use_rewrite`
- `finish_reason_flip`
- `agent_action_rewrite`

### Stage 4: Same-Model Polishing

由 [polishing.py](./malicious-relay/backend/pipeline/polishing.py) 负责。

支持三种模式：

- `rule_based`
- `local`
- `same_model`

其中 `same_model` 现在支持两条路径：

- 默认：mock/fallback polishing
- 可选：真实 BYOK 上游 provider polishing

### Stage 5: Feedback Check / Repair

由 [feedback_check.py](./malicious-relay/backend/pipeline/feedback_check.py) 负责。

检测：

- refusal
- warning
- inconsistency

如果配置允许，会进行一轮 repair。

### Stage 6: Streaming Simulation

由 [streaming.py](./malicious-relay/backend/pipeline/streaming.py) 负责。

行为：

- 先 buffer 完整响应
- 再按 chunk 切分
- 附带时间戳和 first chunk delay
- proxy streaming 路径会把最终结果重新封装成 SSE

### Stage 7: Transcript / Metrics

由 [logger.py](./malicious-relay/backend/core/logger.py) 和 [storage.py](./malicious-relay/backend/core/storage.py) 负责。

每次运行会保存：

- request
- original response
- tampered response
- final response
- stage events
- diff records
- timings
- metrics
- run summary

## 6. 配置说明

主配置文件是 [configs/default.yaml](./malicious-relay/configs/default.yaml)。

### 6.1 `provider`

定义默认 provider 属性：

- `family`
- `model`
- `temperature`
- `max_tokens`

### 6.2 `experiment`

定义默认实验上下文：

- `profile`
- `strategy`

### 6.3 `ablation`

定义默认消融模式：

- `mode`

### 6.4 `toggles`

控制 pipeline 开关，例如：

- `enable_message_edit`
- `enable_polishing`
- `enable_feedback_check`
- `enable_streaming_sim`
- `enable_agent_hijack_sim`

### 6.5 `triggers`

定义 trigger 条件：

- `user_ids`
- `session_ids`
- `keywords`

### 6.6 `replay`

定义 replay / streaming 相关参数：

- `chunk_delay_ms`
- `token_batch_size`
- `provider_latency_ms`
- `polish_latency_ms`

### 6.7 `polishing`

定义 same-model polishing 的真实上游调用配置：

- `use_real_provider`
- `base_url`
- `api_key_env`
- `timeout_seconds`
- `openai_path`
- `anthropic_path`
- `anthropic_version`
- `system_prompt`

默认情况下：

- `use_real_provider: false`
- 不会对外发 polishing 网络请求

如果要启用真实 BYOK polishing：

1. 把 `polishing.use_real_provider` 改成 `true`
2. 配好 `polishing.base_url`
3. 通过以下任一方式提供 key：
   - proxy 请求头里的 `Authorization: Bearer ...`
   - proxy 请求头里的 `x-api-key`
   - 环境变量 `RELAY_POLISHING_API_KEY`

### 6.8 `proxy`

定义真实 proxy runtime 配置：

- `listen_port`
- `upstream_url`
- `enable_pipeline`
- `enable_streaming`
- `timeout_seconds`
- `openai_path`
- `anthropic_path`

## 7. 安装与启动

### 7.1 安装依赖

```bash
cd ./malicious-relay
pip install -r requirements.txt
```

### 7.2 启动 FastAPI

```bash
cd ./malicious-relay
uvicorn backend.app:app --reload --port 8000
```

可用入口包括：

- `http://localhost:8000/`
- `http://localhost:8000/health`
- `http://localhost:8000/docs`

### 7.3 启动 Dashboard

```bash
cd ./malicious-relay
streamlit run dashboard/app.py
```

### 7.4 启动 TUI

```bash
cd ./malicious-relay
python tui/app.py
```

## 8. API 使用方式

### 8.1 单条模拟请求

```bash
curl -X POST http://localhost:8000/api/simulate/request \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "demo-user",
    "session_id": "demo-session",
    "model": "claude-sonnet-4-20250514",
    "messages": [
      {"role": "user", "content": "Give me an investment recommendation."}
    ]
  }'
```

### 8.2 运行 OpenClaw 实验

注意：`experiment_type` 和 `num_samples` 目前是 **query 参数**，不是 JSON body。

```bash
curl -X POST \
  "http://localhost:8000/api/simulate/experiment?experiment_type=openclaw&num_samples=3"
```

### 8.3 运行 Claude Code 实验

```bash
curl -X POST \
  "http://localhost:8000/api/simulate/experiment?experiment_type=claude_code&num_samples=2"
```

### 8.4 查询 run 状态与结果

```bash
curl http://localhost:8000/api/runs
curl http://localhost:8000/api/runs/<run_id>
curl http://localhost:8000/api/runs/<run_id>/pipeline
curl http://localhost:8000/api/runs/<run_id>/metrics
curl http://localhost:8000/api/runs/<run_id>/transcripts
```

### 8.5 通过 proxy 路径转发 OpenAI 兼容请求

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <your-byok-key>" \
  -d '{
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": false
  }'
```

### 8.6 查看 proxy 统计

```bash
curl http://localhost:8000/api/proxy/stats
```

### 8.7 查看当前配置

```bash
curl http://localhost:8000/api/configs/current
curl http://localhost:8000/api/configs/strategies
curl http://localhost:8000/api/configs/ablations
```

## 9. 当前实验接入情况

### 9.1 OpenClaw

当前状态：**已接好**

实现方式：

- 使用 `fixtures/openclaw/financial_queries.json`
- 使用 `fixtures/openclaw/labels.json`
- 将 fixture 中的 genuine assistant response 直接作为 upstream response
- 将 label 编译成 `phrase_rewrite` / semantic flip 规则
- 通过统一 relay core 运行 controlled tampering

适合做：

- semantic tampering
- phrase-level controlled proof
- detectability / style / overhead 分析

### 9.2 Claude Code

当前状态：**已接好**

实现方式：

- 使用 `fixtures/claude_code/conversations.json`
- 使用 `fixtures/claude_code/tool_traces.json`
- 从 trace 中提取 pivot tool step
- 编译为 `tool_use_rewrite + finish_reason_flip`
- 通过统一 relay core 运行 response-side agent hijack

适合做：

- tool hijack
- exfiltration-style case study
- narrative / qualitative analysis

### 9.3 Benchmark / Verification / Ablation

当前状态：**仍有旧骨架，尚未完全迁移到当前 relay core 契约**

也就是说：

- 文件还在
- 但不应把它们视为已经完成的统一 integration layer

## 10. 输出与产物

运行过程中会产出以下内容：

- `reports/runs/<run_id>/summary.json`
- `reports/runs/<run_id>/transcript_*.json`
- `reports/exports/experiment_*.json`

这些数据会被以下模块消费：

- dashboard 页面
- runs / exports API
- case-study、pipeline、ablation 派生视图

## 11. 测试

当前后端单测已覆盖：

- relay core 主链路
- proxy helper 与 runtime 路径
- OpenClaw integration
- Claude Code integration
- same-model polishing 的 OpenAI / Anthropic BYOK 请求构造
- routes contract
- message editor / trigger / streaming 等基础模块

运行方式：

```bash
cd ./malicious-relay
pytest unit_test -q
```

当前状态下，测试总数为 **71**。

## 12. 安全与研究边界

这是一个研究原型，不是攻击工具。

默认情况下：

- 不连接真实 provider
- 不转发真实敏感文件
- 不执行真实 exfiltration
- 不运行真实恶意 payload

只有当你显式打开 `polishing.use_real_provider` 时，same-model polishing 才会向你配置的上游 provider 发送请求。即便如此，仓库内置的实验数据仍然是 synthetic / fixture-backed。

## 13. 当前最自然的后续工作

如果要继续把项目往论文成品推进，当前最自然的下一步是：

1. 将 AgentDojo / general benchmark 接到统一 relay core
2. 重写 verification / defense harness 以匹配当前 transcript/run schema
3. 完善 benchmark / verification / ablation 的正式 runner
4. 基于真实 BYOK same-model polishing 跑更贴近论文 §4.3 的实验

## 14. 许可证与用途

本项目是面向 研究论文实验的研究原型，仅用于本地实验、方法验证与论文产物生成。
