# 面向业务异常分析与黑灰产识别的 Multi-Agent 智能分析系统

这是一个可运行、可扩展、可评测的 Python 工程雏形，用于展示数据中台业务异常分析的 multi-agent 架构能力。系统支持自然语言请求解析、缺失信息澄清、计划生成、mock 数据检索、算法异常检测、异常用户识别、维度归因、报告生成、会话记忆和 badcase 评测。

## 1. 项目总体架构

系统采用自定义 workflow orchestrator，避免对外部编排框架形成硬依赖。所有 agent 之间通过 `app/schemas.py` 中的 Pydantic schema 传递结构化数据。

核心链路：

1. `CoordinatorAgent` 接收用户请求并创建 `trace_id` / `task_id`
2. `IntentClarificationAgent` 识别意图、抽取槽位、判断是否需要澄清
3. `PlanningAgent` 输出结构化执行计划
4. `DataRetrievalAgent` 查询 mock 指标和用户行为数据
5. `AnomalyDetectionAgent` 运行 z-score、IQR、rolling、STL residual、Isolation Forest 等检测方法
6. `AttributionAgent` 进行维度贡献和用户群体差异归因
7. `ReportAgent` 输出 JSON 报告和自然语言报告
8. `MemoryStore` 保存会话上下文，Redis 不可用时自动 fallback 到内存
9. `eval` 模块评测 intent、planning、detection、attribution、system-level 指标并输出 badcase

## 2. 目录结构

```text
.
├── app
│   ├── agents                 # 每个 agent 单独实现
│   ├── api                    # FastAPI routes
│   ├── core                   # 配置、日志、可观测性
│   ├── data                   # mock 数据服务
│   ├── eval                   # 数据集、指标、badcase
│   ├── memory                 # 内存/Redis 记忆
│   ├── workflow               # Coordinator orchestration
│   ├── main.py                # FastAPI app
│   └── schemas.py             # 全局结构化 schema
├── configs/default.yaml
├── examples
├── tests
├── .env.example
├── pyproject.toml
└── requirements.txt
```

## 3. 启动方式

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

健康检查：

```bash
curl http://127.0.0.1:8000/api/v1/health
```

## 4. API 使用方式

请求：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","query":"为什么昨天拉新突然下降？"}'
```

响应包含：

- `status`: `completed` / `clarification_required` / `failed`
- `needs_clarification`: 是否需要补充信息
- `clarification_questions`: 澄清问题
- `report.json_report`: 结构化报告
- `report.markdown_report`: 自然语言报告
- `state.traces`: 每个 agent 的耗时、状态和摘要

## 5. 示例请求

```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze \
  -H 'Content-Type: application/json' \
  -d @examples/analyze_new_users.json

curl -X POST http://127.0.0.1:8000/api/v1/analyze \
  -H 'Content-Type: application/json' \
  -d @examples/analyze_anomaly_users.json

curl -X POST http://127.0.0.1:8000/api/v1/analyze \
  -H 'Content-Type: application/json' \
  -d @examples/compare_channels.json
```

## 6. 配置化能力

复制 `.env.example` 后可按需设置：

- `ENABLE_REDIS`: 是否启用 Redis memory
- `ENABLE_STL`: 是否启用 STL residual 检测
- `DETECT_ZSCORE` / `DETECT_IQR` / `DETECT_ROLLING` / `DETECT_STL` / `DETECT_ISOLATION_FOREST`: 检测方法开关
- `MAX_AGENT_RETRIES`: agent 失败重试次数

## 7. 评测方式

运行完整评测：

```bash
python -m app.eval.run_eval
```

输出 badcase 报表：

```bash
python -m app.eval.badcase
```

评测覆盖：

- Intent Agent：意图识别准确率、槽位抽取准确率、澄清触发准确率
- Planning Agent：计划正确率、步骤完整率
- Detection Agent：precision / recall / F1、异常区间定位误差、异常类型准确率
- Attribution Agent：top-k root cause 命中率
- System-level：端到端任务成功率、平均响应时延、多轮任务成功率

## 8. 端到端 Demo

典型输入：

```json
{
  "session_id": "demo-session",
  "query": "为什么昨天拉新突然下降？"
}
```

系统会自动执行：

1. 识别为 `root_cause_analysis`
2. 抽取 `metric=new_users`、时间范围为昨天
3. 生成检索、检测、归因、报告计划
4. 查询 mock 指标数据
5. 使用多算法 ensemble 检测拉新下降异常
6. 对渠道、地域、用户类型进行贡献分析
7. 输出包含结论摘要、异常说明、关键证据、可能原因和建议动作的报告

## 9. 扩展点

- 将 `IntentClarificationAgent` 替换为 LLM tool-calling 实现
- 将 `MockDataService` 替换为真实指标平台、Hive、ClickHouse 或 Feature Store
- 在 `PlanningAgent` 中扩展 DAG 调度、并发执行和工具选择
- 在 `AnomalyDetectionAgent` 中接入 Prophet、贝叶斯结构时间序列或业务规则库
- 在 `AttributionAgent` 中接入因果推断、Shapley contribution 或实验平台变更记录

