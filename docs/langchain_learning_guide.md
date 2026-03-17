# Open Deep Research LangChain 学习教程

这份教程的目标不是“只会跑项目”，而是借助这个仓库系统学习 LangChain / LangGraph 的核心能力：模型抽象、工具调用、状态图编排、配置管理、评测闭环。

## 1. 你会学到什么

完成本教程后，你应该能：

1. 理解 `init_chat_model` 如何统一不同模型提供商。
2. 理解 LangGraph 的 `StateGraph` 如何表达多节点 Agent 工作流。
3. 看懂工具调用循环（LLM 决策 -> 调工具 -> 结果回填 -> 继续推理）。
4. 理解结构化输出（Pydantic）在 Agent 流程中的作用。
5. 能自己改动一个节点或工具策略，并完成基本验证。

## 2. 先准备运行环境

在项目根目录执行：

```bash
uv venv
source .venv/bin/activate
uv sync
cp .env.example .env
```

至少配置这些环境变量（按你选的模型提供商填写）：

- `TAVILY_API_KEY`
- `OPENAI_API_KEY` 或 `GOOGLE_API_KEY` 或 `ANTHROPIC_API_KEY`

启动本地 LangGraph 服务：

```bash
uvx --refresh --from "langgraph-cli[inmem]" --with-editable . --python 3.11 langgraph dev --allow-blocking
```

入口配置在 `langgraph.json`，图对象是：

- `src/open_deep_research/deep_researcher.py:deep_researcher`

## 3. 按 LangChain 知识点阅读源码

建议严格按以下顺序读。

### 3.1 模型统一抽象：`init_chat_model`

看 `src/open_deep_research/deep_researcher.py` 顶部：

```python
configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)
```

这里体现了 LangChain 的一个核心设计：同一套调用接口，底层可切换 OpenAI/Anthropic/Google 等模型。

然后关注每个节点里 `.with_config(...)` 的使用，例如：

- `research_model`
- `compression_model`
- `final_report_model`

这就是“运行时模型注入”。

### 3.2 结构化输出：Pydantic + `with_structured_output`

先看结构定义：

- `src/open_deep_research/state.py`
  - `ClarifyWithUser`
  - `ResearchQuestion`
  - `ConductResearch`
  - `ResearchComplete`

再看调用：

- `clarify_with_user` 中，模型输出 `ClarifyWithUser`
- `write_research_brief` 中，模型输出 `ResearchQuestion`

你会看到 LLM 输出不再是“自由文本”，而是被约束成强类型对象，这在 Agent 编排里非常关键。

### 3.3 工作流编排：LangGraph `StateGraph`

看 `src/open_deep_research/deep_researcher.py` 的三个图：

1. `supervisor_subgraph`
2. `researcher_subgraph`
3. `deep_researcher`（主图）

重点理解两件事：

1. 节点函数返回 `Command(goto=..., update=...)` 来控制流转。
2. 子图可作为主图节点复用（`research_supervisor` 节点）。

这比“单函数大循环”更清晰，也更容易扩展。

### 3.4 工具调用循环：Tool Calling ReAct

核心函数在：

- `researcher`
- `researcher_tools`
- `supervisor`
- `supervisor_tools`

典型循环：

1. LLM 生成 tool calls
2. 程序执行工具（并行）
3. 将结果封装为 `ToolMessage`
4. 回到 LLM 继续推理，直到满足退出条件

并行执行位置（很值得学习）：

- `asyncio.gather(*tool_execution_tasks)`

### 3.5 工具系统：搜索 + MCP + 反思工具

看 `src/open_deep_research/utils.py`：

- `tavily_search`：自定义工具 + 网页摘要
- `think_tool`：让模型显式反思研究策略
- `get_search_tool` / `get_all_tools`：动态装配工具集合
- `load_mcp_tools`：MCP 工具接入路径

这是 LangChain 工具层在生产场景的典型写法。

### 3.6 状态设计与 reducer

看 `src/open_deep_research/state.py`：

- `AgentState`
- `SupervisorState`
- `ResearcherState`
- `override_reducer`

重点理解为什么某些字段要追加（`operator.add`），某些字段要覆盖（`override`）。这直接决定了多轮执行中状态是否可控。

### 3.7 配置注入模式

看 `src/open_deep_research/configuration.py`：

- `Configuration.from_runnable_config(...)`
- `search_api`、`max_researcher_iterations`、`max_react_tool_calls` 等字段

这个模式让你可以在“同一图代码”下跑不同策略，是 LangGraph 常见最佳实践。

## 4. 推荐的实战练习（按难度递进）

### 练习 A：观察图执行路径（入门）

1. 在 Studio 提一个明确问题（如“对比 2024-2025 两种电池技术路线”）。
2. 记录执行中每个阶段输出：澄清、研究简报、研究子任务、最终报告。
3. 对照 `deep_researcher.py` 画出你的调用流程图。

验收标准：你能口述每个节点的职责和输入输出。

### 练习 B：改配置，不改代码（基础）

分别调整以下参数，观察质量与成本变化：

- `max_concurrent_research_units`
- `max_researcher_iterations`
- `max_react_tool_calls`
- `allow_clarification`

验收标准：你能总结“每个参数变化对行为的影响”。

### 练习 C：新增一个小工具策略（进阶）

思路示例：

1. 在 `utils.py` 中新增一个轻量工具（如关键词清洗工具）。
2. 在 `get_all_tools` 中注册它。
3. 观察研究员是否会调用它，是否改善检索质量。

验收标准：你能给出一次前后对比（至少 1 个查询样例）。

### 练习 D：修改退出条件（进阶）

在 `researcher_tools` 或 `supervisor_tools` 中调整退出逻辑（例如更严格的迭代上限或完成条件）。

验收标准：没有死循环，且能稳定产出最终报告。

## 5. 评测与工程化视角

学习路径不应止于“能跑”，还要看评测闭环。

重点文件：

- `tests/run_evaluate.py`
- `tests/evaluators.py`
- `tests/pairwise_evaluation.py`

你可以学习：

1. 如何批量在数据集上评估 Agent。
2. 如何设计 LLM-as-a-judge 评估维度（完整性、相关性、结构、事实性等）。
3. 如何做模型/策略 A-B 对比。

## 6. 一份 7 天学习计划（可直接执行）

1. Day 1：跑通项目 + 熟悉 Studio 操作。
2. Day 2：精读 `configuration.py`、`state.py`。
3. Day 3：精读主图 `deep_researcher.py`（先主流程，后子图）。
4. Day 4：精读 `utils.py` 工具系统。
5. Day 5：完成练习 A、B 并记录实验日志。
6. Day 6：完成练习 C 或 D。
7. Day 7：阅读 `tests/` 评测脚本，跑一次小规模评估。

## 7. 常见坑与建议

1. 模型与工具能力不匹配：确保所选模型支持工具调用与结构化输出。
2. token 超限：关注 `is_token_limit_exceeded` 与压缩节点行为。
3. 并发过高导致限流：先用较低 `max_concurrent_research_units`。
4. 没有工具可用会直接报错：确认 search API 或 MCP 至少配置其一。

## 8. 下一步怎么学得更快

完成本教程后，建议你做一件事：选一个真实研究问题，记录一次完整运行并写复盘，至少包含：

1. 关键节点输出截图/文本。
2. 调参与效果变化。
3. 你想改进的一个点和对应代码位置。

如果你愿意，我下一步可以继续帮你写 `docs/langchain_learning_lab.md`，做成“带答案的动手实验手册”（每个练习配具体修改点与参考实现）。
