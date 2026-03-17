# Open Deep Research LangChain 实验手册

这份手册配合 `docs/langchain_learning_guide.md` 使用，目标是让你“边改边学”，每个实验都包含：

1. 学习目标
2. 修改点（精确到文件）
3. 操作步骤
4. 验证方式
5. 回滚方式

## 实验 0：基线跑通（必须先做）

### 目标

确认你本地环境可运行，并拿到一份 baseline 输出作为后续对照。

### 操作步骤

1. 启动环境与服务：

```bash
uv venv
source .venv/bin/activate
uv sync
cp .env.example .env
uvx --refresh --from "langgraph-cli[inmem]" --with-editable . --python 3.11 langgraph dev --allow-blocking
```

2. 在 Studio 提问（建议）：  
`请系统比较 2024-2025 年主流 AI Agent 框架在多智能体编排上的差异，并给出参考来源。`

3. 保存结果：
   - 最终报告内容
   - 大致耗时
   - 是否触发澄清提问

### 验证标准

能稳定产出 `final_report`，且包含引用/来源。

---

## 实验 1：配置注入与行为变化（不改代码）

### 目标

理解 `Configuration.from_runnable_config` 对 Agent 行为的影响。

### 相关文件

- `src/open_deep_research/configuration.py`

### 操作步骤

在 Studio 的 assistant 配置里分三组测试（同一个问题）：

1. 组 A（保守）
   - `max_concurrent_research_units=1`
   - `max_researcher_iterations=4`
   - `max_react_tool_calls=6`
2. 组 B（默认附近）
   - `max_concurrent_research_units=2`
   - `max_researcher_iterations=6`
   - `max_react_tool_calls=10`
3. 组 C（激进）
   - `max_concurrent_research_units=4`
   - `max_researcher_iterations=8`
   - `max_react_tool_calls=14`

### 验证标准

记录三组结果并回答：

1. 哪组最慢？哪组最容易受限流影响？
2. 哪组信息覆盖更完整？
3. 哪组“冗余搜索”更多？

---

## 实验 2：关闭澄清节点

### 目标

理解主图入口 `clarify_with_user` 对交互体验的影响。

### 相关文件

- `src/open_deep_research/deep_researcher.py`
- `src/open_deep_research/configuration.py`

### 操作步骤

1. 用同一问题跑两次：
   - 第一次：`allow_clarification=true`
   - 第二次：`allow_clarification=false`
2. 对比首轮输出差异。

### 验证标准

你能明确说明：

1. 澄清开启时，什么时候会提前结束并反问用户？
2. 关闭后，是否更快进入研究，但可能更偏离用户真实意图？

---

## 实验 3：替换搜索策略（Tavily vs Native Web Search）

### 目标

理解工具层装配逻辑：`get_search_tool` / `get_all_tools`。

### 相关文件

- `src/open_deep_research/utils.py`
- `src/open_deep_research/configuration.py`

### 操作步骤

用相同问题分别设置：

1. `search_api=tavily`
2. `search_api=openai`（前提模型支持 native web search）
3. `search_api=anthropic`（前提模型支持 native web search）

### 验证标准

输出对比项：

1. 来源多样性（媒体/论文/官方文档比例）
2. 引用可追踪性
3. 结果稳定性（重复跑 2 次）

---

## 实验 4：新增一个轻量工具（代码改动）

### 目标

学会往 LangChain 工具集中新增工具并接入研究员。

### 相关文件

- `src/open_deep_research/utils.py`

### 操作步骤

1. 在 `utils.py` 新增工具函数（示例：查询词标准化）：

```python
from langchain_core.tools import tool

@tool(description="Normalize and deduplicate search queries before search")
def normalize_queries(queries: list[str]) -> str:
    cleaned = []
    seen = set()
    for q in queries:
        s = " ".join(q.strip().lower().split())
        if s and s not in seen:
            seen.add(s)
            cleaned.append(s)
    return "\n".join(cleaned) if cleaned else "no valid queries"
```

2. 在 `get_all_tools(...)` 返回列表时加入该工具。
3. 重启服务并重复同一问题。

### 验证标准

1. 不报错，且工具在调用链中可见。
2. 对噪声查询（重复、空格混乱）场景有改善。

### 回滚方式

删除工具定义并从 `get_all_tools` 移除注册。

---

## 实验 5：调整研究员退出条件（代码改动）

### 目标

理解 ReAct 循环的停止条件设计，避免死循环和早停。

### 相关文件

- `src/open_deep_research/deep_researcher.py`

### 操作步骤

定位函数：`researcher_tools(...)`。  
关注逻辑：

- `exceeded_iterations`
- `research_complete_called`
- `not has_tool_calls and not has_native_search`

修改思路（二选一）：

1. 更保守：降低 `max_react_tool_calls`，更快进入 `compress_research`。
2. 更激进：在“无工具调用”时再给一次机会（额外一轮）后再结束。

### 验证标准

1. 能稳定结束，不卡住。
2. 最终报告质量变化可解释（更短/更快或更全/更慢）。

### 回滚方式

`git checkout -- src/open_deep_research/deep_researcher.py`（仅当你确认要丢弃本文件改动时使用）。

---

## 实验 6：压缩节点可观测性增强（代码改动）

### 目标

理解 `compress_research(...)` 的重试与 token 处理，并添加可观测信息。

### 相关文件

- `src/open_deep_research/deep_researcher.py`

### 操作步骤

在 `compress_research(...)` 的 `except` 分支增加最小日志（例如 `logging.warning`），打印：

1. 第几次重试
2. 是否命中 token 超限

### 验证标准

1. 出错时可看到有意义日志。
2. 不影响原有成功路径。

---

## 实验 7：小规模评测闭环

### 目标

理解 Agent 改动如何通过评测反映收益/退化。

### 相关文件

- `tests/run_evaluate.py`
- `tests/evaluators.py`

### 操作步骤

1. 先只跑小样本（建议你复制 `run_evaluate.py` 为本地实验脚本，降低并发和样本数）。
2. 比较“改动前后”的评测结果。

### 验证标准

至少回答：

1. 哪个维度提升/下降？
2. 你认为原因是什么（工具质量、搜索覆盖、压缩损失、报告写作偏差）？

---

## 统一实验记录模板（建议每个实验都填）

```md
# 实验名称
- 日期：
- 问题输入：
- 配置变更：
- 代码变更文件：
- 结果摘要：
- 耗时：
- 成本（可选）：
- 发现：
- 下次改进：
```

---

## 建议执行顺序

1. 实验 0
2. 实验 1
3. 实验 2
4. 实验 3
5. 实验 4
6. 实验 5
7. 实验 6
8. 实验 7

做到实验 5 时，你就已经具备 LangChain Agent 项目的核心实战能力。
