# Open Deep Research 学习指南

> 本指南将带你从零开始，系统性地学习 Open Deep Research 项目。建议按照阶段顺序学习。

---

## 目录

- [前置知识](#前置知识)
- [阶段一：环境搭建与快速体验](#阶段一环境搭建与快速体验)
- [阶段二：理解核心概念](#阶段二理解核心概念)
- [阶段三：深入代码 — 五个核心文件](#阶段三深入代码--五个核心文件)
- [阶段四：理解三层图架构](#阶段四理解三层图架构)
- [阶段五：跟踪一次完整的研究执行流程](#阶段五跟踪一次完整的研究执行流程)
- [阶段六：动手实验与修改](#阶段六动手实验与修改)
- [阶段七：进阶学习](#阶段七进阶学习)
- [推荐学习路线图](#推荐学习路线图)

---

## 前置知识

在开始学习之前，建议你对以下技术有基本了解：

| 技术 | 需要程度 | 学习资源 |
|------|---------|---------|
| **Python async/await** | 必须 | 项目大量使用异步编程 |
| **Pydantic** | 必须 | 用于状态定义和结构化输出 |
| **LangChain 基础** | 推荐 | 消息类型、工具调用、init_chat_model |
| **LangGraph 基础** | 推荐 | StateGraph、节点、边、子图 |
| **LLM 基础概念** | 推荐 | Token、Prompt、Tool Calling、Structured Output |

如果你对 LangGraph 不熟悉，强烈建议先阅读：
- LangGraph 官方教程：https://langchain-ai.github.io/langgraph/tutorials/
- 该项目配套的免费课程：https://academy.langchain.com/courses/deep-research-with-langgraph

---

## 阶段一：环境搭建与快速体验

### 1.1 克隆与安装

```bash
git clone https://github.com/langchain-ai/open_deep_research.git
cd open_deep_research

# 使用 uv 创建虚拟环境并安装依赖
uv venv
source .venv/bin/activate
uv sync
```

### 1.2 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env` 文件，至少需要配置：

```bash
# 至少配置一个 LLM 提供商的 API Key
GOOGLE_API_KEY=你的Google API Key     # 默认模型使用 google_genai:gemini-2.0-flash

# 至少配置一个搜索 API
TAVILY_API_KEY=你的Tavily API Key     # 默认搜索引擎

# 可选：用于追踪和调试
LANGSMITH_API_KEY=你的LangSmith Key
LANGSMITH_TRACING=true                # 开启后可在 LangSmith 中查看完整执行链路
```

> **提示**：项目默认使用 `google_genai:gemini-2.0-flash` 作为所有模型，这是一个性价比很高的选择。你也可以改成 OpenAI 或 Anthropic 的模型。

### 1.3 启动服务并体验

```bash
# 启动 LangGraph 开发服务器
uvx --refresh --from "langgraph-cli[inmem]" --with-editable . --python 3.11 langgraph dev --allow-blocking
```

启动成功后，你会看到：
```
- 🚀 API: http://127.0.0.1:2024
- 🎨 Studio UI: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
- 📚 API Docs: http://127.0.0.1:2024/docs
```

**动手试试**：
1. 打开 Studio UI 链接
2. 在 `messages` 输入框中输入：`什么是量子计算？它在密码学领域有什么影响？`
3. 点击 Submit，观察整个研究过程
4. 查看生成的研究报告

> **学习要点**：在第一次运行时，关注 Studio UI 中的节点执行顺序和数据流动，这能帮你建立对整个流程的直觉理解。

---

## 阶段二：理解核心概念

在阅读代码之前，先理解项目的核心设计理念。

### 2.1 项目解决什么问题？

当你想深入研究一个复杂话题时，通常需要：
1. 确定研究方向和子话题
2. 在网上搜索大量资料
3. 阅读并提取关键信息
4. 整理、去重、压缩信息
5. 写成一份结构化的报告

Open Deep Research 用 AI Agent 自动化了整个过程。

### 2.2 核心架构：Supervisor-Researcher 模式

```
用户提问
   │
   ▼
┌─────────────────────────────────────┐
│         主流程 (deep_researcher)      │
│                                      │
│  clarify_with_user                   │  ← 是否需要向用户澄清问题？
│       │                              │
│       ▼                              │
│  write_research_brief                │  ← 把用户消息转化为研究简报
│       │                              │
│       ▼                              │
│  ┌──────────────────────────────┐    │
│  │  research_supervisor (子图)    │    │
│  │                               │    │
│  │  supervisor ⇄ supervisor_tools│    │  ← 研究主管：规划 + 分配任务
│  │       │                       │    │
│  │       │ ConductResearch       │    │
│  │       ▼                       │    │
│  │  ┌────────────────────┐       │    │
│  │  │ researcher (子图)   │ ×N   │    │  ← N 个研究员并行工作
│  │  │                    │       │    │
│  │  │ researcher         │       │    │
│  │  │   ⇅               │       │    │
│  │  │ researcher_tools   │       │    │
│  │  │   │               │       │    │
│  │  │   ▼               │       │    │
│  │  │ compress_research  │       │    │
│  │  └────────────────────┘       │    │
│  └──────────────────────────────┘    │
│       │                              │
│       ▼                              │
│  final_report_generation             │  ← 汇总所有研究，生成最终报告
└─────────────────────────────────────┘
   │
   ▼
研究报告输出
```

### 2.3 四种 LLM 角色

项目中 LLM 承担四个不同角色，各有不同的模型配置：

| 角色 | 配置字段 | 默认模型 | 职责 |
|------|---------|---------|------|
| **Summarization** | `summarization_model` | gemini-2.0-flash | 摘要搜索结果中的网页内容 |
| **Research** | `research_model` | gemini-2.0-flash | 驱动 Supervisor 和 Researcher 的推理和决策 |
| **Compression** | `compression_model` | gemini-2.0-flash | 压缩研究发现，去重并保留关键信息 |
| **Final Report** | `final_report_model` | gemini-2.0-flash | 撰写最终的综合研究报告 |

### 2.4 关键设计原则

1. **并行研究**：多个 Researcher 通过 `asyncio.gather` 并行执行，大幅提升效率
2. **结构化输出**：所有关键决策点都使用 Pydantic 模型约束 LLM 输出格式
3. **分层压缩**：信息从 "原始搜索结果 → 摘要 → 压缩研究 → 最终报告" 逐层精炼
4. **容错重试**：Token 超限自动截断重试，工具调用失败优雅降级

---

## 阶段三：深入代码 — 五个核心文件

项目的全部核心逻辑集中在 `src/open_deep_research/` 下的 5 个文件中。建议按以下顺序阅读：

### 3.1 `state.py` — 状态定义（第一个读的文件）

**为什么先读这个？** 因为状态是 LangGraph 的骨架，理解了状态结构就理解了数据如何在节点间流动。

**关键内容：**

```python
# 结构化输出模型 — LLM 必须按这些格式返回
class ConductResearch(BaseModel):      # Supervisor 用来委派研究任务
    research_topic: str

class ResearchComplete(BaseModel):      # Supervisor 标记研究完成

class ClarifyWithUser(BaseModel):       # 向用户提出澄清问题
    need_clarification: bool
    question: str
    verification: str

class ResearchQuestion(BaseModel):      # 结构化的研究简报
    research_brief: str
```

```python
# 三层状态对应三层图
class AgentState(MessagesState):        # 主流程状态
    supervisor_messages: ...
    research_brief: str
    notes: list[str]                    # 研究笔记（汇总后的）
    raw_notes: list[str]                # 原始研究笔记
    final_report: str

class SupervisorState(TypedDict):       # Supervisor 子图状态
    supervisor_messages: ...
    research_brief: str
    notes: list[str]
    research_iterations: int            # 当前迭代轮次

class ResearcherState(TypedDict):       # Researcher 子图状态
    researcher_messages: ...
    tool_call_iterations: int           # 工具调用次数
    research_topic: str
    compressed_research: str            # 压缩后的研究成果
```

**学习要点：**
- 注意 `Annotated[list, override_reducer]` — 这是自定义的 reducer，支持覆盖或追加两种模式
- `MessagesState` 自动提供了 `messages` 字段（来自 LangGraph）
- 每一层状态都是独立的，通过 `Command` 显式传递数据

### 3.2 `configuration.py` — 配置管理（第二个读的文件）

**关键内容：**

```python
class Configuration(BaseModel):
    # 通用配置
    allow_clarification: bool = True               # 是否允许向用户提问
    max_concurrent_research_units: int = 5         # 最大并行研究单元
    max_researcher_iterations: int = 6             # Supervisor 最大迭代次数
    max_react_tool_calls: int = 10                 # 单个 Researcher 最大工具调用次数

    # 搜索配置
    search_api: SearchAPI = SearchAPI.TAVILY       # 搜索 API 选择

    # 模型配置（四个角色）
    summarization_model: str = "google_genai:gemini-2.0-flash"
    research_model: str = "google_genai:gemini-2.0-flash"
    compression_model: str = "google_genai:gemini-2.0-flash"
    final_report_model: str = "google_genai:gemini-2.0-flash"

    # MCP 配置
    mcp_config: Optional[MCPConfig] = None
```

**学习要点：**
- `from_runnable_config()` 方法从环境变量和运行时配置中合并设置
- 所有配置都可以通过 LangGraph Studio UI 动态修改
- `metadata` 中的 `x_oap_ui_config` 用于 Open Agent Platform 的 UI 渲染

### 3.3 `prompts.py` — 提示词模板（第三个读的文件）

这个文件包含 6 个核心提示词，理解它们就理解了每个阶段 LLM 在做什么：

| 提示词 | 用在哪里 | 核心指令 |
|--------|---------|---------|
| `clarify_with_user_instructions` | 澄清阶段 | 判断是否需要向用户提问 |
| `transform_messages_into_research_topic_prompt` | 研究简报阶段 | 把对话转化为详细的研究问题 |
| `lead_researcher_prompt` | Supervisor | 规划研究策略，委派任务 |
| `research_system_prompt` | Researcher | 使用工具收集信息 |
| `compress_research_system_prompt` | 压缩阶段 | 去重、清理，保留所有关键信息和引用 |
| `final_report_generation_prompt` | 报告生成 | 写出结构化的最终报告 |

**学习要点：**
- 仔细阅读 `lead_researcher_prompt`，它包含了 Supervisor 的完整行为规范（如何规划、何时停止）
- `research_system_prompt` 中限制了工具调用次数（简单查询 2-3 次，复杂查询最多 5 次）
- `compress_research_system_prompt` 强调 "不要丢失任何信息"，这是信息保真的关键
- 报告生成 prompt 包含了灵活的报告结构模板（对比型、列表型、综述型等）

### 3.4 `utils.py` — 工具与辅助函数（第四个读的文件）

这个文件较长（~926 行），关注以下关键部分：

**搜索工具（最核心）：**
```python
@tool(description=TAVILY_SEARCH_DESCRIPTION)
async def tavily_search(queries: List[str], ...) -> str:
    # 1. 并行执行多个搜索查询
    # 2. 按 URL 去重
    # 3. 用 summarization_model 摘要每个网页
    # 4. 返回格式化的搜索结果
```

**反思工具：**
```python
@tool
def think_tool(reflection: str) -> str:
    # 让 LLM 暂停并进行策略性思考
    # 实际上只是返回反思内容（不执行任何操作）
    # 但它为 LLM 创造了一个 "深呼吸" 的空间
```

**其他重要函数：**
- `get_all_tools()` — 根据配置组装可用工具列表（搜索 + MCP）
- `get_api_key_for_model()` — 根据模型名称自动匹配 API Key
- `is_token_limit_exceeded()` — 检测 Token 超限错误
- `get_model_token_limit()` — 获取模型的最大上下文长度

### 3.5 `deep_researcher.py` — 主流程（最后读的文件）

**为什么最后读？** 因为有了前面四个文件的基础，你才能完全理解主流程中每个节点在做什么。

文件结构：

```
deep_researcher.py
├── configurable_model          # 全局可配置模型实例
│
├── clarify_with_user()         # 节点：用户澄清
├── write_research_brief()      # 节点：生成研究简报
│
├── supervisor()                # 节点：Supervisor 决策
├── supervisor_tools()          # 节点：执行 Supervisor 的工具调用
├── supervisor_builder          # ⭐ 构建 Supervisor 子图
├── supervisor_subgraph         # ⭐ 编译 Supervisor 子图
│
├── researcher()                # 节点：Researcher 决策
├── researcher_tools()          # 节点：执行 Researcher 的工具调用
├── compress_research()         # 节点：压缩研究成果
├── researcher_builder          # ⭐ 构建 Researcher 子图
├── researcher_subgraph         # ⭐ 编译 Researcher 子图
│
├── final_report_generation()   # 节点：生成最终报告
│
├── deep_researcher_builder     # ⭐ 构建主流程图
└── deep_researcher             # ⭐ 编译主流程图（入口点）
```

**关键理解：三个图的编译顺序**

```python
# 第一步：编译 Researcher 子图
researcher_subgraph = researcher_builder.compile()

# 第二步：编译 Supervisor 子图（内部调用 researcher_subgraph）
supervisor_subgraph = supervisor_builder.compile()

# 第三步：编译主流程图（嵌入 supervisor_subgraph 作为节点）
deep_researcher = deep_researcher_builder.compile()
```

这就像俄罗斯套娃：主图 → Supervisor 子图 → Researcher 子图

---

## 阶段四：理解三层图架构

### 4.1 主流程图详解

```python
# 节点
deep_researcher_builder.add_node("clarify_with_user", clarify_with_user)
deep_researcher_builder.add_node("write_research_brief", write_research_brief)
deep_researcher_builder.add_node("research_supervisor", supervisor_subgraph)  # 注意：嵌入了子图
deep_researcher_builder.add_node("final_report_generation", final_report_generation)

# 边
START → clarify_with_user          # 入口
# clarify_with_user 通过 Command 动态路由到 write_research_brief 或 END
research_supervisor → final_report_generation
final_report_generation → END      # 出口
```

**特别注意**：`clarify_with_user` 返回的是 `Command` 对象，而不是普通的状态更新。这允许它动态决定下一步去哪个节点。

### 4.2 Supervisor 子图详解

```python
supervisor_builder.add_node("supervisor", supervisor)
supervisor_builder.add_node("supervisor_tools", supervisor_tools)

START → supervisor → supervisor_tools → supervisor（循环）或 END
```

**核心循环逻辑**（在 `supervisor_tools` 中）：

```
supervisor 调用工具 → supervisor_tools 处理：
  ├── think_tool？       → 记录反思，返回给 supervisor 继续思考
  ├── ConductResearch？  → 并行启动多个 researcher_subgraph，收集结果
  ├── ResearchComplete？ → 退出循环，结束研究
  └── 超过最大迭代次数？ → 强制退出
```

### 4.3 Researcher 子图详解

```python
researcher_builder.add_node("researcher", researcher)
researcher_builder.add_node("researcher_tools", researcher_tools)
researcher_builder.add_node("compress_research", compress_research)

START → researcher → researcher_tools → researcher（循环）或 compress_research → END
```

**核心循环逻辑**（在 `researcher_tools` 中）：

```
researcher 调用搜索工具 → researcher_tools 处理：
  ├── 没有工具调用？           → 直接去 compress_research
  ├── 执行搜索/MCP 工具       → 返回结果给 researcher 继续
  ├── 超过最大工具调用次数？   → 去 compress_research
  └── ResearchComplete？      → 去 compress_research
```

---

## 阶段五：跟踪一次完整的研究执行流程

以查询 `"对比 React 和 Vue 框架的优缺点"` 为例，跟踪完整执行流程：

### Step 1: clarify_with_user
```
输入: messages = [HumanMessage("对比 React 和 Vue 框架的优缺点")]
处理: LLM 判断问题是否足够清晰
输出: Command(goto="write_research_brief")  # 问题已足够清晰，无需澄清
```

### Step 2: write_research_brief
```
输入: 用户消息
处理: LLM 生成结构化研究简报
输出: research_brief = "我想了解 React 和 Vue 两个前端框架的全面对比..."
      supervisor_messages = [SystemMessage(supervisor指令), HumanMessage(研究简报)]
```

### Step 3: supervisor (第一轮)
```
输入: supervisor_messages
处理: LLM 使用 think_tool 规划策略
输出: "我应该派出 2 个 Researcher，分别研究 React 和 Vue"
```

### Step 4: supervisor_tools → supervisor (第二轮)
```
输入: think_tool 结果
处理: LLM 调用 2 个 ConductResearch
输出: ConductResearch("React框架的特点、优势和劣势...")
      ConductResearch("Vue框架的特点、优势和劣势...")
```

### Step 5: supervisor_tools — 并行研究
```
处理: 并行启动 2 个 researcher_subgraph
每个 Researcher 内部：
  → researcher: 制定搜索策略
  → researcher_tools: 执行 Tavily 搜索
  → researcher: 分析结果，决定是否继续搜索
  → ... (循环 2-5 次)
  → compress_research: 压缩所有发现
输出: 2 份压缩的研究报告
```

### Step 6: supervisor (第三轮)
```
输入: 2 份研究报告作为 ToolMessage
处理: LLM 评估结果 → 调用 ResearchComplete
输出: 研究完成
```

### Step 7: final_report_generation
```
输入: research_brief + notes（所有研究发现）
处理: LLM 生成综合对比报告
输出: 一份结构化的 Markdown 研究报告
```

> **实践建议**：开启 `LANGSMITH_TRACING=true`，然后在 [LangSmith](https://smith.langchain.com) 中查看真实的执行轨迹。你可以看到每个节点的输入输出、LLM 调用详情、工具执行结果等，这比看代码直观得多。

---

## 阶段六：动手实验与修改

理解了原理后，通过动手修改来加深理解。以下是一些由简到难的实验：

### 实验 1：修改配置参数（难度：⭐）

在 LangGraph Studio UI 的 "Manage Assistants" 中尝试修改：
- 将 `max_concurrent_research_units` 从 5 改为 2，观察研究速度变化
- 将 `max_researcher_iterations` 从 6 改为 2，观察研究深度变化
- 关闭 `allow_clarification`，观察是否还会向你提问

### 实验 2：更换搜索 API（难度：⭐⭐）

在 `configuration.py` 中将 `search_api` 改为 `SearchAPI.OPENAI`（需要 OpenAI API Key），对比搜索结果质量。

### 实验 3：修改 Prompt（难度：⭐⭐）

打开 `prompts.py`，尝试：
- 修改 `lead_researcher_prompt` 中的 Scaling Rules，让 Supervisor 对所有问题都使用并行研究
- 修改 `final_report_generation_prompt`，要求报告包含表格对比
- 修改 `research_system_prompt`，增加 "每次搜索后必须总结关键发现" 的要求

### 实验 4：添加新的搜索工具（难度：⭐⭐⭐）

在 `utils.py` 中参考 `tavily_search` 的实现，添加一个新的搜索工具。核心步骤：
1. 定义新的 `@tool` 函数
2. 在 `get_all_tools()` 中注册这个工具
3. 在 `SearchAPI` 枚举中添加新选项

### 实验 5：添加新的处理节点（难度：⭐⭐⭐⭐）

例如，在 `final_report_generation` 之后添加一个 "fact_check" 节点：
1. 在 `state.py` 中扩展 `AgentState`
2. 在 `deep_researcher.py` 中实现新节点函数
3. 修改图的边连接关系

---

## 阶段七：进阶学习

### 7.1 Legacy 实现对比

`src/legacy/` 目录包含两个早期实现，与当前版本对比学习可以理解设计演化：

| 特性 | Workflow (`graph.py`) | Multi-Agent (`multi_agent.py`) | 当前版本 (`deep_researcher.py`) |
|------|----------------------|-------------------------------|-------------------------------|
| 架构 | 计划-执行工作流 | Supervisor-Researcher | 三层嵌套 Supervisor-Researcher |
| 人工参与 | 强（审批计划） | 弱 | 可选（澄清问题） |
| 并行度 | 无（顺序执行） | 高（多 Researcher） | 高（多 Researcher + 压缩） |
| 信息处理 | 直接写入报告 | 直接写入报告 | 分层压缩后再生成报告 |

### 7.2 评估系统

查看 `tests/` 目录了解如何评估研究报告质量：
- `tests/run_evaluate.py` — 主评估脚本，使用 LangSmith 数据集
- `tests/evaluators.py` — 6 个维度的评估器（质量、相关性、结构、正确性、扎实度、完整性）
- 评估基于 [Deep Research Bench](https://huggingface.co/spaces/Ayanami0730/DeepResearch-Leaderboard)

### 7.3 MCP 集成

MCP（Model Context Protocol）让 Agent 能够访问外部工具和数据源。在 `utils.py` 中查看：
- `get_mcp_tools()` — 如何连接 MCP 服务器
- `get_all_tools()` — 如何将 MCP 工具与搜索工具合并
- 可以通过 Studio UI 配置 MCP 服务器 URL 和工具列表

### 7.4 部署

- **本地开发**：`langgraph dev`（你已经在使用）
- **生产部署**：[LangGraph Platform](https://langchain-ai.github.io/langgraph/concepts/#deployment-options)
- **用户界面**：[Open Agent Platform](https://docs.oap.langchain.com/quickstart)

---

## 推荐学习路线图

```
第 1 天：环境搭建 + 运行体验
         ├── 配置 .env
         ├── 启动 LangGraph Studio
         └── 运行 2-3 个不同类型的研究查询

第 2 天：阅读 state.py + configuration.py
         ├── 理解三层状态结构
         ├── 理解配置如何影响行为
         └── 在 Studio 中尝试不同配置

第 3 天：阅读 prompts.py
         ├── 逐个理解 6 个 Prompt 的设计意图
         ├── 尝试小幅修改 Prompt
         └── 观察修改对输出的影响

第 4 天：阅读 deep_researcher.py
         ├── 理解三层图的构建过程
         ├── 跟踪 Command 的路由逻辑
         └── 画出完整的执行流程图

第 5 天：阅读 utils.py
         ├── 理解搜索工具的实现
         ├── 理解 think_tool 的设计理念
         └── 理解 Token 限制处理逻辑

第 6-7 天：动手实验
         ├── 完成阶段六的 5 个实验
         └── 开启 LangSmith Tracing 观察完整链路

第 8+ 天：进阶学习
         ├── 对比 Legacy 实现
         ├── 研究评估系统
         └── 尝试添加自己的功能
```

---

> **最后的建议**：学习这个项目最有效的方法是 "阅读代码 + 实际运行 + 查看 LangSmith 追踪" 三者结合。代码告诉你 "怎么实现的"，运行让你看到 "实际效果"，LangSmith 追踪则揭示了 "每一步发生了什么"。三管齐下，你会很快掌握整个系统。
