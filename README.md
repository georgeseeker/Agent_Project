# 智能问答 Agent 应用

基于 ReAct 风格的智能问答系统，支持 RAG 文档检索、工具调用、流式输出和多用户数据隔离。

使用 Streamlit 提供 Web 界面，底层采用 LangGraph 驱动的 Agent。

## ✨ 功能特性

- 🤖 **ReAct 风格 Agent**：支持工具调用与多步推理（基于 LangChain create_agent + LangGraph）
- 📚 **RAG 检索**：集成 ChromaDB 向量库，支持文档问答与结构化引用
- 🌊 **流式输出**：实时 token 流式展示回复
- 🛠️ **内置工具**：知识库检索、天气查询、日期/时区等上下文工具
- 👤 **用户隔离**：按 user_id / thread_id 隔离对话与知识库数据
- 📊 **可观测性**：请求日志、工具调用监控、中间状态提示
- 📄 **文档支持**：PDF、Markdown、TXT 等格式索引

## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆或进入项目目录
cd Agent_Project

# 创建虚拟环境
python -m venv .venv

# 激活（Windows PowerShell）
.venv\Scripts\Activate.ps1

# 或 Linux/macOS
# source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

> **要求**：Python 3.11+、有效的模型 API Key

### 2. 配置环境变量

```bash
# 复制配置模板
copy .env.example .env     # Windows
# cp .env.example .env     # Linux/macOS

# 编辑 .env，填入必要 Key
```

**必需配置**：
- `OPENAI_API_KEY` 或 `DEEPSEEK_API_KEY`（根据 `CHAT_PROVIDER`）

### 3. （可选）索引知识库文档

```bash
python src/scripts/ingest.py --path ./documents --user-id demo
```

支持单个文件或目录。更多选项：`python src/scripts/ingest.py --help`

### 4. 启动 Web 界面

```bash
streamlit run src/app/ui/streamlit_app.py
```

浏览器自动打开 http://localhost:8501

- 侧边栏可切换「启用知识库检索」
- 支持新建对话、清空历史、设置位置（用于天气工具）

### 5. 运行测试

```bash
# 基础测试
pytest -q

# 覆盖率
pytest --cov=app --cov-report=term-missing

# 离线冒烟测试（无需 API Key）
python src/scripts/smoke_test.py --offline
```

## 📁 项目结构

```
.
├── README.md
├── requirements.txt
├── .env.example
├── src/
│   ├── app/
│   │   ├── agent/              # Agent 核心（ReactAgent + 事件流）
│   │   │   ├── react_agent.py
│   │   │   ├── events.py
│   │   │   └── middleware/
│   │   ├── core/               # 配置、日志、ID
│   │   ├── domain/             # 领域模型、端口
│   │   ├── infrastructure/     # 模型提供商、向量库、存储
│   │   ├── services/           # RAG 服务、文档索引
│   │   ├── tools/              # 工具注册（RAG、天气、上下文）
│   │   ├── ui/                 # Streamlit 界面
│   │   ├── prompts/            # 系统提示词
│   │   └── bootstrap.py        # 依赖注入容器
│   ├── scripts/
│   │   ├── ingest.py           # 文档向量化脚本
│   │   └── smoke_test.py
│   └── tests/                  # 单元 + 集成测试
└── ...
```

## ⚙️ 配置说明

| 配置项                    | 默认值              | 说明                              |
|---------------------------|---------------------|-----------------------------------|
| `CHAT_PROVIDER`           | deepseek            | openai / deepseek / azure 等     |
| `CHAT_MODEL`              | deepseek-chat       | 模型名称                          |
| `OPENAI_API_KEY` / `DEEPSEEK_API_KEY` | -            | 必须配置对应 Provider 的 Key     |
| `ENABLE_KNOWLEDGE_BASE`   | false               | 是否默认启用 RAG                  |
| `RETRIEVAL_TOP_K`         | 5                   | RAG 检索条数                      |
| `CONVERSATION_STORE`      | memory              | memory / sqlite（持久化历史）    |
| `WEATHER_API_KEY`         | -                   | 天气工具可选                      |

完整配置见 `.env.example`。

## 🏗️ 架构

```
Streamlit UI
    ↓
AppContainer (bootstrap)
    ↓
ReactAgent (stream / invoke)
    ↓
LangGraph create_agent (model + tools 循环)
    ↓
ToolRegistry → RAGService / Weather / Context
    ↓
ModelProvider + VectorStoreAdapter + ConversationStore
```

**关键点**：
- 所有依赖通过 Bootstrap 组装
- Agent 使用结构化事件（AgentEvent）与 UI 通信
- 用户/会话隔离贯穿检索与存储

## ❓ 常见问题

**提问后没有显示回复？**
- 检查终端/日志是否有 API Key 错误（401 等）
- 确认 `.env` 中 Key 正确且 `CHAT_PROVIDER` 匹配
- 知识库模式下需先执行 `ingest.py` 索引文档，否则 RAG 工具可能返回无证据
- 多轮对话时，Agent 内部历史依赖 `CONVERSATION_STORE=sqlite` 才能持久（默认 memory 仅 UI 显示历史）
- 重启 Streamlit 或新建对话试试

**如何切换模型？**
修改 `.env` 中的 `CHAT_PROVIDER` 和 `CHAT_MODEL` 后重启。

**支持哪些文档格式？**
目前支持 PDF（pypdf）、Markdown、TXT。扩展在 `infrastructure/files/document_loader.py`。

**如何添加自定义工具？**
1. 在 `app/tools/` 新建 `xxx_tool.py`
2. 实现函数并设置 `.tool_name` / `.description`
3. 在 `ToolRegistry.build()` 中注册
4. 更新系统提示词 `prompts/agent_system.md`

## 🔒 安全与隐私

- API Key 仅通过环境变量读取
- 默认不记录敏感输入内容
- 知识库按 user_id / tenant_id 过滤
- 向量数据存储在本地 `.data/vector_store`

## 📝 开发指南

- **添加模型**：在 `infrastructure/models/provider.py` 扩展
- **自定义提示**：编辑 `prompts/` 下 `.md` 文件
- **测试**：优先写 unit test 模拟模型与向量库

## License

MIT
