# ClawLite

ClawLite 是一个基于飞书（Lark）事件接入的智能助手项目，使用 LangChain + LangGraph 构建对话与工具流，结合 Postgres 与向量检索实现可扩展的记忆系统。

**Features**
- 飞书 WS 事件接入与消息规范化
- Outbox 模式异步回复与失败重试
- LangGraph 精简 ReAct 结构 + 工具调用
- 记忆索引（LlamaIndex + bge-m3）
- 可选沙箱工具（FastAPI + Playwright）

**Project Layout**
- `main.py` 入口与线程编排
- `apps/application` 用例与端口抽象
- `apps/domain` 领域模型
- `apps/infrastructure` 数据库/事件/发送/工作者实现
- `apps/agent_core` LLM、记忆、工具与索引
- `sandbox` 沙箱服务（可选）
- `memory` 记忆文件目录（建议谨慎提交）

**Quickstart**
```bash
# 1) 创建虚拟环境
python -m venv .venv

# 2) 激活虚拟环境（Windows）
.venv\Scripts\Activate.ps1

# 3) 安装依赖
pip install -r requirements.txt
