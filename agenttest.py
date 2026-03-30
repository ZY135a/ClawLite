# 直接在终端里临时运行，或放到 agenttest.py 执行
from langchain.tools import tool
from apps.agent_core.reply_generator import build_chat_graph

class DummyLLM:
    """只用于构图，不会真正调用模型。"""
    def bind_tools(self, tools):
        return self
    def with_structured_output(self, schema):
        return self
    def invoke(self, messages):
        raise RuntimeError("DummyLLM is for graph visualization only.")

@tool
def memory_search(query: str, top_k: int = 4) -> str:
    """占位记忆检索工具"""
    return "[]"

@tool
def memory_get(path: str, line_start: int, line_end: int) -> str:
    """占位记忆读取工具"""
    return ""

@tool
def memory_write(target: str, content: str, tags: list[str]) -> str:
    """占位记忆写入工具"""
    return "ok"

@tool
def action_tool() -> str:
    """占位业务工具"""
    return "ok"

builder = build_chat_graph(
    DummyLLM(),
    tools=[memory_search, memory_get, memory_write, action_tool]
)

graph = builder.compile()
print(graph.get_graph().draw_mermaid())
