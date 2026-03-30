import uuid
from typing import Iterable, Optional

from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from langchain_core.callbacks import BaseCallbackHandler

from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.prebuilt import ToolNode, tools_condition

from apps.application.ports import ReplyGenerator
from apps.domain.events import InboundEvent
from apps.domain.messages import OutboundMessage


class DeepSeekRequestLogger(BaseCallbackHandler):
    """打印发送给 DeepSeek 的请求内容（messages + model config）。"""

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        """chat model 开始调用时触发，messages 是 List[List[BaseMessage]]."""
        print("===== DeepSeek Request START =====")
        print("serialized/model:", serialized)

        batch = messages[0] if messages else []
        for i, msg in enumerate(batch):
            data = msg.model_dump() if hasattr(msg, "model_dump") else msg.dict()
            print(f"[{i}] role={data.get('type')} content={data.get('content')}")

        params = kwargs.get("invocation_params")
        if params:
            print("invocation_params:", params)

        print("===== DeepSeek Request END =====")


class GraphState(MessagesState):
    """LangGraph 对话状态，仅使用 messages。"""
    pass


def _build_system_prompt() -> str:
    """构建系统提示词，指导 ReAct 风格的工具使用。"""
    return (
        "你是一个简洁、可靠的助手。\n"
        "当需要外部信息或操作时使用工具。\n"
        "不要展示推理过程，只输出最终答案。\n"
        "如果工具返回结果，请直接结合结果回答用户。\n"
    )


def build_chat_graph(
    llm: ChatDeepSeek,
    tools: Optional[Iterable] = None,
) -> StateGraph:
    """
    构建精简 ReAct 图：
    START -> agent -> (tools? -> agent) -> END
    """
    tool_list = list(tools or [])

    # 将工具绑定到 LLM，允许生成 tool_calls
    if tool_list:
        llm = llm.bind_tools(tool_list)

    def agent_node(state: dict):
        """调用 LLM 并返回 AIMessage。"""
        messages = state.get("messages", [])
        response = llm.invoke(messages)
        return {"messages": [response]}

    builder = StateGraph(GraphState)
    builder.add_node("agent", agent_node)

    if tool_list:
        # ToolNode 负责执行工具并把结果写回 messages
        builder.add_node("tools", ToolNode(tool_list, handle_tool_errors=True))
        builder.add_edge(START, "agent")
        # tools_condition: 有 tool_calls -> tools，否则 -> END
        builder.add_conditional_edges("agent", tools_condition)
        builder.add_edge("tools", "agent")
    else:
        builder.add_edge(START, "agent")
        builder.add_edge("agent", END)

    return builder


class LangGraphReplyGenerator(ReplyGenerator):
    """LangGraph 版回复生成器（精简 ReAct）。"""
    def __init__(self, dsn: str, tools: Optional[Iterable] = None) -> None:
        """初始化 LLM、Graph 和 Checkpointer。"""
        self.llm = ChatDeepSeek(model="deepseek-chat", temperature=0.7, max_retries=2)

        # PostgresSaver 第一次使用需 setup()
        self._checkpointer_cm = PostgresSaver.from_conn_string(dsn)
        self.checkpointer = self._checkpointer_cm.__enter__()
        self.checkpointer.setup()

        builder = build_chat_graph(self.llm, tools=tools)
        self.graph = builder.compile(checkpointer=self.checkpointer)

    def close(self) -> None:
        """显式关闭 checkpointer（建议进程退出时调用）。"""
        self._checkpointer_cm.__exit__(None, None, None)

    def _thread_id(self, sender_open_id: str, chat_id: str) -> str:
        """生成稳定 thread_id，保证同一会话可恢复历史。"""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chat_id}:{sender_open_id}"))

    def generate(self, event: InboundEvent) -> OutboundMessage:
        """生成回复（LangGraph 入口）。"""
        if not event.text:
            return OutboundMessage(
                chat_id=event.chat_id,
                message_id=event.message_id,
                chat_type=event.chat_type,
                text="",
            )

        inputs = {
            "messages": [
                SystemMessage(content=_build_system_prompt()),
                HumanMessage(content=event.text),
            ]
        }

        config = {
            "configurable": {
                "thread_id": self._thread_id(event.sender_open_id, event.chat_id),
                "session_id": f"{event.chat_id}:{event.sender_open_id}",
                # 让 memory_tools 可用（如果你传入了 memory_tools）
                "owner_id": event.sender_open_id,
                "memory_scope": "user",
            },
            "callbacks": [DeepSeekRequestLogger()],
            # 可选：限制递归深度，避免异常循环
            "recursion_limit": 10,
        }

        result = self.graph.invoke(inputs, config)
        last_msg = result["messages"][-1]
        reply_text = getattr(last_msg, "content", "")

        return OutboundMessage(
            chat_id=event.chat_id,
            message_id=event.message_id,
            chat_type=event.chat_type,
            text=reply_text,
        )
