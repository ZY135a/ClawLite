import uuid
import json
from typing import Iterable, Optional, List, Literal

from pydantic import BaseModel, Field
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langchain_core.callbacks import BaseCallbackHandler

from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.prebuilt import ToolNode, tools_condition

from apps.application.ports import ReplyGenerator
from apps.domain.events import InboundEvent
from apps.domain.messages import OutboundMessage


class DeepSeekRequestLogger(BaseCallbackHandler):
    """Print requests sent to DeepSeek (messages + model config)."""

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        """Triggered when the chat model starts; messages is List[List[BaseMessage]]."""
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


class MemoryRouteDecision(BaseModel):
    """Structured output for memory routing + optional write decision."""
    use_memory: bool = Field(..., description="Whether to retrieve memory")
    query: str = Field("", description="Memory retrieval query")
    should_write: bool = Field(False, description="Whether to write memory")
    write_target: Literal["long_term", "daily"] = Field("long_term")
    write_content: str = Field("", description="Content to write")
    write_tags: List[str] = Field(default_factory=list)


class GraphState(MessagesState):
    """Graph state with memory decisions and react_done flag."""
    memory_query: Optional[str] = None
    memory_context: Optional[str] = None
    memory_should_write: bool = False
    memory_write_target: str = "long_term"
    memory_write_content: str = ""
    memory_write_tags: List[str] = []
    llm_input_messages: Optional[List[BaseMessage]] = None
    react_done: bool = False  # react_executor 完成标记


def build_react_executor_graph(llm, action_tools: list, max_steps: int = 6):
    """
    Build a full ReAct subgraph:
    entry -> (tools|agent) -> tools -> agent -> ... -> END
    """
    class ReactExecState(MessagesState):
        """Subgraph state for ReAct loop."""
        step: int = 0
        max_steps: int = 6

    llm_with_tools = llm.bind_tools(action_tools) if action_tools else llm

    def entry_node(state: dict):
        """Entry node; no modification, just routing."""
        return {}

    def entry_router(state: dict) -> str:
        """
        If there are tool_calls already, go to tools; otherwise go to agent.
        """
        messages = state.get("messages", [])
        if not messages:
            return "agent"
        return "tools" if tools_condition(state) == "tools" else "agent"

    def react_agent_node(state: dict):
        """Internal ReAct agent: produce tool_calls or final response."""
        messages = state.get("messages", [])
        ai_msg = llm_with_tools.invoke(messages)
        return {"messages": [ai_msg], "step": state.get("step", 0) + 1}

    def react_route(state: dict) -> str:
        """Continue tool loop or end."""
        step = state.get("step", 0)
        limit = state.get("max_steps", max_steps)
        if step >= limit:
            return "end"
        return "tools" if tools_condition(state) == "tools" else "end"

    builder = StateGraph(ReactExecState)
    builder.add_node("entry", entry_node)
    builder.add_node("agent", react_agent_node)
    builder.add_node("tools", ToolNode(action_tools, handle_tool_errors=True))

    builder.add_edge(START, "entry")
    builder.add_conditional_edges(
        "entry",
        entry_router,
        {"tools": "tools", "agent": "agent"},
    )
    builder.add_edge("tools", "agent")
    builder.add_conditional_edges(
        "agent",
        react_route,
        {"tools": "tools", "end": END},
    )

    return builder.compile()


def _build_agent_prompt() -> str:
    """System prompt for the main agent."""
    return (
        "You are a concise, reliable assistant.\n"
        "Use tools when needed.\n"
        "Do not reveal chain-of-thought. Provide final answers only.\n"
        "If tool outputs are present, use them to answer directly.\n"
    )


def _build_memory_prompt() -> str:
    """System prompt for memory routing/writing decision."""
    return (
        "You are a memory router and memory write decider.\n"
        "Use memory retrieval ONLY if the user question depends on past context, preferences, or stored facts.\n"
        "Write memory ONLY if the info is long-term valuable or the user explicitly requests saving.\n"
        "Output structured fields: use_memory, query, should_write, write_target, write_content, write_tags.\n"
    )


def _split_tools(tools: list) -> tuple[list, list]:
    """Split tools into memory tools and action tools."""
    memory_tools = [t for t in tools if t.name.startswith("memory_")]
    memory_names = {t.name for t in memory_tools}
    action_tools = [t for t in tools if t.name not in memory_names]
    return memory_tools, action_tools


def _safe_json_loads(text: str) -> list[dict]:
    """Parse JSON safely; return empty list on failure."""
    try:
        return json.loads(text)
    except Exception:
        return []


def build_chat_graph(
    llm: ChatDeepSeek,
    tools: Optional[Iterable] = None,
) -> StateGraph:
    """Build ReAct graph: route_memory -> agent -> react_executor -> agent -> END."""
    tool_list = list(tools or [])
    memory_tools, action_tools = _split_tools(tool_list)

    # Main agent can call tools; use no-tools model only when react_executor finished
    llm_with_tools = llm.bind_tools(action_tools) if action_tools else llm
    llm_no_tools = llm

    react_max_steps = 10

    # ---------------- route_memory ----------------
    def route_memory_node(state: dict):
        """Decide if memory retrieval/writing is needed."""
        if not memory_tools:
            return {"memory_query": None, "memory_should_write": False}

        decision_llm = llm_no_tools.with_structured_output(MemoryRouteDecision)
        sys = SystemMessage(content=_build_memory_prompt())

        messages = state.get("messages", [])
        last_user = messages[-1].content if messages else ""
        decision = decision_llm.invoke([sys, HumanMessage(content=last_user)])

        return {
            "memory_query": decision.query if decision.use_memory else None,
            "memory_should_write": decision.should_write,
            "memory_write_target": decision.write_target,
            "memory_write_content": decision.write_content,
            "memory_write_tags": decision.write_tags,
        }

    def route_memory_decider(state: dict) -> str:
        """Route to memory tools only if needed."""
        if state.get("memory_query") or state.get("memory_should_write"):
            return "use_memory"
        return "skip_memory"

    # ---------------- memory_tools ----------------
    def memory_tools_node(state: dict, config=None):
        """
        Execute memory_search/get/write and build memory_context.
        Uses all memory tools if available.
        """
        context_chunks: list[str] = []

        mem_search = next((t for t in memory_tools if t.name == "memory_search"), None)
        mem_get = next((t for t in memory_tools if t.name == "memory_get"), None)
        mem_write = next((t for t in memory_tools if t.name == "memory_write"), None)

        query = state.get("memory_query")
        should_write = state.get("memory_should_write")
        write_target = state.get("memory_write_target")
        write_content = state.get("memory_write_content")
        write_tags = state.get("memory_write_tags", [])

        # 1) Memory retrieval
        if query and mem_search:
            hits_json = mem_search.invoke({"query": query, "top_k": 4}, config=config)
            context_chunks.append(f"MemorySearchResults:\n{hits_json}")

            # Optional: read top1 details
            hits = _safe_json_loads(hits_json)
            if hits and mem_get:
                top = hits[0]
                detail = mem_get.invoke(
                    {"path": top["path"], "line_start": top["line_start"], "line_end": top["line_end"]},
                    config=config
                )
                context_chunks.append(f"Top1Detail:\n{detail}")

        # 2) Memory write
        if should_write and mem_write and write_content:
            write_result = mem_write.invoke(
                {"target": write_target, "content": write_content, "tags": write_tags},
                config=config
            )
            context_chunks.append(f"MemoryWrite:\n{write_result}")

        memory_context = "\n\n".join(context_chunks) if context_chunks else None
        return {"memory_context": memory_context}

    def build_memory_context_node(state: dict):
        """Compose system prompt + memory context into llm_input_messages."""
        sys = SystemMessage(content=_build_agent_prompt())
        msgs: List[BaseMessage] = [sys]

        memory_context = state.get("memory_context")
        if memory_context:
            msgs.append(SystemMessage(content=f"Memory:\n{memory_context}"))

        msgs.extend(state.get("messages", []))
        return {"llm_input_messages": msgs}

    # ---------------- agent ----------------
    def agent_node(state: dict):
        """
        Main agent:
        - If react_done is True, do not call LLM again.
        - Otherwise allow tool calling.
        """
        if state.get("react_done"):
            return {}

        msgs = state.get("llm_input_messages") or [SystemMessage(content=_build_agent_prompt()), *state.get("messages", [])]
        ai_msg = llm_with_tools.invoke(msgs)
        return {"messages": [ai_msg]}

    def route_tools_decider(state: dict) -> str:
        """Decide if tools are needed."""
        if state.get("react_done"):
            return "no_tool"

        messages = state.get("messages", [])
        last = messages[-1] if messages else None
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "need_tool"
        return "no_tool"

    # ---------------- react_executor ----------------
    react_executor_graph = build_react_executor_graph(llm, action_tools, max_steps=react_max_steps)

    def react_executor_node(state: dict, config=None):
        """
        Execute full ReAct subgraph and mark react_done=True.
        Memory context is injected as a system message for consistency.
        """
        base_msgs = state.get("messages", [])

        # Ensure there is a system prompt for the subgraph
        if base_msgs and isinstance(base_msgs[0], SystemMessage):
            msgs = list(base_msgs)
        else:
            msgs = [SystemMessage(content=_build_agent_prompt()), *base_msgs]

        # Inject memory context if available and not already present
        memory_context = state.get("memory_context")
        if memory_context:
            has_memory = any(
                isinstance(m, SystemMessage) and str(m.content).startswith("Memory:")
                for m in msgs
            )
            if not has_memory:
                msgs.insert(1, SystemMessage(content=f"Memory:\n{memory_context}"))

        result = react_executor_graph.invoke(
            {"messages": msgs, "max_steps": react_max_steps},
            config
        )
        return {"messages": result["messages"], "react_done": True}

    # ---------------- Graph ----------------
    builder = StateGraph(GraphState)
    builder.add_node("route_memory", route_memory_node)
    builder.add_node("memory_tools", memory_tools_node)
    builder.add_node("build_memory_context", build_memory_context_node)
    builder.add_node("agent", agent_node)
    builder.add_node("react_executor", react_executor_node)

    builder.add_edge(START, "route_memory")
    builder.add_conditional_edges(
        "route_memory",
        route_memory_decider,
        {"skip_memory": "agent", "use_memory": "memory_tools"},
    )

    builder.add_edge("memory_tools", "build_memory_context")
    builder.add_edge("build_memory_context", "agent")

    builder.add_conditional_edges(
        "agent",
        route_tools_decider,
        {"no_tool": END, "need_tool": "react_executor"},
    )

    builder.add_edge("react_executor", "agent")

    return builder


class LangGraphReplyGenerator(ReplyGenerator):
    """LangGraph-based reply generator."""
    def __init__(self, dsn: str, tools: Optional[Iterable] = None) -> None:
        """Initialize LLM, Graph and Checkpointer."""
        self.llm = ChatDeepSeek(model="deepseek-chat", temperature=0.7, max_retries=2)

        self._checkpointer_cm = PostgresSaver.from_conn_string(dsn)
        self.checkpointer = self._checkpointer_cm.__enter__()
        self.checkpointer.setup()

        builder = build_chat_graph(self.llm, tools=tools)
        self.graph = builder.compile(checkpointer=self.checkpointer)

    def close(self) -> None:
        """Close checkpointer explicitly."""
        self._checkpointer_cm.__exit__(None, None, None)

    def _thread_id(self, sender_open_id: str, chat_id: str) -> str:
        """Generate stable thread_id for conversation history."""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chat_id}:{sender_open_id}"))

    def generate(self, event: InboundEvent) -> OutboundMessage:
        """Generate reply (LangGraph entrypoint)."""
        if not event.text:
            return OutboundMessage(
                chat_id=event.chat_id,
                message_id=event.message_id,
                chat_type=event.chat_type,
                text="",
            )

        inputs = {
            "messages": [
                HumanMessage(content=event.text),
            ]
        }

        config = {
            "configurable": {
                "thread_id": self._thread_id(event.sender_open_id, event.chat_id),
                "session_id": f"{event.chat_id}:{event.sender_open_id}",
                "owner_id": event.sender_open_id,
                "memory_scope": "user",
            },
            "callbacks": [DeepSeekRequestLogger()],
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
