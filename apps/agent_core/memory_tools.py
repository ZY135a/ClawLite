from __future__ import annotations

import json
from typing import Optional

from pydantic import BaseModel, Field
from langchain.tools import tool
from langchain_core.runnables import RunnableConfig

from apps.agent_core.memory_retriever import HybridMemoryRetriever, MemorySearchConfig
from apps.agent_core.file_store import MemoryFileStore
from apps.infrastructure.connector import DbConfig
from apps.agent_core.memory_writer import MemoryWriter

class MemoryWriteInput(BaseModel):
    """写入记忆输入。"""
    target: str = Field(..., description="long_term 或 daily")
    content: str = Field(..., description="要写入的内容")
    tags: list[str] = Field(default_factory=list)


class MemorySearchInput(BaseModel):
    """记忆检索输入。"""
    query: str = Field(..., description="检索问题")
    top_k: int = Field(6, description="返回候选数量")


class MemoryGetInput(BaseModel):
    """记忆精读输入。"""
    path: str = Field(..., description="文件路径")
    line_start: int = Field(..., description="起始行号")
    line_end: int = Field(..., description="结束行号")


def _get_owner_scope(config: Optional[RunnableConfig]) -> tuple[str, str]:
    """从 RunnableConfig 读取 owner_id 与 scope。"""
    if not config:
        return "", "user"
    conf = config.get("configurable", {})
    return conf.get("owner_id", ""), conf.get("memory_scope", "user")


def build_memory_tools(
    memory_root: str = r"D:\DL_Data\SOLO\ClawLite\memory",
) -> list:
    """
    构建记忆工具：
    - memory_search：混合检索
    - memory_get：精确读取
    """
    retriever = HybridMemoryRetriever(
        dsn=DbConfig.from_env().sqlalchemy_url(),
        config=MemorySearchConfig(),
    )
    store = MemoryFileStore(memory_root)
    writer = MemoryWriter(store)

    @tool(args_schema=MemorySearchInput)
    def memory_search(query: str, top_k: int = 6, config: RunnableConfig = None) -> str:
        """
        混合检索记忆片段，返回 JSON 列表。
        """
        # owner_id 与 scope 可用于后续扩展过滤逻辑
        owner_id, scope = _get_owner_scope(config)
        hits = retriever.search(query)
        # 这里只截断 top_k
        hits = hits[:top_k]
        return json.dumps([h.model_dump() for h in hits], ensure_ascii=False)

    @tool(args_schema=MemoryGetInput)
    def memory_get(path: str, line_start: int, line_end: int, config: RunnableConfig = None) -> str:
        """
        按行读取记忆文件内容。
        """
        return store.read_range(path, line_start, line_end)
    
    @tool(args_schema=MemoryWriteInput)
    def memory_write(target: str, content: str, tags: list[str], config: RunnableConfig = None) -> str:
        """
        写入记忆文件并标记索引刷新。
        """
        if target == "long_term":
            result = writer.write_long_term(content, tags)
        else:
            result = writer.write_daily(content, tags)
        return f"ok: path={result.path}, bytes={result.bytes_written}"


    return [memory_search, memory_get,memory_write]
