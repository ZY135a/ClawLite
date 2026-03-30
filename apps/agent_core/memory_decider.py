from __future__ import annotations

import json
from typing import Literal, List

from pydantic import BaseModel, ValidationError
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_deepseek import ChatDeepSeek


class MemoryDecision(BaseModel):
    """记忆写入决策结构。"""
    should_write: bool
    target: Literal["long_term", "daily"]
    content: str
    tags: List[str] = []


class MemoryDecider:
    """用 LLM 进行记忆写入决策（结构化输出）。"""

    def __init__(self) -> None:
        self.llm = ChatDeepSeek(model="deepseek-chat", temperature=0.1, max_retries=2)

    def decide(self, user_text: str, assistant_text: str) -> MemoryDecision:
        """根据对话内容判断是否写入记忆。"""
        sys = SystemMessage(content=(
            "你是记忆写入决策器。"
            "仅当信息具有长期价值（偏好、固定事实、长期目标、重要约定）时才写入。"
            "输出 JSON，字段为 should_write, target, content, tags。"
            "target 只能是 long_term 或 daily。"
        ))
        human = HumanMessage(content=json.dumps({
            "user_text": user_text,
            "assistant_text": assistant_text
        }, ensure_ascii=False))

        resp = self.llm.invoke([sys, human]).content

        try:
            data = json.loads(resp)
            return MemoryDecision(**data)
        except (json.JSONDecodeError, ValidationError):
            return MemoryDecision(
                should_write=False,
                target="daily",
                content="",
                tags=[]
            )
