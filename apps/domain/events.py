from typing import Literal
from pydantic import BaseModel


class InboundEvent(BaseModel):
    source: Literal["feishu"] = "feishu"
    source_event_type: str
    #event_id: str
    message_id: str
    chat_id: str
    chat_type: Literal["p2p", "group", "unknown"]
    sender_open_id: str
    text: str | None = None
    raw_event: dict