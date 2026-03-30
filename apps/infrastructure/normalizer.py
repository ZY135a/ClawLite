import json
from typing import Literal

from lark_oapi.api.im.v1 import P2ImMessageReceiveV1
from apps.domain.events import InboundEvent


class FeishuMessageNormalizer:
    def normalize(self, data: P2ImMessageReceiveV1) -> InboundEvent:
        message = data.event.message
        sender = data.event.sender

        text = None
        if message.message_type == "text":
            try:
                text = json.loads(message.content).get("text")
            except Exception:
                text = None

        if message.chat_type == "p2p":
            chat_type: Literal["p2p", "group", "unknown"] = "p2p"
        elif message.chat_type == "group":
            chat_type = "group"
        else:
            chat_type = "unknown"

        raw_event = {
            "message_id": message.message_id,
            "chat_id": message.chat_id,
            "chat_type": message.chat_type,
            "message_type": message.message_type,
            "content": message.content,
            "sender_open_id": sender.sender_id.open_id,
        }

        return InboundEvent(
            source_event_type="im.message.receive_v1",
            message_id=message.message_id,
            chat_id=message.chat_id,
            chat_type=chat_type,
            sender_open_id=sender.sender_id.open_id,
            text=text,
            raw_event=raw_event,
        )