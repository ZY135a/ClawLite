import json
import lark_oapi as lark
from lark_oapi.api.im.v1 import (
    CreateMessageRequest,
    CreateMessageRequestBody,
    ReplyMessageRequest,
    ReplyMessageRequestBody,
)

from apps.domain.messages import OutboundMessage
from apps.application.ports import MessageSender


class FeishuMessageSender(MessageSender):
    def __init__(self, client: lark.Client) -> None:
        self.client = client

    def send(self, message: OutboundMessage) -> None:
        content = json.dumps({"text": message.text}, ensure_ascii=False)

        if message.chat_type == "p2p":
            request = (
                CreateMessageRequest.builder()
                .receive_id_type("chat_id")
                .request_body(
                    CreateMessageRequestBody.builder()
                    .receive_id(message.chat_id)
                    .msg_type("text")
                    .content(content)
                    .build()
                )
                .build()
            )
            response = self.client.im.v1.message.create(request)
        else:
            request = (
                ReplyMessageRequest.builder()
                .message_id(message.message_id)
                .request_body(
                    ReplyMessageRequestBody.builder()
                    .msg_type("text")
                    .content(content)
                    .build()
                )
                .build()
            )
            response = self.client.im.v1.message.reply(request)

        if not response.success():
            raise RuntimeError(
                f"send failed: code={response.code}, msg={response.msg}, log_id={response.get_log_id()}"
            )