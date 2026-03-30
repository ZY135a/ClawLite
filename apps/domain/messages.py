from pydantic import BaseModel


class OutboundMessage(BaseModel):
    chat_id: str
    message_id: str
    #event_id: str
    chat_type: str
    text: str