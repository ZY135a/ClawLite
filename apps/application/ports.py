from abc import ABC, abstractmethod
from apps.domain.events import InboundEvent
from apps.domain.messages import OutboundMessage


class EventNormalizer(ABC):
    @abstractmethod
    def normalize(self, raw_event) -> InboundEvent:
        """将原始事件规范化为 InboundEvent。"""
        raise NotImplementedError


class MessageSender(ABC):
    @abstractmethod
    def send(self, message: OutboundMessage) -> None:
        """发送出站消息。"""
        raise NotImplementedError


class EventRepository(ABC):
    @abstractmethod
    def save(self, event: InboundEvent) -> None:
        """持久化入站事件。"""
        raise NotImplementedError


class ReplyGenerator(ABC):
    @abstractmethod
    def generate(self, event: InboundEvent) -> OutboundMessage:
        """根据入站事件生成回复消息。"""
        raise NotImplementedError


class OutboxRepository(ABC):
    @abstractmethod
    def enqueue_reply(self, event: InboundEvent) -> None:
        """保存待处理的回复任务。"""
        raise NotImplementedError

    @abstractmethod
    def fetch_pending(self, limit: int) -> list[dict]:
        """拉取待处理任务。"""
        raise NotImplementedError

    @abstractmethod
    def mark_sent(self, job_id: int) -> None:
        """标记任务已发送。"""
        raise NotImplementedError

    @abstractmethod
    def mark_failed(self, job_id: int, err: str) -> None:
        """标记任务失败并记录错误。"""
        raise NotImplementedError
