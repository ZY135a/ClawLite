import logging
from apps.domain.events import InboundEvent
from apps.application.ports import EventRepository, OutboxRepository

logger = logging.getLogger(__name__)


class InboundEventService:
    def __init__(self, event_repo: EventRepository, outbox_repo: OutboxRepository) -> None:
        self.event_repo = event_repo
        self.outbox_repo = outbox_repo

    def handle(self, event: InboundEvent) -> None:
        """保存事件；仅对私聊文本入队。"""
        self.event_repo.save(event)

        if event.chat_type != "p2p":
            logger.info("skip non-p2p event message_id=%s", event.message_id)
            return
        if not event.text:
            logger.info("skip empty text message_id=%s", event.message_id)
            return

        self.outbox_repo.enqueue_reply(event)
