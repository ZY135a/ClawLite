from lark_oapi.api.im.v1 import P2ImMessageReceiveV1

from apps.application.services import InboundEventService
from apps.infrastructure.normalizer import FeishuMessageNormalizer

import logging
logger = logging.getLogger(__name__)

class FeishuEventHandler:
    def __init__(
        self,
        normalizer: FeishuMessageNormalizer,
        event_service: InboundEventService,
    ) -> None:
        self.normalizer = normalizer
        self.event_service = event_service

    def handle_message(self, data: P2ImMessageReceiveV1) -> None:
        logger.info("handle_message triggered")
        event = self.normalizer.normalize(data)
        self.event_service.handle(event)