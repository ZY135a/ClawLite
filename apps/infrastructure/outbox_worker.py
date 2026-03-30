import time
import logging
from apps.application.ports import OutboxRepository, ReplyGenerator, MessageSender

logger = logging.getLogger(__name__)


class OutboxWorker:
    def __init__(self, outbox_repo: OutboxRepository, reply_generator: ReplyGenerator, sender: MessageSender) -> None:
        """初始化 worker，负责从 outbox 拉取任务并发送。"""
        self.outbox_repo = outbox_repo
        self.reply_generator = reply_generator
        self.sender = sender

    def process_once(self, limit: int = 10) -> None:
        """处理一批任务。"""
        jobs = self.outbox_repo.fetch_pending(limit)
        for job in jobs:
            try:
                event = job["event"]
                message = self.reply_generator.generate(event)
                if message.text:
                    self.sender.send(message)
                self.outbox_repo.mark_sent(job["id"])
                logger.info("outbox sent id=%s", job["id"])
            except Exception as e:
                self.outbox_repo.mark_failed(job["id"], str(e))
                logger.exception("outbox failed id=%s", job["id"])

    def run_forever(self, poll_interval: float = 1.0) -> None:
        """循环拉取任务，适合独立进程运行。"""
        while True:
            self.process_once(limit=10)
            time.sleep(poll_interval)
