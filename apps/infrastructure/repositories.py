import logging
from psycopg.types.json import Jsonb
from apps.application.ports import EventRepository, OutboxRepository
from apps.domain.events import InboundEvent
from apps.infrastructure.connector import Database
from pydantic import ValidationError

logger = logging.getLogger(__name__)


def _event_to_dict(event: InboundEvent) -> dict:
    """兼容 pydantic v1/v2 的序列化。"""
    try:
        return event.model_dump()
    except AttributeError:
        return event.dict()


class PostgresEventRepository(EventRepository):
    def __init__(self, db: Database) -> None:
        self.db = db

    def save(self, event: InboundEvent) -> None:
        """保存入站事件，message_id 去重。"""
        sql = """
        INSERT INTO inbound_events (
            source, source_event_type, message_id,
            chat_id, chat_type, sender_open_id,
            text, raw_event
        ) VALUES (
            %(source)s, %(source_event_type)s, %(message_id)s,
            %(chat_id)s, %(chat_type)s, %(sender_open_id)s,
            %(text)s, %(raw_event)s
        )
        ON CONFLICT (message_id) DO NOTHING
        """
        params = {
            "source": event.source,
            "source_event_type": event.source_event_type,
            "message_id": event.message_id,
            "chat_id": event.chat_id,
            "chat_type": event.chat_type,
            "sender_open_id": event.sender_open_id,
            "text": event.text,
            "raw_event": Jsonb(event.raw_event),
        }
        with self.db.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
        logger.info("saved inbound_event message_id=%s", event.message_id)


class PostgresOutboxRepository(OutboxRepository):
    def __init__(self, db: Database) -> None:
        self.db = db

    def enqueue_reply(self, event: InboundEvent) -> None:
        """确保 event 进入 payload。"""
        payload = {
            "event": event.model_dump() if hasattr(event, "model_dump") else event.dict(),
            "version": 1,
        }
        sql = """
        INSERT INTO outbox (
            message_id, chat_id, chat_type, payload, status
        ) VALUES (
            %(message_id)s, %(chat_id)s, %(chat_type)s, %(payload)s, 'pending'
        )
        ON CONFLICT (message_id) DO NOTHING
        """
        params = {
            "message_id": event.message_id,
            "chat_id": event.chat_id,
            "chat_type": event.chat_type,
            "payload": Jsonb(payload),
        }
        with self.db.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
        logger.info("enqueue outbox message_id=%s", event.message_id)

    def fetch_pending(self, limit: int) -> list[dict]:
        """获取待处理任务并校验 payload。"""
        sql_select = """
        SELECT id, payload, attempts
        FROM outbox
        WHERE status='pending' AND next_run_at <= now()
        ORDER BY created_at
        LIMIT %(limit)s
        FOR UPDATE SKIP LOCKED
        """
        sql_mark_processing = """
        UPDATE outbox
        SET status='processing', attempts=attempts+1
        WHERE id = ANY(%(ids)s)
        """
        sql_mark_failed = """
        UPDATE outbox
        SET status='failed', last_error=%(err)s
        WHERE id=%(id)s
        """

        jobs: list[dict] = []
        with self.db.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql_select, {"limit": limit})
                rows = cur.fetchall()
                if not rows:
                    return []

                ids = [row["id"] for row in rows]
                cur.execute(sql_mark_processing, {"ids": ids})

                for row in rows:
                    payload = row["payload"] or {}
                    event_data = payload.get("event")
                    if not event_data:
                        cur.execute(sql_mark_failed, {"id": row["id"], "err": "missing event payload"})
                        continue

                    try:
                        event = InboundEvent(**event_data)
                    except ValidationError as e:
                        cur.execute(sql_mark_failed, {"id": row["id"], "err": str(e)})
                        continue

                    jobs.append({"id": row["id"], "event": event, "attempts": row["attempts"]})
        return jobs

    def mark_sent(self, job_id: int) -> None:
        """标记任务已发送。"""
        sql = """
        UPDATE outbox
        SET status='sent', sent_at=now()
        WHERE id=%(id)s
        """
        with self.db.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, {"id": job_id})

    def mark_failed(self, job_id: int, err: str) -> None:
        """标记失败并设置重试时间。"""
        sql = """
        UPDATE outbox
        SET status='pending',
            last_error=%(err)s,
            next_run_at=now() + interval '30 seconds'
        WHERE id=%(id)s
        """
        with self.db.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, {"id": job_id, "err": err})
