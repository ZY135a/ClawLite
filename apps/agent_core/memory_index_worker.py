from __future__ import annotations

import time
from pathlib import Path
from dataclasses import dataclass

from apps.infrastructure.connector import Database, DbConfig
from apps.agent_core.memory_indexer import MemoryIndexer, MemoryIndexerConfig


@dataclass(frozen=True)
class MemoryIndexWorkerConfig:
    """索引刷新配置。"""
    debounce_seconds: int = 5
    poll_interval: float = 2.0
    batch_size: int = 10


class MemoryIndexWorker:
    """索引刷新 Worker，支持 debounce。"""

    def __init__(self, indexer: MemoryIndexer, config: MemoryIndexWorkerConfig) -> None:
        self.indexer = indexer
        self.config = config
        self.db = Database(DbConfig.from_env())

    def _fetch_due_paths(self) -> list[str]:
        """获取到期的 dirty 路径。"""
        sql = """
        SELECT path
        FROM memory_dirty
        WHERE updated_at <= now() - (%s * interval '1 second')
        ORDER BY updated_at
        LIMIT %s
        """
        with self.db.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (self.config.debounce_seconds, self.config.batch_size))
                return [row["path"] for row in cur.fetchall()]


    def _clear_path(self, path: str) -> None:
        """清理 dirty 标记。"""
        sql = "DELETE FROM memory_dirty WHERE path=%s"
        with self.db.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (path,))

    def process_once(self) -> None:
        """处理一批 dirty 文件。"""
        paths = self._fetch_due_paths()
        for p in paths:
            self.indexer.reindex_path(Path(p))
            self._clear_path(p)

    def run_forever(self) -> None:
        """循环刷新索引。"""
        while True:
            self.process_once()
            time.sleep(self.config.poll_interval)
