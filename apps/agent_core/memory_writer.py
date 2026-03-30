from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from apps.agent_core.file_store import MemoryFileStore
from apps.infrastructure.connector import Database, DbConfig


@dataclass(frozen=True)
class MemoryWriteResult:
    """写入结果。"""
    path: str
    bytes_written: int


class MemoryWriter:
    """记忆写入器：写文件 + 标记 dirty。"""

    def __init__(self, store: MemoryFileStore, db: Optional[Database] = None) -> None:
        self.store = store
        self.db = db or Database(DbConfig.from_env())

    def _format_entry(self, content: str, tags: Optional[List[str]] = None) -> str:
        """统一格式化 Markdown 记忆条目。"""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        tag_str = ""
        if tags:
            tag_str = " " + " ".join(f"#{t}" for t in tags)
        return f"- [{ts}] {content.strip()}{tag_str}"

    def _mark_dirty(self, path: Path) -> None:
        """标记 dirty，触发索引刷新。"""
        sql = """
        INSERT INTO memory_dirty (path, updated_at)
        VALUES (%s, now())
        ON CONFLICT (path) DO UPDATE SET
            updated_at=now()
        """
        with self.db.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (str(path),))

    def write_long_term(self, content: str, tags: Optional[List[str]] = None) -> MemoryWriteResult:
        """写入长期记忆。"""
        entry = self._format_entry(content, tags)
        path = self.store.paths.long_term
        self.store.write_long_term(entry)
        self._mark_dirty(path)
        return MemoryWriteResult(path=str(path), bytes_written=len(entry.encode("utf-8")))

    def write_daily(self, content: str, tags: Optional[List[str]] = None) -> MemoryWriteResult:
        """写入日常记忆。"""
        entry = self._format_entry(content, tags)
        path = self.store.paths.daily(datetime.now())
        self.store.write_daily(entry)
        self._mark_dirty(path)
        return MemoryWriteResult(path=str(path), bytes_written=len(entry.encode("utf-8")))
