from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

@dataclass(frozen=True)
class MemoryPaths:
    """记忆文件路径配置。"""
    root: Path

    @property
    def long_term(self) -> Path:
        """长期记忆文件路径（MEMORY.md）。"""
        return self.root / "MEMORY.md"

    def daily(self, dt: datetime) -> Path:
        """日记文件路径（YYYY-MM-DD.md）。"""
        return self.root / dt.strftime("%Y-%m-%d.md")


class MemoryFileStore:
    """记忆文件读写统一入口。"""

    def __init__(self, root: str) -> None:
        self.paths = MemoryPaths(Path(root))

    def _read_text(self, path: Path) -> str:
        """读取文本内容（文件不存在返回空）。"""
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def _append_text(self, path: Path, content: str) -> None:
        """追加写入文本，确保换行与目录存在。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(content.rstrip() + "\n")

    def load_bootstrap_memory(self) -> str:
        """
        启动时加载：
        - MEMORY.md（长期）
        - 今日 + 昨日 daily
        """
        today = datetime.now()
        yesterday = today - timedelta(days=1)

        parts = [
            self._read_text(self.paths.long_term),
            self._read_text(self.paths.daily(today)),
            self._read_text(self.paths.daily(yesterday)),
        ]
        return "\n\n".join([p for p in parts if p.strip()])

    def write_long_term(self, content: str) -> None:
        """写入长期记忆。"""
        self._append_text(self.paths.long_term, content)

    def write_daily(self, content: str, dt: datetime | None = None) -> None:
        """写入日常记忆（默认今天）。"""
        dt = dt or datetime.now()
        self._append_text(self.paths.daily(dt), content)

    def read_range(self, path: str, line_start: int, line_end: int) -> str:
        """
        按行读取文本片段（用于 memory_get）。
        line_start/line_end 为 1-based。
        """
        p = Path(path)
        if not p.exists():
            return ""

        with p.open("r", encoding="utf-8") as f:
            lines = f.readlines()

        # 防御边界
        s = max(1, line_start)
        e = min(len(lines), line_end)
        if s > e:
            return ""
        return "".join(lines[s - 1 : e])
