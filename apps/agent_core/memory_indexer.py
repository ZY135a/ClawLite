from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import jieba
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.postgres import PGVectorStore

from apps.infrastructure.connector import Database, DbConfig


@dataclass(frozen=True)
class MemoryIndexerConfig:
    """索引配置。"""
    memory_root: Path
    vector_table: str = "memory_vectors"
    fts_table: str = "memory_chunks"
    chunk_size: int = 512
    chunk_overlap: int = 80
    embed_dim: int = 1024  # bge-m3 维度
    insert_batch_size: int = 128


class MemoryIndexer:
    """记忆索引器：切块 + 向量写入 + FTS 写入 + 增量更新。"""

    def __init__(self, dsn: str, config: MemoryIndexerConfig) -> None:
        self.dsn = dsn
        self.config = config

    # ---------------------------
    # 文件扫描与增量判断
    # ---------------------------

    def list_memory_files(self) -> list[Path]:
        """列出 MEMORY.md + memory/*.md。"""
        root = self.config.memory_root
        files: list[Path] = []
        long_term = root / "MEMORY.md"
        if long_term.exists():
            files.append(long_term)
        files.extend(sorted(root.glob("*.md")))
        return files

    def file_hash(self, path: Path) -> str:
        """计算文件内容 hash。"""
        data = path.read_bytes()
        return hashlib.sha256(data).hexdigest()

    def needs_reindex(self, conn, path: Path, new_hash: str) -> bool:
        """判断文件是否需要重建索引。"""
        sql = "SELECT file_hash FROM memory_files WHERE path=%s"
        with conn.cursor() as cur:
            cur.execute(sql, (str(path),))
            row = cur.fetchone()
        return (row is None) or (row["file_hash"] != new_hash)


    def update_file_hash(self, conn, path: Path, new_hash: str) -> None:
        """更新文件 hash 记录。"""
        sql = """
        INSERT INTO memory_files (path, file_hash, last_indexed_at)
        VALUES (%s, %s, now())
        ON CONFLICT (path) DO UPDATE SET
            file_hash=EXCLUDED.file_hash,
            last_indexed_at=now()
        """
        with conn.cursor() as cur:
            cur.execute(sql, (str(path), new_hash))

    # ---------------------------
    # 切块与行号
    # ---------------------------

    def split_file_to_nodes(self, path: Path):
        """
        将文件切块为 nodes。
        SentenceSplitter 会给 node 填充 start_char_idx / end_char_idx。
        """
        text = path.read_text(encoding="utf-8")
        doc = Document(text=text, metadata={"path": str(path)}, doc_id=str(path))
        splitter = SentenceSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        nodes = splitter.get_nodes_from_documents([doc])
        self._attach_line_numbers(nodes, text)
        return nodes

    def _char_idx_to_line(self, text: str, char_idx: Optional[int]) -> Optional[int]:
        """将字符索引转为 1-based 行号。"""
        if char_idx is None or char_idx < 0:
            return None
        return text.count("\n", 0, char_idx) + 1

    def _attach_line_numbers(self, nodes, text: str) -> None:
        """根据 start/end char idx 生成 line_start / line_end。"""
        for node in nodes:
            start = getattr(node, "start_char_idx", None)
            end = getattr(node, "end_char_idx", None)
            line_start = self._char_idx_to_line(text, start)
            line_end = self._char_idx_to_line(text, end)
            node.metadata["line_start"] = line_start
            node.metadata["line_end"] = line_end

    # ---------------------------
    # 向量库与 FTS 写入
    # ---------------------------

    def _build_vector_store(self) -> PGVectorStore:
        """构建 PGVectorStore。"""
        cfg = DbConfig.from_env()
        return PGVectorStore.from_params(
            connection_string=cfg.sqlalchemy_url(),
            async_connection_string=cfg.async_sqlalchemy_url(),
            table_name=self.config.vector_table,
            embed_dim=self.config.embed_dim,
        )

    def _build_index(self, vector_store: PGVectorStore) -> VectorStoreIndex:
        """构建 VectorStoreIndex。"""
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        return VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)

    def _delete_fts_by_path(self, conn, path: Path) -> None:
        """删除旧的 FTS 记录，防止残留。"""
        sql = f"DELETE FROM {self.config.fts_table} WHERE path=%s"
        with conn.cursor() as cur:
            cur.execute(sql, (str(path),))

    def _build_fts_text(self, text: str) -> str:
        """中英混合分词，返回 FTS 文本。"""
        zh_tokens = [t for t in jieba.lcut(text) if t.strip()]
        en_tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
        tokens = [t for t in zh_tokens + en_tokens if t]
        return " ".join(tokens)

    def _upsert_fts(self, conn, node) -> None:
        """写入/更新 FTS 表。"""
        content = node.get_content()
        fts_text = self._build_fts_text(content)
        meta = node.metadata or {}

        sql = f"""
        INSERT INTO {self.config.fts_table}
            (node_id, path, line_start, line_end, content, fts_text, fts, metadata)
        VALUES
            (%s, %s, %s, %s, %s, %s, to_tsvector('simple', %s), %s)
        ON CONFLICT (node_id) DO UPDATE SET
            content=EXCLUDED.content,
            fts_text=EXCLUDED.fts_text,
            fts=EXCLUDED.fts,
            metadata=EXCLUDED.metadata
        """
        with conn.cursor() as cur:
            cur.execute(sql, (
                node.node_id,
                meta.get("path", ""),
                meta.get("line_start"),
                meta.get("line_end"),
                content,
                fts_text,
                fts_text,
                json.dumps(meta, ensure_ascii=False),
            ))

    # ---------------------------
    # 主流程
    # ---------------------------

    def reindex_all(self) -> None:
        """扫描所有记忆文件并进行增量索引。"""
        db = Database(DbConfig.from_env())
        vector_store = self._build_vector_store()
        index = self._build_index(vector_store)

        with db.connection() as conn:
            for path in self.list_memory_files():
                h = self.file_hash(path)
                if not self.needs_reindex(conn, path, h):
                    continue

                nodes = self.split_file_to_nodes(path)

                # 删除旧记录
                self._delete_fts_by_path(conn, path)
                index.delete_ref_doc(ref_doc_id=str(path), delete_from_docstore=False)

                # 写入向量
                index.insert_nodes(nodes, insert_batch_size=self.config.insert_batch_size)

                # 写入 FTS
                for node in nodes:
                    self._upsert_fts(conn, node)

                # 更新 hash
                self.update_file_hash(conn, path, h)

    def reindex_path(self, path: Path) -> None:
        """只重建单个文件索引。"""
        if not path.exists():
            return

        db = Database(DbConfig.from_env())
        vector_store = self._build_vector_store()
        index = self._build_index(vector_store)

        with db.connection() as conn:
            h = self.file_hash(path)
            if not self.needs_reindex(conn, path, h):
                return

            nodes = self.split_file_to_nodes(path)

            # 删除旧记录
            self._delete_fts_by_path(conn, path)
            index.delete_ref_doc(ref_doc_id=str(path), delete_from_docstore=False)

            # 写入向量
            index.insert_nodes(nodes, insert_batch_size=self.config.insert_batch_size)

            # 写入 FTS
            for node in nodes:
                self._upsert_fts(conn, node)

            # 更新 hash
            self.update_file_hash(conn, path, h)
