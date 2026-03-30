from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.vector_stores.postgres import PGVectorStore

from apps.infrastructure.connector import Database, DbConfig


class MemoryHit(BaseModel):
    """混合检索命中结果。"""
    node_id: str
    path: str
    line_start: Optional[int]
    line_end: Optional[int]
    snippet: str
    score: float


@dataclass(frozen=True)
class MemorySearchConfig:
    """混合检索配置。"""
    vector_table: str = "memory_vectors"
    fts_table: str = "memory_chunks"
    vector_top_k: int = 5
    fts_top_k: int = 5
    fusion_top_k: int = 6
    rrf_k: int = 60
    embed_dim: int = 1024  # bge-m3 维度


class HybridMemoryRetriever:
    """混合检索：向量 + FTS + RRF 融合。"""

    def __init__(self, dsn: str, config: MemorySearchConfig) -> None:
        self.dsn = dsn
        self.config = config
        self._index = None

    # ---------------------------
    # 向量检索
    # ---------------------------

    def _build_index(self) -> VectorStoreIndex:
        """构建向量索引（仅初始化一次）。"""
        if self._index is not None:
            return self._index
        
        vector_store = PGVectorStore.from_params(
        connection_string=self.dsn,
        async_connection_string=DbConfig.from_env().async_sqlalchemy_url(),
        table_name=self.config.vector_table,
        embed_dim=self.config.embed_dim,
         )

        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        self._index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            storage_context=storage_context,
        )
        return self._index

    def _vector_search(self, query: str, top_k: int) -> list[str]:
        """向量检索，返回 node_id 列表。"""
        index = self._build_index()
        retriever = index.as_retriever(similarity_top_k=top_k)
        results = retriever.retrieve(query)
        return [r.node.node_id for r in results]

    # ---------------------------
    # FTS 检索
    # ---------------------------

    def _fts_search(self, query: str, top_k: int) -> list[str]:
        """FTS 检索，返回 node_id 列表。"""
        sql = f"""
        SELECT node_id
        FROM {self.config.fts_table}
        WHERE fts @@ websearch_to_tsquery('simple', %s)
        ORDER BY ts_rank_cd(fts, websearch_to_tsquery('simple', %s)) DESC
        LIMIT %s
        """
        db = Database(DbConfig.from_env())
        with db.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (query, query, top_k))
                return [row["node_id"] for row in cur.fetchall()]


    # ---------------------------
    # RRF 融合
    # ---------------------------

    def _rrf_fuse(self, vec_ids: list[str], fts_ids: list[str]) -> list[tuple[str, float]]:
        """RRF 融合，返回 (node_id, score) 排序列表。"""
        scores: dict[str, float] = {}
        k = self.config.rrf_k

        for rank, nid in enumerate(vec_ids, start=1):
            scores[nid] = scores.get(nid, 0.0) + 1.0 / (k + rank)

        for rank, nid in enumerate(fts_ids, start=1):
            scores[nid] = scores.get(nid, 0.0) + 1.0 / (k + rank)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[: self.config.fusion_top_k]

    # ---------------------------
    # 命中内容读取
    # ---------------------------

    def _fetch_hits(self, node_ids: list[str], score_map: dict[str, float]) -> list[MemoryHit]:
        """根据 node_id 拉取内容与元数据。"""
        if not node_ids:
            return []

        sql = f"""
        SELECT node_id, path, line_start, line_end, content
        FROM {self.config.fts_table}
        WHERE node_id = ANY(%s)
        """
        db = Database(DbConfig.from_env())
        with db.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (node_ids,))
                rows = cur.fetchall()

        by_id = {row["node_id"]: row for row in rows}
        hits: list[MemoryHit] = []

        for nid in node_ids:
            row = by_id.get(nid)
            if not row:
                continue
            hits.append(MemoryHit(
                node_id=nid,
                path=row["path"],
                line_start=row["line_start"],
                line_end=row["line_end"],
                snippet=row["content"],
                score=score_map.get(nid, 0.0),
            ))
        return hits

    # ---------------------------
    # 对外入口
    # ---------------------------

    def search(self, query: str) -> list[MemoryHit]:
        """混合检索入口。"""
        vec_ids = self._vector_search(query, self.config.vector_top_k)
        fts_ids = self._fts_search(query, self.config.fts_top_k)

        fused = self._rrf_fuse(vec_ids, fts_ids)
        node_ids = [nid for nid, _ in fused]
        score_map = {nid: score for nid, score in fused}

        return self._fetch_hits(node_ids, score_map)
