from __future__ import annotations

import os
from dataclasses import dataclass
from contextlib import contextmanager
from typing import Iterator

import psycopg
from psycopg import Connection
from psycopg.rows import dict_row

from dotenv import load_dotenv

load_dotenv()

from urllib.parse import quote_plus


@dataclass(frozen=True)
class DbConfig:
    """负责读取环境变量并生成 DSN。"""
    host: str
    port: int
    dbname: str
    user: str
    password: str

    @classmethod
    def from_env(cls) -> "DbConfig":
        """从环境变量读取 DB 配置，提供默认值。"""
        return cls(
            host=os.getenv("DB_HOST"),
            port=int(os.getenv("DB_PORT")),
            dbname=os.getenv("DB_NAME"),
            user=os.getenv("DB_USER"),
            password=os.getenv("DB_PASSWORD"),
        )

    def dsn(self) -> str:
        """拼接 psycopg 需要的 DSN。"""
        return (
            f"host={self.host} port={self.port} "
            f"dbname={self.dbname} user={self.user} password={self.password}"
        )
    
    def sqlalchemy_url(self) -> str:
        """SQLAlchemy 连接串（给 LlamaIndex/SQLAlchemy 用）。"""
        user = quote_plus(self.user)
        password = quote_plus(self.password)
        host = self.host
        port = self.port
        dbname = self.dbname
        return f"postgresql+psycopg://{user}:{password}@{host}:{port}/{dbname}"
    
    def async_sqlalchemy_url(self) -> str:
            """SQLAlchemy Async URL（给 LlamaIndex async engine 用）"""
            user = quote_plus(self.user)
            password = quote_plus(self.password)
            return f"postgresql+asyncpg://{user}:{password}@{self.host}:{self.port}/{self.dbname}"



class Database:
    """数据库连接的统一入口，负责事务提交/回滚。"""
    def __init__(self, config: DbConfig) -> None:
        self._config = config

    @contextmanager
    def connection(self) -> Iterator[Connection]:
        """提供带事务的连接，异常时回滚。"""
        conn = psycopg.connect(self._config.dsn(), row_factory=dict_row)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


