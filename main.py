import threading
import logging
import time
from dotenv import load_dotenv

import lark_oapi as lark

from apps.application.services import InboundEventService
from apps.infrastructure.normalizer import FeishuMessageNormalizer
from apps.infrastructure.repositories import PostgresEventRepository, PostgresOutboxRepository
from apps.infrastructure.connector import DbConfig, Database
from apps.infrastructure.outbox_worker import OutboxWorker
from apps.agent_core.reply_generator import LangGraphReplyGenerator
from apps.infrastructure.sender import FeishuMessageSender
from apps.infrastructure.handlers import FeishuEventHandler
import os


from apps.agent_core.SandboxManager import SandboxManager
from apps.agent_core.agent_tool import build_sandbox_tools

from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from apps.agent_core.memory_tools import build_memory_tools


from apps.agent_core.memory_indexer import MemoryIndexer, MemoryIndexerConfig
from apps.agent_core.memory_index_worker import MemoryIndexWorker, MemoryIndexWorkerConfig

from pathlib import Path

def init_bge_m3_cpu():
    """初始化 bge-m3 CPU 嵌入模型，含缓存目录配置。"""
    # 可选：指定 HF 缓存目录（减少重复下载）
    os.environ.setdefault("HF_HOME", r"D:\DL_Data\SOLO\ClawLite\.hf_cache")

    Settings.embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-m3",
        device="cpu",
        embed_batch_size=16,  # CPU 调小
        normalize=True,
    )


sandbox_manager = SandboxManager(
    image="clawlite-sandbox:0.2",
    workspace_host_path=r"D:\DL_Data\SOLO\ClawLite\sandbox_workspace",
)



sandbox_tools = build_sandbox_tools(sandbox_manager)

memory_tools = build_memory_tools()

load_dotenv()

def build_worker() -> OutboxWorker:
    """装配 OutboxWorker 依赖：DB + ReplyGenerator + Sender。"""
    db = Database(DbConfig.from_env())
    outbox_repo = PostgresOutboxRepository(db)

    client = (
        lark.Client.builder()
        .app_id(os.getenv("APP_ID"))
        .app_secret(os.getenv("APP_SECRET"))
        .build()
    )
    sender = FeishuMessageSender(client)

    reply_generator = LangGraphReplyGenerator(
        dsn=DbConfig.from_env().dsn(),
        tools=[*sandbox_tools,*memory_tools],
    )

    return OutboxWorker(outbox_repo, reply_generator, sender)


def start_worker_in_thread(stop_event: threading.Event) -> threading.Thread:
    """后台线程循环处理 outbox。"""
    worker = build_worker()

    def _run():
        while not stop_event.is_set():
            worker.process_once(limit=10)
            stop_event.wait(1.0)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


def build_ws_app():
    """装配 Feishu WS 接入链路。"""
    client = (
        lark.Client.builder()
        .app_id(os.getenv("APP_ID"))
        .app_secret(os.getenv("APP_SECRET"))
        .build()
    )

    normalizer = FeishuMessageNormalizer()
    db = Database(DbConfig.from_env())
    event_repo = PostgresEventRepository(db)
    outbox_repo = PostgresOutboxRepository(db)

    event_service = InboundEventService(event_repo, outbox_repo)
    handler = FeishuEventHandler(normalizer, event_service)

    event_dispatcher = (
        lark.EventDispatcherHandler.builder("", "")
        .register_p2_im_message_receive_v1(handler.handle_message)
        .build()
    )

    ws_client = lark.ws.Client(
        os.getenv("APP_ID"),
        os.getenv("APP_SECRET"),
        event_handler=event_dispatcher,
        log_level=lark.LogLevel.INFO,
    )

    return ws_client


def start_memory_index_worker(stop_event: threading.Event) -> threading.Thread:
    """后台线程运行索引刷新 Worker。"""
    indexer = MemoryIndexer(
        dsn=DbConfig.from_env().sqlalchemy_url(),
        config=MemoryIndexerConfig(
            memory_root=Path(r"D:\DL_Data\SOLO\ClawLite\memory")
        ),
    )
    worker = MemoryIndexWorker(indexer, MemoryIndexWorkerConfig())

    def _run():
        while not stop_event.is_set():
            worker.process_once()
            stop_event.wait(1.0)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t

def main() -> None:

    
    """单文件入口：启动 Worker 线程 + Feishu WS。"""

    init_bge_m3_cpu()

    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s"
    )

    stop_event = threading.Event()
    start_worker_in_thread(stop_event)

    start_memory_index_worker(stop_event)

    app = build_ws_app()
    try:
        app.start()
    finally:
        stop_event.set()


if __name__ == "__main__":
    main()



