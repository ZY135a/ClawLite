import time
import threading
import subprocess
import socket
from dataclasses import dataclass
from typing import Dict
import requests  # 新增

@dataclass
class ContainerInfo:
    """保存容器实例信息"""
    container_id: str
    base_url: str
    created_ts: float
    last_active_ts: float

class SandboxManager:
    """会话绑定 + idle 回收的容器管理器"""
    def __init__(
        self,
        image: str,
        workspace_host_path: str,
        idle_seconds: int = 600,
        max_life_seconds: int = 3600,
    ) -> None:
        self.image = image
        self.workspace_host_path = workspace_host_path
        self.idle_seconds = idle_seconds
        self.max_life_seconds = max_life_seconds

        self._lock = threading.Lock()
        self._sessions: Dict[str, ContainerInfo] = {}

        t = threading.Thread(target=self._gc_loop, daemon=True)
        t.start()

    def get_or_create(self, session_id: str) -> ContainerInfo:
        """获取或创建容器（按 session 绑定）"""
        now = time.time()
        with self._lock:
            info = self._sessions.get(session_id)
            if info and not self._is_expired(info, now):
                info.last_active_ts = now
                return info

            if info:
                self._destroy(info.container_id)

            new_info = self._start_container()
            self._sessions[session_id] = new_info
            return new_info

    def _is_expired(self, info: ContainerInfo, now: float) -> bool:
        """判断是否过期"""
        idle_expired = (now - info.last_active_ts) > self.idle_seconds
        life_expired = (now - info.created_ts) > self.max_life_seconds
        return idle_expired or life_expired

    def _gc_loop(self) -> None:
        """后台回收过期容器"""
        while True:
            time.sleep(60)
            now = time.time()
            with self._lock:
                for sid, info in list(self._sessions.items()):
                    if self._is_expired(info, now):
                        self._destroy(info.container_id)
                        del self._sessions[sid]

    def _start_container(self) -> ContainerInfo:
        """启动容器并等待服务就绪"""
        host_port = self._find_free_port()

        cmd = [
            "docker", "run", "-d",
            "--cpus=1.0", "--memory=1g", "--pids-limit=256",
            "--read-only", "--tmpfs", "/tmp",
            "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--shm-size=1g",  # 推荐加上
            "-p", f"{host_port}:18080",
            "-v", f"{self.workspace_host_path}:/workspace:rw",
            self.image,
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"docker run failed: {result.stderr}")

        container_id = result.stdout.strip()
        base_url = f"http://127.0.0.1:{host_port}"

        # ✅ 等待 /health 就绪
        self._wait_health(base_url, timeout_sec=15)

        now = time.time()
        return ContainerInfo(
            container_id=container_id,
            base_url=base_url,
            created_ts=now,
            last_active_ts=now,
        )

    def _wait_health(self, base_url: str, timeout_sec: int = 15) -> None:
        """等待容器 /health 就绪，避免冷启动时断连"""
        end = time.time() + timeout_sec
        while time.time() < end:
            try:
                r = requests.post(f"{base_url}/health", timeout=1)
                if r.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.3)
        raise RuntimeError("sandbox not healthy")

    def _destroy(self, container_id: str) -> None:
        """销毁容器"""
        subprocess.run(["docker", "stop", container_id], capture_output=True)
        subprocess.run(["docker", "rm", "-f", container_id], capture_output=True)

    def _find_free_port(self) -> int:
        """在宿主机上找一个空闲端口"""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]
