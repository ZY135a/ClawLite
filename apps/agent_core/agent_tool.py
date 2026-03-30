import json
import requests
from typing import Optional, List

from pydantic import BaseModel, Field
from langchain.tools import tool
from langchain_core.runnables import RunnableConfig

from apps.agent_core.SandboxManager import SandboxManager

# ---------------------------
# Pydantic 输入输出 Schema
# ---------------------------

class ReadFileInput(BaseModel):
    """读取文件输入"""
    path: str = Field(..., description="相对 workspace 的路径")
    max_chars: int = Field(20000, description="最多读取字符数")

class ReadFileOutput(BaseModel):
    """读取文件输出"""
    content: str = Field(..., description="文件内容")
    truncated: bool = Field(False, description="是否被截断")

class WriteFileInput(BaseModel):
    """写入文件输入"""
    path: str = Field(..., description="相对 workspace 的路径")
    content: str = Field(..., description="要写入的内容")
    mode: str = Field("overwrite", description="overwrite 或 append")

class WriteFileOutput(BaseModel):
    """写入文件输出"""
    ok: bool = Field(..., description="是否成功")

class EditFileInput(BaseModel):
    """编辑文件输入"""
    path: str = Field(..., description="相对 workspace 的路径")
    old: str = Field(..., description="要替换的旧文本")
    new: str = Field(..., description="替换后的新文本")
    count: int = Field(1, description="最多替换次数")

class EditFileOutput(BaseModel):
    """编辑文件输出"""
    ok: bool = Field(..., description="是否成功")
    replaced: int = Field(..., description="替换次数")

class BashInput(BaseModel):
    """命令执行输入"""
    cmd: List[str] = Field(..., description="命令列表")
    cwd: Optional[str] = Field(None, description="相对 workspace 路径")
    timeout_sec: int = Field(10, description="超时秒数")

class BashOutput(BaseModel):
    """命令执行输出"""
    exit_code: int = Field(..., description="退出码")
    stdout: str = Field("", description="标准输出")
    stderr: str = Field("", description="标准错误")

class BrowserOpenInput(BaseModel):
    """打开页面"""
    url: str = Field(..., description="目标 URL")
    wait_until: str = Field("domcontentloaded", description="等待事件")
    timeout_ms: int = Field(20000, description="超时毫秒")
    new_page: bool = Field(True, description="是否新建页面")
    page_id: Optional[str] = Field(None, description="复用页面")

class BrowserClickInput(BaseModel):
    """点击元素"""
    selector: str = Field(..., description="CSS 选择器")
    page_id: Optional[str] = Field(None, description="页面 ID")
    timeout_ms: int = Field(10000, description="超时毫秒")

class BrowserTypeInput(BaseModel):
    """输入文本"""
    selector: str = Field(..., description="CSS 选择器")
    text: str = Field(..., description="输入文本")
    page_id: Optional[str] = Field(None, description="页面 ID")
    delay_ms: int = Field(0, description="每字延迟")

class BrowserExtractInput(BaseModel):
    """提取信息"""
    selector: str = Field(..., description="CSS 选择器")
    page_id: Optional[str] = Field(None, description="页面 ID")
    attr: Optional[str] = Field(None, description="属性名")
    all: bool = Field(False, description="是否获取全部")

class BrowserHtmlInput(BaseModel):
    """获取 HTML"""
    page_id: Optional[str] = Field(None, description="页面 ID")

class BrowserScreenshotInput(BaseModel):
    """截图"""
    page_id: Optional[str] = Field(None, description="页面 ID")
    full_page: bool = Field(True, description="是否全页")
    path: Optional[str] = Field(None, description="保存路径")

class BrowserCloseInput(BaseModel):
    """关闭页面或浏览器"""
    page_id: Optional[str] = Field(None, description="页面 ID")
    close_all: bool = Field(False, description="关闭全部页面与浏览器")


class BrowserContentInput(BaseModel):
    """提取正文输入。"""
    page_id: Optional[str] = Field(None, description="页面 ID")
    max_chars: int = Field(20000, description="最大返回字符数")
    min_chars: int = Field(200, description="最小有效长度阈值")

class BrowserContentOutput(BaseModel):
    """提取正文输出。"""
    title: str
    url: str
    content: str
    truncated: bool
    content_length: int


# ---------------------------
# 沙箱 API 客户端
# ---------------------------

class SandboxApiClient:
    """沙箱服务 HTTP 客户端"""
    def __init__(self, base_url: str, timeout: int = 30) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        """
        统一 POST 封装，遇到错误时打印响应体。
        """
        url = f"{self.base_url}{path}"
        resp = requests.post(url, json=payload, timeout=self.timeout)
        try:
            resp.raise_for_status()
        except requests.HTTPError as e:
            # 把服务端 detail 打出来
            raise RuntimeError(f"POST {url} failed: {resp.status_code} {resp.text}") from e
        return resp.json()

    def read_file(self, inp: ReadFileInput) -> ReadFileOutput:
        """调用沙箱 read"""
        data = self._post("/fs/read", inp.model_dump())
        return ReadFileOutput(**data)

    def write_file(self, inp: WriteFileInput) -> WriteFileOutput:
        """调用沙箱 write"""
        data = self._post("/fs/write", inp.model_dump())
        return WriteFileOutput(**data)

    def edit_file(self, inp: EditFileInput) -> EditFileOutput:
        """调用沙箱 edit"""
        data = self._post("/fs/edit", inp.model_dump())
        return EditFileOutput(**data)

    def run_bash(self, inp: BashInput) -> BashOutput:
        """调用沙箱 bash"""
        data = self._post("/cmd/run", inp.model_dump())
        return BashOutput(**data)
    
    # 在 SandboxApiClient 中增加方法
    def browser_open(self, inp: BrowserOpenInput) -> dict:
        """调用 /browser/open"""
        return self._post("/browser/open", inp.model_dump())

    def browser_click(self, inp: BrowserClickInput) -> dict:
        """调用 /browser/click"""
        return self._post("/browser/click", inp.model_dump())

    def browser_type(self, inp: BrowserTypeInput) -> dict:
        """调用 /browser/type"""
        return self._post("/browser/type", inp.model_dump())

    def browser_screenshot(self, inp: BrowserScreenshotInput) -> dict:
        """调用 /browser/screenshot"""
        return self._post("/browser/screenshot", inp.model_dump())
    
    def browser_close(self, inp: BrowserCloseInput) -> dict:
        """调用 /browser/close"""
        return self._post("/browser/close", inp.model_dump())
    
    def browser_content(self, inp: BrowserContentInput) -> dict:
        """调用 /browser/content"""
        return self._post("/browser/content", inp.model_dump())



# ---------------------------
# 工具构建器
# ---------------------------

def build_sandbox_tools(sandbox_manager) -> list:
    """
    根据 SandboxManager 构建一组工具。
    sandbox_manager.get_or_create(session_id) -> ContainerInfo(base_url)
    """
    def _get_session_id(config: Optional[RunnableConfig]) -> str:
        """从 RunnableConfig 中读取 session_id"""
        if not config:
            raise ValueError("Missing RunnableConfig, cannot get session_id")
        session_id = config.get("configurable", {}).get("session_id")
        if not session_id:
            raise ValueError("Missing session_id in config.configurable")
        return session_id

    def _client_from_config(config: Optional[RunnableConfig]) -> SandboxApiClient:
        """基于 session_id 获取容器并创建客户端"""
        session_id = _get_session_id(config)
        info = sandbox_manager.get_or_create(session_id)
        return SandboxApiClient(info.base_url)

    @tool(args_schema=ReadFileInput)
    def sandbox_read(path: str, max_chars: int = 20000, config: RunnableConfig = None) -> str:
        """
        通过沙箱读取文件
        不能用：绝对路径、越界路径。
        示例：path="main.py", max_chars=2000
        """
        client = _client_from_config(config)
        result = client.read_file(ReadFileInput(path=path, max_chars=max_chars))
        return json.dumps(result.model_dump(), ensure_ascii=False)

    @tool(args_schema=WriteFileInput)
    def sandbox_write(path: str, content: str, mode: str = "overwrite", config: RunnableConfig = None) -> str:
        """
        通过沙箱写入文件
        不能用：> >> << 重定向写文件（请用本工具）。
        示例：path="notes.md", content="hello", mode="overwrite"
        """
        client = _client_from_config(config)
        result = client.write_file(WriteFileInput(path=path, content=content, mode=mode))
        return json.dumps(result.model_dump(), ensure_ascii=False)

    @tool(args_schema=EditFileInput)
    def sandbox_edit(path: str, old: str, new: str, count: int = 1, config: RunnableConfig = None) -> str:
        """
        通过沙箱编辑文件
        不能用：sed -i/重定向编辑（请用本工具）。
        示例：path="a.txt", old="foo", new="bar", count=1
        """
        client = _client_from_config(config)
        result = client.edit_file(EditFileInput(path=path, old=old, new=new, count=count))
        return json.dumps(result.model_dump(), ensure_ascii=False)

    @tool(args_schema=BashInput)
    def sandbox_bash(cmd: list[str], cwd: Optional[str] = None, timeout_sec: int = 10, config: RunnableConfig = None) -> str:
        """
        通过沙箱执行命令
        不能用：| > >> << && || ; 等 shell 语法。
        示例：cmd=["ls","-la"], cwd=".", timeout_sec=10
        """
        client = _client_from_config(config)
        result = client.run_bash(BashInput(cmd=cmd, cwd=cwd, timeout_sec=timeout_sec))
        return json.dumps(result.model_dump(), ensure_ascii=False)
    
    @tool(args_schema=BrowserOpenInput)
    def browser_open(url: str, wait_until: str = "domcontentloaded", timeout_ms: int = 20000,
                    new_page: bool = True, page_id: Optional[str] = None, config: RunnableConfig = None) -> str:
        """
        打开网页
        示例：url="https://example.com", wait_until="domcontentloaded"
        """
        client = _client_from_config(config)
        result = client.browser_open(BrowserOpenInput(
            url=url, wait_until=wait_until, timeout_ms=timeout_ms, new_page=new_page, page_id=page_id
        ))
        return json.dumps(result, ensure_ascii=False)

    @tool(args_schema=BrowserClickInput)
    def browser_click(selector: str, page_id: Optional[str] = None, timeout_ms: int = 10000,
                    config: RunnableConfig = None) -> str:
        """
        点击元素
        不能用：XPath（只支持 CSS 选择器）。
        示例：selector="a[href*='pricing']", page_id="xxx"
        """
        client = _client_from_config(config)
        result = client.browser_click(BrowserClickInput(selector=selector, page_id=page_id, timeout_ms=timeout_ms))
        return json.dumps(result, ensure_ascii=False)

    @tool(args_schema=BrowserTypeInput)
    def browser_type(selector: str, text: str, page_id: Optional[str] = None, delay_ms: int = 0,
                    config: RunnableConfig = None) -> str:
        """
        输入文本
        不能用：XPath（只支持 CSS 选择器）。
        示例：selector="input[name='q']", text="generative AI"
        """
        client = _client_from_config(config)
        result = client.browser_type(BrowserTypeInput(selector=selector, text=text, page_id=page_id, delay_ms=delay_ms))
        return json.dumps(result, ensure_ascii=False)


    @tool(args_schema=BrowserScreenshotInput)
    def browser_screenshot(page_id: Optional[str] = None, full_page: bool = True, path: Optional[str] = None,
                        config: RunnableConfig = None) -> str:
        """
        截图
        不能用：绝对路径（必须相对 /workspace）。
        示例：page_id="xxx", path="screenshots/page.png"
        """
        client = _client_from_config(config)
        result = client.browser_screenshot(BrowserScreenshotInput(page_id=page_id, full_page=full_page, path=path))
        return json.dumps(result, ensure_ascii=False)
    
    @tool(args_schema=BrowserCloseInput)
    def browser_close(page_id: Optional[str] = None, close_all: bool = False,
                  config: RunnableConfig = None) -> str:
        """
        关闭页面或浏览器
        不能用：空操作（page_id 和 close_all 至少一个）。
        示例：close_all=True
        """
        client = _client_from_config(config)
        result = client.browser_close(BrowserCloseInput(page_id=page_id, close_all=close_all))
        return json.dumps(result, ensure_ascii=False)
    
    @tool(args_schema=BrowserContentInput)
    def browser_content(page_id: Optional[str] = None, max_chars: int = 20000, min_chars: int = 200,
                    config: RunnableConfig = None) -> str:
        """
        提取网页正文内容（不返回完整 HTML）。
        不能用：用于获取完整页面源码（请用正文抽取接口）。
        示例：page_id="xxx", max_chars=20000, min_chars=200
        """
        client = _client_from_config(config)
        result = client.browser_content(BrowserContentInput(
            page_id=page_id, max_chars=max_chars, min_chars=min_chars
        ))
        return json.dumps(result, ensure_ascii=False)



    return [sandbox_read, sandbox_write, sandbox_edit, sandbox_bash,
        browser_open, browser_click, browser_type, browser_content,
        browser_screenshot,browser_close]

