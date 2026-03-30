from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from pathlib import Path
from typing import List, Literal, Optional, Dict
import subprocess
import time
import uuid
import asyncio
import logging, traceback

logger = logging.getLogger("sandbox")

from playwright.async_api import async_playwright, Error as PlaywrightError, Page

app = FastAPI(title="sandbox-service", version="0.2")

# Root workspace inside container
ROOT_DIR = Path("/workspace")

# Limits
MAX_READ_BYTES = 20_000_000
MAX_WRITE_BYTES = 20_000_000
MAX_OUTPUT_CHARS = 200_000

# Command whitelist for safety
ALLOWED_COMMANDS = {
    "rg", "python", "python3", "git",
    "ls", "cat", "pwd", "head", "tail", "wc", "grep", "sed", "awk", "find",
    "mkdir", "touch", "stat",
    "file", "sort", "uniq",
    "realpath", "readlink",
    "ps", "whoami", "env", "uname",
    "date"
}

def _raise_browser_error(action: str, page_id: str, page: Page, selector: str | None, e: Exception) -> None:
    """
    统一封装浏览器错误，附带页面信息和截图路径，方便定位。
    """
    screenshot_path = None
    try:
        shots_dir = ROOT_DIR / "screenshots"
        shots_dir.mkdir(parents=True, exist_ok=True)
        screenshot_path = shots_dir / f"error_{action}_{uuid.uuid4().hex}.png"
        # 失败现场截图
        asyncio.get_event_loop().run_until_complete(
            page.screenshot(path=str(screenshot_path), full_page=True)
        )
    except Exception:
        pass

    detail = {
        "action": action,
        "page_id": page_id,
        "selector": selector,
        "url": getattr(page, "url", ""),
        "title": "",
        "screenshot": str(screenshot_path.relative_to(ROOT_DIR)) if screenshot_path else None,
        "error": str(e),
        "trace": traceback.format_exc(),
    }

    logger.error("browser error: %s", detail)
    raise HTTPException(status_code=500, detail=detail)


async def _assert_selector(page: Page, selector: str, timeout_ms: int):
    """
    等待并检查 selector 是否存在。
    """
    try:
        await page.wait_for_selector(selector, timeout=timeout_ms)
    except Exception:
        raise HTTPException(status_code=400, detail=f"selector not found: {selector}")



def safe_resolve_path(root: Path, rel_path: str) -> Path:
    """Resolve a path safely under root to avoid path traversal."""
    p = Path(rel_path)
    if p.is_absolute():
        raise ValueError("absolute path is not allowed")

    target = (root / p).resolve()
    root_resolved = root.resolve()
    if not str(target).startswith(str(root_resolved)):
        raise ValueError("path out of allowed root")

    return target

# ---------------------------
# File/Command Schemas
# ---------------------------

class HealthOutput(BaseModel):
    """Health check output."""
    status: str = Field(..., description="service status")
    ts: float = Field(..., description="unix timestamp")

class ReadFileInput(BaseModel):
    """Read file input."""
    path: str = Field(..., description="relative path under /workspace")
    max_chars: int = Field(20000, ge=1, le=200000, description="max chars to return")

class ReadFileOutput(BaseModel):
    """Read file output."""
    content: str = Field(..., description="file content")
    truncated: bool = Field(False, description="true if truncated")

class WriteFileInput(BaseModel):
    """Write file input."""
    path: str = Field(..., description="relative path under /workspace")
    content: str = Field(..., description="content to write")
    mode: Literal["overwrite", "append"] = Field("overwrite", description="write mode")

    @field_validator("content")
    @classmethod
    def validate_content_size(cls, v: str) -> str:
        """Limit write content size."""
        if len(v.encode("utf-8", errors="replace")) > MAX_WRITE_BYTES:
            raise ValueError("content too large")
        return v

class WriteFileOutput(BaseModel):
    """Write file output."""
    ok: bool = Field(..., description="write succeeded")

class EditFileInput(BaseModel):
    """Edit file input (simple replace)."""
    path: str = Field(..., description="relative path under /workspace")
    old: str = Field(..., description="old text to replace")
    new: str = Field(..., description="new text")
    count: int = Field(1, ge=1, le=1000, description="max replace count")

class EditFileOutput(BaseModel):
    """Edit file output."""
    ok: bool = Field(..., description="edit succeeded")
    replaced: int = Field(..., description="number of replacements")

class BashInput(BaseModel):
    """Command execution input."""
    cmd: List[str] = Field(..., description="command list, e.g. ['ls','-la']")
    cwd: Optional[str] = Field(None, description="relative path under /workspace")
    timeout_sec: int = Field(10, ge=1, le=300, description="timeout seconds")

class BashOutput(BaseModel):
    """Command execution output."""
    exit_code: int = Field(..., description="process exit code")
    stdout: str = Field("", description="stdout")
    stderr: str = Field("", description="stderr")

# ---------------------------
# Browser Schemas
# ---------------------------

class BrowserOpenInput(BaseModel):
    """Open a URL in a new or existing page."""
    url: str = Field(..., description="target url")
    wait_until: Literal["domcontentloaded", "load", "networkidle"] = Field(
        "domcontentloaded",
        description="wait condition"
    )
    timeout_ms: int = Field(20000, description="navigation timeout")
    new_page: bool = Field(True, description="create new page")
    page_id: Optional[str] = Field(None, description="reuse page if provided")

class BrowserOpenOutput(BaseModel):
    """Open output."""
    page_id: str = Field(..., description="page id")
    url: str = Field(..., description="final url")
    title: str = Field(..., description="page title")

class BrowserClickInput(BaseModel):
    """Click element by selector."""
    selector: str = Field(..., description="css selector")
    page_id: Optional[str] = Field(None, description="page id")
    timeout_ms: int = Field(10000, description="click timeout")

class BrowserTypeInput(BaseModel):
    """Type into element."""
    selector: str = Field(..., description="css selector")
    text: str = Field(..., description="text to type")
    page_id: Optional[str] = Field(None, description="page id")
    delay_ms: int = Field(0, description="typing delay per char")

class BrowserExtractInput(BaseModel):
    """Extract text or attribute from elements."""
    selector: str = Field(..., description="css selector")
    page_id: Optional[str] = Field(None, description="page id")
    attr: Optional[str] = Field(None, description="attribute name if needed")
    all: bool = Field(False, description="extract all matches")

class BrowserExtractOutput(BaseModel):
    """Extract output."""
    values: List[str] = Field(..., description="extracted values")
    found: bool = Field(..., description="whether any element found")

class BrowserHtmlInput(BaseModel):
    """Get full HTML from page."""
    page_id: Optional[str] = Field(None, description="page id")

class BrowserHtmlOutput(BaseModel):
    """HTML output."""
    html: str = Field(..., description="page html")

class BrowserScreenshotInput(BaseModel):
    """Take screenshot."""
    page_id: Optional[str] = Field(None, description="page id")
    full_page: bool = Field(True, description="full page or viewport")
    path: Optional[str] = Field(None, description="relative path under /workspace")
    timeout_ms: int = Field(60000, description="screenshot timeout in ms")


class BrowserScreenshotOutput(BaseModel):
    """Screenshot output."""
    path: str = Field(..., description="relative file path")

class BrowserCloseInput(BaseModel):
    """Close page or browser."""
    page_id: Optional[str] = Field(None, description="page id to close")
    close_all: bool = Field(False, description="close all pages and browser")

# ---------------------------
# Browser Manager
# ---------------------------

class BrowserManager:
    """Manage a single browser instance and multiple pages per container."""
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._pw = None
        self._browser = None
        self._context = None
        self._pages: Dict[str, Page] = {}

    async def _ensure(self) -> None:
        """Ensure Playwright, browser, and context exist."""
        if self._pw is None:
            self._pw = await async_playwright().start()

        if self._browser is None:
            self._browser = await self._pw.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"]
            )

        if self._context is None:
            self._context = await self._browser.new_context(
                viewport={"width": 1280, "height": 720},
                user_agent="ClawLiteSandbox/0.2",
                accept_downloads=False,
            )

    async def get_page(self, page_id: Optional[str], new_page: bool) -> tuple[str, Page]:
        """Get or create a page."""
        await self._ensure()

        if page_id and page_id in self._pages and not new_page:
            return page_id, self._pages[page_id]

        page = await self._context.new_page()
        new_id = page_id or str(uuid.uuid4())
        self._pages[new_id] = page
        return new_id, page

    async def close_page(self, page_id: str) -> None:
        """Close a page by id."""
        page = self._pages.pop(page_id, None)
        if page:
            await page.close()

    async def close_all(self) -> None:
        """Close all pages and browser."""
        for pid in list(self._pages.keys()):
            await self.close_page(pid)

        if self._context:
            await self._context.close()
            self._context = None
        if self._browser:
            await self._browser.close()
            self._browser = None
        if self._pw:
            await self._pw.stop()
            self._pw = None

browser_mgr = BrowserManager()

class BrowserContentInput(BaseModel):
    """提取正文输入。"""
    page_id: Optional[str] = Field(None, description="页面 ID")
    max_chars: int = Field(200000, description="最大返回字符数")
    min_chars: int = Field(2000, description="最小有效长度阈值")

class BrowserContentOutput(BaseModel):
    """提取正文输出。"""
    title: str = Field(..., description="页面标题")
    url: str = Field(..., description="页面 URL")
    content: str = Field(..., description="正文纯文本")
    truncated: bool = Field(..., description="是否被截断")
    content_length: int = Field(..., description="内容长度")


# ---------------------------
# Routes: Health
# ---------------------------

@app.post("/health", response_model=HealthOutput)
def health() -> HealthOutput:
    """Health check endpoint."""
    return HealthOutput(status="ok", ts=time.time())

# ---------------------------
# Routes: File / Command
# ---------------------------

@app.post("/fs/read", response_model=ReadFileOutput)
def fs_read(inp: ReadFileInput) -> ReadFileOutput:
    """Read a file safely under workspace."""
    try:
        path = safe_resolve_path(ROOT_DIR, inp.path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="file not found")

    data = path.read_bytes()
    if len(data) > MAX_READ_BYTES:
        data = data[:MAX_READ_BYTES]

    content = data.decode("utf-8", errors="replace")
    truncated = False
    if len(content) > inp.max_chars:
        content = content[: inp.max_chars]
        truncated = True

    return ReadFileOutput(content=content, truncated=truncated)

@app.post("/fs/write", response_model=WriteFileOutput)
def fs_write(inp: WriteFileInput) -> WriteFileOutput:
    """Write a file safely under workspace."""
    try:
        path = safe_resolve_path(ROOT_DIR, inp.path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    path.parent.mkdir(parents=True, exist_ok=True)

    if inp.mode == "append" and path.exists():
        existing = path.read_text(encoding="utf-8", errors="replace")
        path.write_text(existing + inp.content, encoding="utf-8")
    else:
        path.write_text(inp.content, encoding="utf-8")

    return WriteFileOutput(ok=True)

@app.post("/fs/edit", response_model=EditFileOutput)
def fs_edit(inp: EditFileInput) -> EditFileOutput:
    """Edit a file by replacing text."""
    try:
        path = safe_resolve_path(ROOT_DIR, inp.path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="file not found")

    data = path.read_text(encoding="utf-8", errors="replace")
    total_found = data.count(inp.old)

    if total_found == 0:
        return EditFileOutput(ok=False, replaced=0)

    new_data = data.replace(inp.old, inp.new, inp.count)
    path.write_text(new_data, encoding="utf-8")

    replaced = min(total_found, inp.count)
    return EditFileOutput(ok=True, replaced=replaced)

@app.post("/cmd/run", response_model=BashOutput)
def cmd_run(inp: BashInput) -> BashOutput:
    """Run a command with a strict whitelist and safe cwd."""
    if not inp.cmd:
        raise HTTPException(status_code=400, detail="empty command")
    if inp.cmd[0] not in ALLOWED_COMMANDS:
        raise HTTPException(status_code=400, detail="command not allowed")

    try:
        cwd = safe_resolve_path(ROOT_DIR, inp.cwd) if inp.cwd else ROOT_DIR
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        result = subprocess.run(
            inp.cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=inp.timeout_sec,
            check=False,
            env={"PATH": "/usr/local/bin:/usr/bin:/bin"},
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=408, detail="command timeout")

    stdout = result.stdout[:MAX_OUTPUT_CHARS]
    stderr = result.stderr[:MAX_OUTPUT_CHARS]

    return BashOutput(exit_code=result.returncode, stdout=stdout, stderr=stderr)

# ---------------------------
# Routes: Browser
# ---------------------------

@app.post("/browser/open", response_model=BrowserOpenOutput)
async def browser_open(inp: BrowserOpenInput) -> BrowserOpenOutput:
    """Open a URL and return page id."""
    try:
        async with browser_mgr._lock:
            page_id, page = await browser_mgr.get_page(inp.page_id, inp.new_page)
            await page.goto(inp.url, wait_until=inp.wait_until, timeout=inp.timeout_ms)
            title = await page.title()
            return BrowserOpenOutput(page_id=page_id, url=page.url, title=title)
    except PlaywrightError as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/browser/click")
async def browser_click(inp: BrowserClickInput) -> dict:
    """Click element by selector."""
    try:
        async with browser_mgr._lock:
            page_id, page = await browser_mgr.get_page(inp.page_id, False)
            await page.click(inp.selector, timeout=inp.timeout_ms)
            return {"ok": True, "page_id": page_id}
    except PlaywrightError as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/browser/type")
async def browser_type(inp: BrowserTypeInput) -> dict:
    """Type into element by selector."""
    try:
        async with browser_mgr._lock:
            page_id, page = await browser_mgr.get_page(inp.page_id, False)
            await page.fill(inp.selector, "")
            await page.type(inp.selector, inp.text, delay=inp.delay_ms)
            return {"ok": True, "page_id": page_id}
    except PlaywrightError as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/browser/extract", response_model=BrowserExtractOutput)
async def browser_extract(inp: BrowserExtractInput) -> BrowserExtractOutput:
    """Extract text/attr by selector."""
    try:
        async with browser_mgr._lock:
            page_id, page = await browser_mgr.get_page(inp.page_id, False)

            if inp.all:
                elements = await page.query_selector_all(inp.selector)
                if not elements:
                    return BrowserExtractOutput(values=[], found=False)
                values = []
                for el in elements:
                    if inp.attr:
                        val = await el.get_attribute(inp.attr)
                        if val is not None:
                            values.append(val)
                    else:
                        values.append((await el.inner_text()).strip())
                return BrowserExtractOutput(values=values, found=True)

            el = await page.query_selector(inp.selector)
            if not el:
                return BrowserExtractOutput(values=[], found=False)

            if inp.attr:
                val = await el.get_attribute(inp.attr)
                return BrowserExtractOutput(values=[val or ""], found=True)

            text = (await el.inner_text()).strip()
            return BrowserExtractOutput(values=[text], found=True)
    except PlaywrightError as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/browser/html", response_model=BrowserHtmlOutput)
async def browser_html(inp: BrowserHtmlInput) -> BrowserHtmlOutput:
    """Get full HTML content."""
    try:
        async with browser_mgr._lock:
            page_id, page = await browser_mgr.get_page(inp.page_id, False)
            html = await page.content()
            return BrowserHtmlOutput(html=html)
    except PlaywrightError as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/browser/screenshot", response_model=BrowserScreenshotOutput)
async def browser_screenshot(inp: BrowserScreenshotInput) -> BrowserScreenshotOutput:
    """Take a screenshot and save under /workspace."""
    try:
        async with browser_mgr._lock:
            page_id, page = await browser_mgr.get_page(inp.page_id, False)

            if inp.path:
                out_path = safe_resolve_path(ROOT_DIR, inp.path)
            else:
                shots_dir = ROOT_DIR / "screenshots"
                shots_dir.mkdir(parents=True, exist_ok=True)
                out_path = shots_dir / f"{uuid.uuid4().hex}.png"

            await page.screenshot(
                path=str(out_path),
                full_page=inp.full_page,
                timeout=inp.timeout_ms,
            )
            rel_path = str(out_path.relative_to(ROOT_DIR))
            return BrowserScreenshotOutput(path=rel_path)
    except PlaywrightError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/browser/close")
async def browser_close(inp: BrowserCloseInput) -> dict:
    """Close page or all pages."""
    async with browser_mgr._lock:
        if inp.close_all:
            await browser_mgr.close_all()
            return {"ok": True, "closed": "all"}

        if inp.page_id:
            await browser_mgr.close_page(inp.page_id)
            return {"ok": True, "closed": inp.page_id}

        return {"ok": True, "closed": "none"}
    

def extract_main_text(html: str, url: Optional[str], max_chars: int, min_chars: int) -> str:
    """
    从 HTML 提取正文文本（服务端解析）。
    优先 trafilatura，其次 readability，最后 bs4 兜底。
    """
    # 1) trafilatura
    try:
        import trafilatura
        text = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_tables=False,
            favor_precision=True
        )
        if text and len(text) >= min_chars:
            return text[:max_chars]
    except Exception:
        pass

    # 2) readability-lxml
    try:
        from readability import Document
        from bs4 import BeautifulSoup

        doc = Document(html)
        main_html = doc.summary()
        soup = BeautifulSoup(main_html, "lxml")
        text = soup.get_text("\n", strip=True)
        if text and len(text) >= min_chars:
            return text[:max_chars]
    except Exception:
        pass

    # 3) BeautifulSoup 兜底
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "noscript", "iframe", "svg", "canvas", "nav", "footer", "header", "aside", "form"]):
            tag.decompose()

        text = soup.get_text("\n", strip=True)
        return text[:max_chars]
    except Exception:
        return ""


@app.post("/browser/content", response_model=BrowserContentOutput)
async def browser_content(inp: BrowserContentInput) -> BrowserContentOutput:
    """提取正文内容（不返回完整 HTML）。"""
    async with browser_mgr._lock:
        page_id, page = await browser_mgr.get_page(inp.page_id, False)

        html = await page.content()
        title = await page.title()
        url = page.url

        content = extract_main_text(html, url, inp.max_chars, inp.min_chars)
        truncated = len(content) >= inp.max_chars

        return BrowserContentOutput(
            title=title or "",
            url=url or "",
            content=content,
            truncated=truncated,
            content_length=len(content),
        )

