FROM python:3.11-slim

# 安装依赖
# 示例：扩展依赖（请按你环境调整）
RUN pip install --no-cache-dir fastapi uvicorn playwright \
    trafilatura readability-lxml beautifulsoup4 lxml

# 安装浏览器及依赖
RUN playwright install --with-deps chromium

WORKDIR /app

COPY sandbox_service.py /app/sandbox_service.py

# 单进程模式，保证内存里的浏览器状态可用
CMD ["uvicorn", "sandbox_service:app", "--host", "0.0.0.0", "--port", "18080", "--workers", "1"]
