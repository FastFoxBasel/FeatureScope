FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PORT=7860

COPY requirements-server.txt ./
RUN pip install --no-cache-dir -r requirements-server.txt

COPY src/digitscope/__init__.py ./src/digitscope/__init__.py
COPY src/digitscope/server.py ./src/digitscope/server.py
COPY web ./web

EXPOSE 7860

CMD ["sh", "-c", "uvicorn digitscope.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
