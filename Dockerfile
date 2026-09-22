FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data

RUN uv pip install --system --no-cache .

EXPOSE 8002
CMD ["agentic-rag-engine", "ui", "--host", "0.0.0.0", "--port", "8002"]
