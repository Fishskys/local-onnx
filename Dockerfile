FROM docker.io/library/python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.17 /uv /usr/local/bin/uv

WORKDIR /srv
ENV PYTHONUNBUFFERED=1 \
    PATH="/srv/.venv/bin:$PATH"

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache --no-install-project

COPY server.py shared.py catalog.py models.yaml /srv/
COPY backends /srv/backends

EXPOSE 8091

# 单进程共享模型，应用内通过 INFERENCE_WORKERS 控制推理并发。
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8091", "--workers", "1", "--log-level", "info"]
