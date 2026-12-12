FROM python:3.11-slim
WORKDIR /app
RUN python -m pip install --no-cache-dir uv==0.13.13
COPY .python-version pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
COPY data ./data
COPY web ./web
RUN .venv/bin/python -m src.demo
USER 10001
EXPOSE 8000
CMD [".venv/bin/python", "-m", "uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
