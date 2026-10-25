# Runtime image for the inspection API. The training extra (PyTorch,
# torchvision, onnx) is left out on purpose: serving runs on onnxruntime,
# numpy, scipy and Pillow, which is what the ONNX export is for. The model
# bundle is mounted at /app/artifacts/models (see `make docker-run`); its
# files are checked against the SHA-256 values in its manifest at start-up.
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

FROM python:3.13-slim-bookworm AS runtime
RUN groupadd --system lumen && useradd --system --gid lumen --create-home lumen
WORKDIR /app
COPY --from=builder --chown=lumen:lumen /app/.venv /app/.venv
RUN mkdir -p /app/artifacts/models && chown -R lumen:lumen /app
ENV PATH="/app/.venv/bin:$PATH" LUMEN_BUNDLE_DIR=/app/artifacts/models ORT_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
USER lumen
EXPOSE 8771
HEALTHCHECK --interval=15s --timeout=3s --retries=3 CMD ["python", "-c", "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8771/health', timeout=2).status == 200 else 1)"]
CMD ["lumen", "serve", "--host", "0.0.0.0", "--port", "8771"]
