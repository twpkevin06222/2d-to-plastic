# syntax=docker/dockerfile:1.7
# One container = the whole app: API + built frontend, models from a bind-mounted folder.
#   docker compose up --build        (see README: weights must be downloaded first)
ARG CUDA_VERSION=13.0.2

# --- frontend: static build ---------------------------------------------------------------
FROM node:20-slim AS frontend
WORKDIR /src
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- build: Python 3.12 venv with the CUDA extensions compiled for sm_120 ---------------------
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu24.04 AS build
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git libsparsehash-dev \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /bin/uv
# Python lives in /opt/python so the runtime stage can copy it next to the venv that links it.
# One source build at a time: flash-attn alone takes ~40 GB RAM at MAX_JOBS=6 (pyproject.toml).
# Long timeout, few parallel downloads: the torch/CUDA wheels are GBs and time out on slow links.
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_CONCURRENT_BUILDS=1 \
    UV_HTTP_TIMEOUT=300 \
    UV_CONCURRENT_DOWNLOADS=4 \
    TORCH_CUDA_ARCH_LIST="12.0"
WORKDIR /app
RUN uv python install 3.12
# Dependencies first (slow, cached), then the project itself. third_party holds path sources
# (sam3, Direct3D-S2's voxelize extension) and the model code the adapters import.
COPY pyproject.toml uv.lock .python-version ./
COPY third_party third_party
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-install-project
COPY LICENSE ./
COPY src src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen

# --- runtime ------------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive
# gcc + libc headers: Triton compiles its launcher at run time (Direct3D-S2's sparse attention).
# GL/X/font libs: open3d, pyvista/vtk and pymeshlab load them; pymeshlab silently drops every
# filter plugin (decimation included) whose libOpenGL.so.0 is missing.
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc libc6-dev libgl1 libopengl0 libegl1 libglib2.0-0 libgomp1 libsm6 libxext6 \
        libxrender1 libfontconfig1 libfreetype6 libusb-1.0-0 libtbb12 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/python /opt/python
COPY --from=build /app /app
COPY --from=frontend /src/dist /app/frontend/dist
COPY tests /app/tests
COPY scripts /app/scripts
COPY models.lock.json /app/
WORKDIR /app
# HOME=/tmp: the container runs as the host user (compose), who has no home in the image;
# Triton, matplotlib and numba write their caches under it.
ENV PATH=/app/.venv/bin:$PATH \
    HOME=/tmp \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    IMG2PRINT_MODEL_DIR=/models \
    IMG2PRINT_OUTPUT_DIR=/outputs \
    HF_HUB_OFFLINE=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10m \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn", "img2print.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
