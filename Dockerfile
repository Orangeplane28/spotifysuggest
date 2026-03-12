# =============================================================================
# Dockerfile — spotifysuggest
# Context-Aware Next-Song Recommendation
# =============================================================================
#
# This is a development-oriented Dockerfile.  It installs all Python
# dependencies and copies the project source into the image.
#
# Build:
#   docker build -t spotifysuggest .
#
# Run an interactive shell:
#   docker run --rm -it spotifysuggest bash
#
# Run a specific pipeline stage:
#   docker run --rm \
#       -v $(pwd)/data:/app/data \
#       spotifysuggest \
#       python -m src.convert_to_parquet
#
# TODO: Add a multi-stage build (builder + slim runtime) before deploying
#       to reduce final image size.
# TODO: Switch to a GPU-enabled base image (e.g. nvidia/cuda) for faster
#       OpenL3 inference when a CUDA device is available.
# TODO: Add a non-root USER for production security hardening.
# =============================================================================

FROM python:3.11-slim

# ---------------------------------------------------------------------------
# System dependencies
# ---------------------------------------------------------------------------
# libsndfile1: required by soundfile / librosa for audio I/O
# ffmpeg:      required by librosa for MP3 decoding
# build-essential / libffi-dev: required to compile some Python C extensions
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    build-essential \
    libffi-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Working directory
# ---------------------------------------------------------------------------
WORKDIR /app

# ---------------------------------------------------------------------------
# Python dependencies
# ---------------------------------------------------------------------------
# Copy requirements first to leverage Docker layer caching — the dependencies
# layer is only rebuilt when requirements.txt changes.
# ---------------------------------------------------------------------------
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Project source
# ---------------------------------------------------------------------------
COPY . .

# Make src importable as a package from the /app root.
ENV PYTHONPATH="/app:${PYTHONPATH}"

# ---------------------------------------------------------------------------
# Default command
# ---------------------------------------------------------------------------
# Override at runtime with the desired pipeline stage.
# TODO: Replace with a proper entrypoint script once the full pipeline exists.
# ---------------------------------------------------------------------------
CMD ["python", "-c", "print('spotifysuggest container ready. Override CMD to run a pipeline stage.')"]
