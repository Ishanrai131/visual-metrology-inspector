# syntax=docker/dockerfile:1
#
# Multi-stage edge image for the Visual Metrology Inspector.
#
#   builder  installs the Python dependencies into /opt/venv
#   runtime  keeps only the venv and the source: no pip cache, no build tools
#
# The image uses python:3.10-slim and adds the OpenCV runtime libraries.
# Build:  docker build -t visual-metrology-inspector .
# Run:    docker run --rm visual-metrology-inspector --source 0 --no-display

FROM python:3.10-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN python -m venv /opt/venv
COPY requirements.txt /tmp/requirements.txt
RUN /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install -r /tmp/requirements.txt


FROM python:3.10-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PATH=/opt/venv/bin:$PATH

# libgl1 + libglib2.0-0 are the shared libraries OpenCV needs.
# libgomp1 is the OpenMP runtime used by ONNX Runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY configs ./configs
COPY src ./src

# Run as an unprivileged user. /app/reports is the default output folder.
RUN useradd --create-home --uid 10001 inspector \
    && mkdir -p /app/reports \
    && chown -R inspector /app/reports
USER inspector

# ENTRYPOINT runs the pipeline directly:
#   docker run --rm -v "$PWD/reports:/app/reports" visual-metrology-inspector \
#       --source /app/data/sample_parts/part.mp4 --no-display
ENTRYPOINT ["python", "src/edge/pipeline.py"]
CMD ["--help"]
