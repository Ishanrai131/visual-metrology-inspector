# Edge inference image: runs the same on a laptop, a Raspberry Pi (linux/arm64)
# or an EC2 instance.
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# libglib2.0-0 is needed by OpenCV, libgomp1 by ONNX Runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY configs ./configs
COPY src ./src

# Usage:
#   docker run --rm -v "$PWD/reports:/app/reports" vision-metrology-inspector \
#       --source /app/data/sample_parts/part.mp4 --no-display
ENTRYPOINT ["python", "-m", "edge.pipeline"]
CMD ["--help"]
