FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    mpg123 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r requirements-docker.txt

ENV OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp" \
    YOLO_CONFIG_DIR="/tmp/Ultralytics" \
    PYTHONUNBUFFERED=1

COPY detect.py rtsp_tool.py server.py export_onnx.py ./
COPY templates/ ./templates/

EXPOSE 8090

CMD ["python", "server.py", "--host", "0.0.0.0", "--port", "8090"]
