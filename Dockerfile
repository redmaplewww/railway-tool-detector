FROM python:3.11

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/model \
    DEVICE=cpu \
    PORT=8000

WORKDIR /app
COPY requirements.txt .

# 默认使用国内镜像源；海外环境可用 --build-arg 覆盖。
ARG PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
ARG TORCH_INDEX=https://mirror.sjtu.edu.cn/pytorch-wheels/cpu

RUN pip install --timeout 120 --retries 10 \
        --index-url "$TORCH_INDEX" --extra-index-url "$PIP_INDEX" \
        "torch>=2.5,<3" "torchvision>=0.20,<1" \
    && pip install --timeout 120 --retries 10 \
        --index-url "$PIP_INDEX" \
        --requirement requirements.txt

# ultralytics 会带入 opencv-python，运行时需要 libGL / libglib。
RUN apt-get update -o Acquire::Retries=5 \
    && apt-get install --yes --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY model /app/model
COPY testbench /app/testbench

WORKDIR /app/testbench
EXPOSE 8000
CMD ["python", "app.py"]
