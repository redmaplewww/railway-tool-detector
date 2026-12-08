FROM python:3.11

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/model \
    DEVICE=cpu \
    PORT=8000

WORKDIR /app
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5,<3" "torchvision>=0.20,<1" \
    && pip install --requirement requirements.txt

COPY model /app/model
COPY testbench /app/testbench

WORKDIR /app/testbench
EXPOSE 8000
CMD ["python", "app.py"]
