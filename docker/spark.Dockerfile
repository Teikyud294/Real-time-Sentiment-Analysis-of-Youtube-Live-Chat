FROM python:3.11-slim-bookworm

# Cấu hình môi trường Python và Java
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 \
    PYSPARK_PYTHON=/usr/local/bin/python \
    PYSPARK_DRIVER_PYTHON=/usr/local/bin/python \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUTF8=1

# Giới hạn thread tính toán trong mỗi Python worker
ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

# Cài đặt Java Runtime cho Spark
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        openjdk-17-jre-headless \
        ca-certificates \
        procps \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cài đặt các thư viện phục vụ Spark và ML Inference
COPY requirements-spark-ml.txt /tmp/requirements.txt

RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && pip check

EXPOSE 4040

CMD ["python"]