FROM ytblc-spark-ml:3.5.6-v1

# Cài đặt PyTorch CPU tương ứng với phiên bản training
RUN pip install --no-cache-dir \
    torch==2.14.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Cài đặt các thư viện inference cho Transformer
COPY requirements-spark-bert.txt /tmp/requirements-bert.txt

RUN pip install --no-cache-dir \
    -r /tmp/requirements-bert.txt \
    && pip check

# Không tải model từ Internet khi thực hiện inference
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false