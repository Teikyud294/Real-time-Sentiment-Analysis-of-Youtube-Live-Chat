FROM python:3.11-slim-bookworm

WORKDIR /app
COPY docker/requirements-database.txt /tmp/requirements-database.txt
RUN pip install --no-cache-dir -r /tmp/requirements-database.txt && pip check
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1 PYTHONUTF8=1
CMD ["python", "-m", "src.database.consumer"]
