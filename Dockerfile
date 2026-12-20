FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir "prometheus-client>=0.21.0"

COPY src/exporter.py /app/src/exporter.py
COPY data/ /app/data/

EXPOSE 8000

CMD ["python", "-m", "src.exporter"]
