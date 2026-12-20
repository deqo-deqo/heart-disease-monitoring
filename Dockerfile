FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir \
    "catboost>=1.2.7" \
    "evidently>=0.6.0,<0.7.0" \
    "fairlearn>=0.11.0,<0.14.0" \
    "scikit-learn>=1.5.0,<1.7.0" \
    "pandas>=2.2.0,<2.4.0" \
    "numpy>=1.26.0,<2.2.0" \
    "scipy>=1.13.0,<1.16.0" \
    "prometheus-client>=0.21.0"

COPY src/ /app/src/
COPY data/ /app/data/
COPY models/ /app/models/

EXPOSE 8000

CMD ["python", "-m", "src.exporter"]
