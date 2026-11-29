# Monitor image: live performance and drift as Prometheus metrics (monitor/main.py).
# Built from the repository root by infra/monitoring/docker-compose.yml, so the code is
# imported as the `monitor` package. Files sent to Docker: monitor/Dockerfile.dockerignore
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY monitor/requirements.txt monitor/requirements.txt
RUN pip install --no-cache-dir -r monitor/requirements.txt

COPY monitor/ monitor/

# Same uid as the API's user, which owns live.db on the shared volume
RUN useradd --create-home --uid 1000 monitor
USER monitor

EXPOSE 9000
CMD ["python", "-m", "monitor.main"]
