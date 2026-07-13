# Relay Core (CCS provider-consistent tampering proxy) as a platform service.
# Base image parameterized via REGISTRY build arg; empty default pulls from
# Docker Hub. Authors set --build-arg REGISTRY=<host>/ for a private mirror.
ARG REGISTRY=
FROM ${REGISTRY}python:3.12-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" pydantic pyyaml httpx pandas
EXPOSE 2348
# upstream_url / polishing.base_url come from configs/default.yaml; keys from env.
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "2348"]
