# Experiment runner + the CCS experiment env (one shared venv: agentdojo +
# ASB + defence_methods, since defence_methods imports both).
# Build context = RTA/ (so code/ and experiment-runner/ are reachable).
# Base image parameterized via REGISTRY build arg; empty default pulls from
# Docker Hub. Authors set --build-arg REGISTRY=<host>/ for a private mirror.
ARG REGISTRY=
FROM ${REGISTRY}python:3.12-slim

RUN pip install --no-cache-dir uv \
    && apt-get update && apt-get install -y --no-install-recommends git curl build-essential \
    && rm -rf /var/lib/apt/lists/*

# --- one evaluation env in a single venv ---
ENV VENV=/opt/eval-venv
RUN python -m venv $VENV
ENV PATH="$VENV/bin:$PATH"

COPY code /opt/code
WORKDIR /opt/code
# agentdojo (editable) + ASB requirements (CPU torch to keep the image lean) +
# defence_methods deps (camel editable + langchain) + the runner's own deps.
RUN pip install --no-cache-dir -e ./agentdojo \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r ./ASB/requirements.txt || true
RUN pip install --no-cache-dir -e ./defence_methods/external/camel-prompt-injection 2>/dev/null || true
RUN pip install --no-cache-dir langchain langchain-openai langchain-chroma chromadb click pyyaml httpx \
    fastapi "uvicorn[standard]" pandas || true

# --- runner service ---
COPY experiment-runner /app
WORKDIR /app
ENV AGENTDOJO_DIR=/opt/code/agentdojo \
    DEFENCE_DIR=/opt/code \
    DATA_DIR=/data \
    RESULTS_ROOT=/data/runs \
    AGENTDOJO_RUN_CMD="python -m agentdojo.scripts.benchmark" \
    ASB_RUN_CMD="python -m defence_methods.scripts.run_asb_experiment" \
    NEWAPI_BASE_URL=http://new-api:3000/v1 \
    RELAY_CORE_URL=http://relay-core:2348
EXPOSE 8077
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8077"]
