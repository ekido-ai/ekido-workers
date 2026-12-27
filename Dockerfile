FROM python:3.12-slim-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates
RUN git clone --depth 1 --branch v0.4.7 https://github.com/ekido-ai/ekido-core.git /core \
    && test "$(git -C /core rev-parse HEAD)" = 61c7b84c39fe00fc3a18a851e3e87b830cf2b31c
COPY image-constraints.txt .
RUN python -m venv /venv \
    && /venv/bin/pip install --no-cache-dir --no-compile -c image-constraints.txt \
        /core/packages/ekido_core \
        --extra-index-url https://download.pytorch.org/whl/cpu torch numpy safetensors transformers peft accelerate \
    && /venv/bin/pip check

FROM python:3.12-slim-bookworm
ENV PATH=/venv/bin:$PATH HOME=/data PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /opt/ekido/app
COPY --from=build /venv /venv
USER 10001:10001
ENV VERIFIER_STATE_DIR=/data HF_HOME=/data/huggingface TORCH_HOME=/data/torch
COPY runtime/ekido_runtime ./ekido_runtime
COPY verifier/ekido_verifier ./ekido_verifier
CMD ["sh", "-ec", "exec python -m ekido_verifier.worker --coordinator \"${COORDINATOR_URL:?set COORDINATOR_URL}\" --device cpu"]
