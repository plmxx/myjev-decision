# Serving image for the myjev decision model: FastAPI + PyTorch on NVIDIA GPUs.
#
# The weights are baked in at build time (base model + LoRA adapter, merged at load), so a cold
# start only pays for the image pull and loading ~9 GB into GPU memory; the container never
# touches the network for weights (HF_HUB_OFFLINE=1). Build context must be the repository root:
#
#   docker build -t myjev-service .
#
# Override what is served at runtime with MODEL / ADAPTER / TEMPERATURE environment variables.
FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime

ARG BASE_REPO=Qwen/Qwen3.5-4B-Base
ARG ADAPTER_REPO=zhangleibj/myjev-4b-decision
# Build machines in mainland China reach huggingface.co unreliably; build with
# --build-arg HF_ENDPOINT=https://hf-mirror.com to use a mirror instead.
ARG HF_ENDPOINT=https://huggingface.co

ENV PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_XET=1 \
    HF_ENDPOINT=${HF_ENDPOINT} \
    PIP_NO_CACHE_DIR=1 \
    MYJEV_BACKEND=torch \
    HOST=0.0.0.0 \
    PORT=8080

# flash-linear-attention is pure Triton and installs without a compiler. causal-conv1d needs
# nvcc, which this runtime image does not ship; without it transformers uses its PyTorch
# convolution, which is fine for inference-length inputs.
RUN pip install --no-cache-dir \
        "transformers>=5.22.1" "peft>=0.21.2" "accelerate>=1.15.0" \
        "fastapi>=0.165.0" "uvicorn>=0.55.0" "huggingface_hub>=2.4.0" && \
    (pip install --no-cache-dir flash-linear-attention || \
     echo "flash-linear-attention unavailable: falling back to reference kernels")

RUN python -c "from huggingface_hub import snapshot_download as d; \
d('${BASE_REPO}', local_dir='/models/base', allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja']); \
d('${ADAPTER_REPO}', local_dir='/models/adapter', allow_patterns=['adapter_config.json','adapter_model.safetensors'])" && \
    test -f /models/base/config.json && test -f /models/adapter/adapter_config.json

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps -e .

RUN useradd -m -u 10001 app && chown -R app /app
USER app
ENV MODEL=/models/base \
    ADAPTER=/models/adapter \
    TEMPERATURE=1.411 \
    HF_HUB_OFFLINE=1

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=4).status==200 else 1)"

CMD ["python", "-m", "myjev.service"]
