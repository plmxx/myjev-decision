#!/bin/bash
# Provision a fresh Vast.ai PyTorch instance for myjev training.
#
# A new instance starts from the plain image: nothing from the previous one survives
# unless it was on a mounted volume. Upload the code first, then run this:
#
#   tar czf /tmp/myjev.tgz -C . --exclude=.venv --exclude=.venv-torch --exclude=adapters \
#     --exclude=results --exclude=models --exclude=.git --exclude=__pycache__ .
#   scp /tmp/myjev.tgz <instance>:/tmp/
#   ssh <instance> 'mkdir -p /workspace/myjev && tar xzf /tmp/myjev.tgz -C /workspace/myjev'
#   ssh <instance> 'bash /workspace/myjev/scripts/provision_vast.sh'
#
# The two kernel packages are deliberately NOT in pyproject.toml: causal-conv1d compiles
# against CUDA and would break `uv sync` on a Mac. They are only needed on the GPU box.
set -euo pipefail

source /venv/main/bin/activate
cd /workspace/myjev

echo "== gpu"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "== python packages"
uv pip install "transformers>=5.22.1" "peft>=0.21.2" "accelerate>=1.15.0" "datasets>=5.1.0" "numpy>=2.5.4" pytest vastai

echo "== linear-attention kernels (Qwen3.5 is a hybrid model; without these it OOMs)"
uv pip install flash-linear-attention
MAX_JOBS=8 uv pip install causal-conv1d --no-build-isolation

echo "== project (no deps: the venv already has torch)"
uv pip install --no-deps -e .

echo "== verify"
python - <<'PY'
import torch, transformers, peft, datasets, fla, causal_conv1d
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu_ok", torch.cuda.is_available())
print("transformers", transformers.__version__, "peft", peft.__version__, "datasets", datasets.__version__)
print("fla", fla.__version__, "causal_conv1d", causal_conv1d.__version__)
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability())
PY

echo "== instance identity (for the auto-stop step)"
eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^(CONTAINER_ID|CONTAINER_API_KEY)=' | sed 's/^/export /')"
vastai show instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" --raw \
  | python -c 'import json,sys; d=json.load(sys.stdin); print("id", d.get("id"), "|", d.get("gpu_name"), "| $", round(d.get("dph_total") or 0, 3), "/hr")'

echo "== tests"
python -m pytest -q

echo "provisioned. Train with: python -m myjev.train_torch --model <repo> --out adapters/<name> --epochs 1 --batch-size 8 --grad-checkpoint"
