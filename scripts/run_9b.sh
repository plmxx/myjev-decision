#!/bin/bash
# Unattended Qwen3.5-9B-Base + capability mixture training on a single 32GB GPU.
# Same data, hyperparameters and evaluation as the 4B runs, so results are comparable.
#
#   MODEL=Qwen/Qwen3.5-9B-Base TAG=base9b bash scripts/run_9b.sh
#
# Peak VRAM is estimated at ~25 GB at batch 8 (weights 19.3 GB + activations 6.0 GB,
# extrapolated from the measured 4B run). A 24 GB card will not fit; this script retries
# with smaller batches if the first attempt runs out of memory.
# Expected wall clock on an RTX 5090: ~110 min training + ~10 min eval, about $1.
set -uo pipefail

MODEL="${MODEL:-Qwen/Qwen3.5-9B-Base}"
TAG="${TAG:-base9b}"
LOG="/workspace/${TAG}.log"

while pgrep -f provision_vast >/dev/null; do sleep 10; done
source /venv/main/bin/activate
cd /workspace/myjev
export HF_HUB_DISABLE_XET=1 PYTORCH_ALLOC_CONF=expandable_segments:True

echo "== smoke $(date -u +%FT%TZ)" >> "$LOG"
python -m myjev.train_torch --model "$MODEL" --out "adapters/smoke_${TAG}" \
  --limit 600 --epochs 0.2 --batch-size 4 --grad-checkpoint \
  --log-every 10 --save-every 10000 --eval-per-set 0 >> "$LOG" 2>&1
echo "smoke_exit=$?" >> "$LOG"

run_train() {
  python -m myjev.train_torch --model "$MODEL" --out "$3" \
    --epochs 1 --batch-size "$1" --grad-checkpoint --max-tokens "$2" \
    --log-every 50 --save-every 500 --eval-per-set 1000 >> "$LOG" 2>&1
}

# (batch, max_tokens, output): first configuration that completes wins.
for config in "8 1024 adapters/${TAG}_wanli" \
              "4 1024 adapters/${TAG}_wanli_b4" \
              "2 1024 adapters/${TAG}_wanli_b2" \
              "4 768 adapters/${TAG}_wanli_b4_768"; do
  set -- $config
  echo "== train batch $1 max $2 $(date -u +%FT%TZ)" >> "$LOG"
  run_train "$1" "$2" "$3"
  code=$?
  echo "train_exit=$code" >> "$LOG"
  if [ "$code" -eq 0 ]; then break; fi
  if ! grep -q OutOfMemory "$LOG"; then
    echo "non-OOM failure, stopping" >> "$LOG"
    break
  fi
done

date -u +"finished_at=%FT%TZ" >> "$LOG"
touch /workspace/DONE
# Leave time for the Mac to pull results; a stopped instance can fail to restart and lose them.
sleep 900

eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^(CONTAINER_ID|CONTAINER_API_KEY)=' | sed 's/^/export /')"
for attempt in 1 2 3; do
  vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" >> "$LOG" 2>&1 && break
  sleep 30
done
echo "stop_done $(date -u +%FT%TZ)" >> "$LOG"