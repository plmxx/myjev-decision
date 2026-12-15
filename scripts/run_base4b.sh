#!/bin/bash
# Unattended 4B-Base + WANLI training run. Survives SSH disconnects (run via setsid).
# smoke -> full train (batch 8, auto-fallback to 4 on OOM) -> eval -> DONE -> auto-stop.
# `stop` preserves the container filesystem, so results survive until the instance is destroyed.
set -uo pipefail

MODEL="${MODEL:-Qwen/Qwen3.5-4B-Base}"
TAG="${TAG:-base4b}"
LOG="/workspace/${TAG}.log"
while pgrep -f provision_vast >/dev/null; do sleep 10; done
source /venv/main/bin/activate
cd /workspace/myjev
export HF_HUB_DISABLE_XET=1 PYTORCH_ALLOC_CONF=expandable_segments:True

echo "== smoke $(date -u +%FT%TZ)" >> "$LOG"
python -m myjev.train_torch --model "$MODEL" --out "adapters/smoke_${TAG}" \
  --limit 2000 --epochs 0.3 --batch-size 8 --grad-checkpoint \
  --log-every 10 --save-every 10000 --eval-per-set 0 >> "$LOG" 2>&1
echo "smoke_exit=$?" >> "$LOG"

run_train() {
  python -m myjev.train_torch --model "$MODEL" --out "$2" \
    --epochs 1 --batch-size "$1" --grad-checkpoint --max-tokens 1024 \
    --log-every 50 --save-every 500 --eval-per-set 1000 >> "$LOG" 2>&1
}

echo "== full train batch 8 $(date -u +%FT%TZ)" >> "$LOG"
run_train 8 "adapters/${TAG}_wanli"
code=$?
echo "train_b8_exit=$code" >> "$LOG"
if [ "$code" -ne 0 ] && grep -q OutOfMemory "$LOG"; then
  echo "== OOM, retrying batch 4 $(date -u +%FT%TZ)" >> "$LOG"
  run_train 4 "adapters/${TAG}_wanli_b4"
  echo "train_b4_exit=$?" >> "$LOG"
fi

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
