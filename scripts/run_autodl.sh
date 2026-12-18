#!/bin/bash
# Unattended capability-mixture training on an AutoDL GPU instance.
#
#   bash scripts/run_autodl.sh
#   MODEL=Qwen/Qwen3.5-4B TAG=zh4b ZH_INTENT=11000 bash scripts/run_autodl.sh
#
# AutoDL has no stop API, so this script only stops *training*: watch the log, copy the
# adapter off the box, then power the instance off from the console. Disk keeps billing
# until the instance is destroyed.
set -uo pipefail

MODEL="${MODEL:-Qwen/Qwen3.5-2B}"
TAG="${TAG:-zh2b}"
ZH_INTENT="${ZH_INTENT:-8000}"
EPOCHS="${EPOCHS:-1}"
BATCH="${BATCH:-16}"
MAX_TOKENS="${MAX_TOKENS:-1024}"
GRAD_CHECKPOINT="${GRAD_CHECKPOINT:-1}"
WORK="${WORK:-/root/autodl-tmp/myjev-decision}"
LOG="${LOG:-/root/autodl-tmp/${TAG}.log}"

# AutoDL's academic acceleration reaches huggingface.co; without it, use the mirror.
if [ -f /etc/network_turbo ]; then
  source /etc/network_turbo
  export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
else
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
fi
export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf}"
export HF_HUB_DISABLE_XET=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

cd "$WORK" || { echo "no $WORK; clone plmxx/myjev-decision there first" >&2; exit 1; }
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi

GRAD_FLAG=""
[ "$GRAD_CHECKPOINT" = "1" ] && GRAD_FLAG="--grad-checkpoint"

echo "== start $(date -u +%FT%TZ) model=$MODEL tag=$TAG zh_intent=$ZH_INTENT" | tee -a "$LOG"

run_train() {
  python -m myjev.train_torch --model "$MODEL" --out "adapters/${TAG}" \
    --commercial --zh-intent "$ZH_INTENT" \
    --epochs "$EPOCHS" --batch-size "$1" --max-tokens "$MAX_TOKENS" $GRAD_FLAG \
    --log-every 50 --save-every 500 --eval-per-set 1000 >> "$LOG" 2>&1
}

# (batch, max_tokens): the first configuration that completes wins. The smaller ones only
# run after the log shows an OOM, so a real error stops the loop instead of being retried.
for config in "$BATCH $MAX_TOKENS" "8 $MAX_TOKENS" "4 $MAX_TOKENS" "4 768"; do
  set -- $config
  echo "== train batch $1 max $2 $(date -u +%FT%TZ)" | tee -a "$LOG"
  run_train "$1"
  code=$?
  echo "train_exit=$code" >> "$LOG"
  if [ "$code" -eq 0 ]; then break; fi
  if ! grep -q "out of memory" "$LOG"; then
    echo "non-OOM failure, stopping" | tee -a "$LOG"
    break
  fi
done

date -u +"finished_at=%FT%TZ" >> "$LOG"
touch /root/autodl-tmp/DONE
echo "== done. results: adapters/${TAG}/eval.json"
echo "== copy them off (scp -P <port> ...), then power the instance off in the AutoDL console"