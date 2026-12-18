#!/bin/bash
# Unattended capability-mixture training on an AutoDL GPU instance.
#
#   bash scripts/run_autodl.sh
#   MODEL=Qwen/Qwen3.5-4B TAG=zh4b BATCH=2 bash scripts/run_autodl.sh
#
# AutoDL has no stop API, so this script only stops *training*: watch the log, copy the
# adapter off the box, then power the instance off from the console. Disk keeps billing
# until the instance is destroyed.
set -uo pipefail

MODEL="${MODEL:-Qwen/Qwen3.5-4B-Base}"
TAG="${TAG:-zh4b}"
ZH_INTENT="${ZH_INTENT:-8000}"
EPOCHS="${EPOCHS:-1}"
BATCH="${BATCH:-8}"
MAX_TOKENS="${MAX_TOKENS:-1024}"
EVAL_PER_SET="${EVAL_PER_SET:-1000}"
GRAD_CHECKPOINT="${GRAD_CHECKPOINT:-1}"
WORK="${WORK:-/root/autodl-tmp/myjev-decision}"
LOG="${LOG:-/root/autodl-tmp/${TAG}.log}"

# AutoDL retired its academic accelerator, so huggingface.co is unreachable from these
# containers; hf-mirror is the working path. An explicit HF_ENDPOINT still wins.
if [ -f /etc/network_turbo ]; then source /etc/network_turbo; fi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf}"
export HF_HUB_DISABLE_XET=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

cd "$WORK" || { echo "no $WORK; clone plmxx/myjev-decision there first" >&2; exit 1; }
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi

GRAD_FLAG=""
[ "$GRAD_CHECKPOINT" = "1" ] && GRAD_FLAG="--grad-checkpoint"

echo "== start $(date -u +%FT%TZ) model=$MODEL tag=$TAG zh_intent=$ZH_INTENT batch<=$BATCH" | tee -a "$LOG"

run_train() {  # $1 batch, $2 max tokens
  python -m myjev.train_torch --model "$MODEL" --out "adapters/${TAG}" \
    --commercial --zh-intent "$ZH_INTENT" \
    --epochs "$EPOCHS" --batch-size "$1" --max-tokens "$2" $GRAD_FLAG \
    --log-every 20 --save-every 500 --eval-per-set "$EVAL_PER_SET" >> "$LOG" 2>&1
}

# Halve the batch after an OOM and stop on anything else. Only the output of the current
# attempt is searched, so an earlier OOM cannot excuse a genuine crash later.
attempt() {  # $1 batch, $2 max tokens -> sets trained=1 on success
  local start
  start=$(wc -c < "$LOG")
  echo "== train batch $1 tokens $2 $(date -u +%FT%TZ)" | tee -a "$LOG"
  run_train "$1" "$2"
  local code=$?
  echo "train_exit=$code (batch $1 tokens $2)" >> "$LOG"
  if [ "$code" -eq 0 ]; then trained=1; return 0; fi
  if tail -c +"$((start + 1))" "$LOG" | grep -q "out of memory"; then return 1; fi
  echo "non-OOM failure, stopping" | tee -a "$LOG"
  return 2
}

trained=0
b="$BATCH"
while [ "$b" -ge 1 ] && [ "$trained" -eq 0 ]; do
  attempt "$b" "$MAX_TOKENS"
  status=$?
  [ "$status" -eq 2 ] && break
  b=$((b / 2))
done
# Last resort on small cards: shorter sequences fit where batches no longer do.
if [ "$trained" -eq 0 ] && [ "$MAX_TOKENS" -gt 512 ]; then
  attempt 1 512 || true
fi

date -u +"finished_at=%FT%TZ" >> "$LOG"
touch /root/autodl-tmp/DONE
if [ "$trained" -eq 1 ]; then
  echo "== done. results: adapters/${TAG}/eval.json"
else
  echo "== training FAILED; see $LOG"
fi
echo "== copy them off (scp -P <port> ...), then power the instance off in the AutoDL console"