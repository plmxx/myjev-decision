#!/bin/bash
# Retrain Qwen3.5-9B-Base with the 4B recipe, then evaluate 9B and 4B on the same GPU with
# per-item predictions, so the two arms can go straight into significance.py.
#
#   nohup bash scripts/rerun_9b.sh </dev/null >/dev/null 2>&1 &
#
# Differences from run_9b.sh, after the first 9B run lost its log and could not be verified:
#   - every attempt writes to its own fresh directory, and the log records which one finished;
#   - training saves a checkpoint only at the end of an attempt that exits 0 (marker file FINAL);
#   - no automatic stop for 2 hours after DONE, so results can be pulled first.
set -uo pipefail

TAG="${TAG:-base9b_v2}"
LOG="/workspace/${TAG}.log"
source /venv/main/bin/activate
cd /workspace/myjev
export HF_HUB_DISABLE_XET=1 PYTORCH_ALLOC_CONF=expandable_segments:True

winner=""
for config in "8 1024 adapters/${TAG}_b8" "4 1024 adapters/${TAG}_b4"; do
  set -- $config
  rm -rf "$3"
  echo "== train batch $1 max $2 out $3 $(date -u +%FT%TZ)" >> "$LOG"
  python -m myjev.train_torch --model Qwen/Qwen3.5-9B-Base --out "$3" \
    --epochs 1 --batch-size "$1" --grad-checkpoint --max-tokens "$2" \
    --log-every 50 --save-every 100000 --eval-per-set 0 >> "$LOG" 2>&1
  code=$?
  echo "train_exit=$code out=$3" >> "$LOG"
  if [ "$code" -eq 0 ]; then winner="$3"; touch "$3/FINAL"; break; fi
  grep -q OutOfMemory "$LOG" || { echo "non-OOM failure, stopping" >> "$LOG"; break; }
done

if [ -n "$winner" ]; then
  echo "== eval 9B $winner $(date -u +%FT%TZ)" >> "$LOG"
  python -m myjev.eval_torch --model Qwen/Qwen3.5-9B-Base --adapter "$winner" --per-set 1000 \
    --save-predictions "/workspace/pred_${TAG}.json" >> "$LOG" 2>&1
  echo "eval9b_exit=$?" >> "$LOG"
  # 4B arm on the same GPU, same backend, same rows: the published v0.3.0 adapter.
  echo "== eval 4B $(date -u +%FT%TZ)" >> "$LOG"
  python -m myjev.eval_torch --model Qwen/Qwen3.5-4B-Base --adapter zhangleibj/myjev-4b-decision \
    --per-set 1000 --out /workspace/eval_4b_gpu.json \
    --save-predictions /workspace/pred_4b_gpu.json >> "$LOG" 2>&1
  echo "eval4b_exit=$?" >> "$LOG"
fi

date -u +"finished_at=%FT%TZ" >> "$LOG"
touch /workspace/DONE_${TAG}
sleep 7200

eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^(CONTAINER_ID|CONTAINER_API_KEY)=' | sed 's/^/export /')"
vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" >> "$LOG" 2>&1
echo "stop_done $(date -u +%FT%TZ)" >> "$LOG"
