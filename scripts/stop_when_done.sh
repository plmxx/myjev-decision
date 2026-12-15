#!/bin/bash
# Copy to /workspace on the instance and run in the background after training starts:
#   nohup setsid bash /workspace/myjev/scripts/stop_when_done.sh > /workspace/stop_when_done.out 2>&1 < /dev/null &
#
# It waits for the DONE marker the training wrapper writes, leaves a window to copy the
# adapter off the box, then stops the instance so GPU billing ends.
#
# NOTE: `stop` only ends GPU charges; disk is still billed until the instance is destroyed.
# Destroying wipes the container filesystem, so copy results off first.
set -uo pipefail

eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^(CONTAINER_ID|CONTAINER_API_KEY)=' | sed 's/^/export /')"
source /venv/main/bin/activate

MARKER="${MARKER:-/workspace/DONE}"
GRACE_SECONDS="${GRACE_SECONDS:-600}"

echo "waiting for $MARKER"
while [ ! -f "$MARKER" ]; do sleep 30; done
echo "training finished; copying results off within $GRACE_SECONDS s"
sleep "$GRACE_SECONDS"

for attempt in 1 2 3; do
  echo "stop attempt $attempt"
  if vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"; then
    echo "instance stopped"
    exit 0
  fi
  sleep 30
done
echo "FAILED to stop the instance after 3 attempts - stop it from the Vast.ai console"
exit 1
