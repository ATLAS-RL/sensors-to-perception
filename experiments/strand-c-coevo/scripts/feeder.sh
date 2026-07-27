#!/usr/bin/env bash
# Feeder: maintains N tasks in (queued + running) to enforce concurrency cap.
#
# Works around an odysseus daemon bug where max_per_worker is not consistently
# enforced across restarts/resumes. By keeping queued+running <= TARGET at all
# times, we bound actual concurrency even if the daemon would admit more.
#
# Usage:
#   TARGET=7 bash scripts/feeder.sh   # or run in background
#
# Stop with Ctrl-C / TaskStop — staged/ tasks remain for manual re-staging.

set -u

TARGET=${TARGET:-7}
ODYSSEUS_HOME=${ODYSSEUS_HOME:-$HOME/.odysseus}
STAGE_DIR=$ODYSSEUS_HOME/queue/staging
QUEUE_DIR=$ODYSSEUS_HOME/queue/queued
RUN_DIR=$ODYSSEUS_HOME/queue/running

echo "feeder: target concurrency=$TARGET, staged=$(ls $STAGE_DIR | wc -l | tr -d ' ')"

while true; do
  running=$(ls $RUN_DIR 2>/dev/null | wc -l | tr -d ' ')
  queued=$(ls $QUEUE_DIR 2>/dev/null | wc -l | tr -d ' ')
  total=$((running + queued))
  if [ "$total" -lt "$TARGET" ]; then
    need=$((TARGET - total))
    # Move at most `need` yamls from staging → queued.
    staged_files=$(ls $STAGE_DIR 2>/dev/null | head -n "$need")
    if [ -z "$staged_files" ]; then
      # Nothing left in staging; exit when running is empty too.
      if [ "$running" -eq 0 ]; then
        echo "feeder: staging empty and running=0; exiting"
        exit 0
      fi
    else
      moved=0
      for f in $staged_files; do
        mv "$STAGE_DIR/$f" "$QUEUE_DIR/$f" 2>/dev/null && moved=$((moved + 1))
      done
      echo "[$(date +%H:%M:%S)] feeder: running=$running queued=$queued total=$total → moved $moved (target=$TARGET)"
    fi
  fi
  sleep 15
done
