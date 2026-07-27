#!/bin/bash
# Sync a project directory to all workers via rsync.
#
# Usage:
#   ./rsync_to_workers.sh [SOURCE_DIR] [REMOTE_SUBPATH]
#
# Defaults:
#   SOURCE_DIR      = current working directory
#   REMOTE_SUBPATH  = basename of SOURCE_DIR (placed under /home/ivantha/projects/)
#
# SMB is the primary code-sharing mechanism; this is a fallback for when SMB is
# unavailable or for machines outside the SMB mount.

set -euo pipefail

WORKERS=(ivantha-worker-0 ivantha-worker-1)

SOURCE_DIR="${1:-$(pwd)}"
SUBPATH="${2:-$(basename "$SOURCE_DIR")}"
REMOTE_BASE="/home/ivantha/projects"

EXCLUDES=(
    --exclude '.git/'
    --exclude '__pycache__/'
    --exclude '*.pyc'
    --exclude '.venv/'
    --exclude 'tmp'  # no trailing slash: also matches a `tmp` symlink, so --delete does not remove
                     # it. Workers symlink tmp -> /mnt/mac mount; 'tmp/' (dirs only) left it unprotected.
    --exclude 'runs' # same trick: workers symlink runs -> /mnt/mac so campaign results land on the
                     # Mac. Without this exclude, rsync replaced the symlink with a full local copy
                     # of runs/ and live campaigns silently wrote to worker-local disk instead
                     # (bit the exp-3-crafter recentre campaign on 2026-07-12; issue #11).
    --exclude '.env'
    --exclude 'wandb/'
    --exclude '*.egg-info/'
    --exclude '.mypy_cache/'
    --exclude '.pytest_cache/'
)

for host in "${WORKERS[@]}"; do
    echo "Syncing $SOURCE_DIR -> $host:$REMOTE_BASE/$SUBPATH ..."
    rsync -avz --delete "${EXCLUDES[@]}" "$SOURCE_DIR/" "$host:$REMOTE_BASE/$SUBPATH/"
done

echo "All workers synced."
