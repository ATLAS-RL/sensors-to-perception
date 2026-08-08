#!/usr/bin/env bash
# Verify that every released project lock matches its public pyproject.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECTS=(
  "experiments/strand-a-reward/exp-0-ga-optimized-reward-weights"
  "experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison"
  "experiments/strand-b1-prescribed"
  "experiments/strand-b1-crossenv"
  "experiments/strand-b2-emergent"
  "experiments/strand-b3-sensory"
  "experiments/strand-b4-cfs"
  "experiments/strand-c-coevo"
  "experiments/thread-t-reeval"
  "common"
  "tools/odysseus"
)

if ! command -v uv >/dev/null 2>&1; then
  echo "LOCK VERIFICATION FAILED: uv is not installed." >&2
  exit 1
fi

fail=0
for project in "${PROJECTS[@]}"; do
  if [[ ! -f "$ROOT/$project/uv.lock" ]]; then
    printf '  MISSING  %s/uv.lock\n' "$project"
    fail=1
    continue
  fi
  output="$(cd "$ROOT/$project" && uv lock --check 2>&1)"
  status=$?
  if [[ $status -eq 0 ]]; then
    printf '  OK       %s\n' "$project"
  else
    printf '  FAIL     %s\n' "$project"
    printf '%s\n' "$output" | sed 's/^/           /'
    fail=1
  fi
done

if [[ $fail -eq 0 ]]; then
  echo "LOCKS VERIFIED: all 11 released project locks match their public manifests."
else
  echo "LOCK VERIFICATION FAILED: regenerate stale locks after release dependency rewrites." >&2
fi
exit "$fail"
