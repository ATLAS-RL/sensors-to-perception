#!/bin/bash
# Build the anonymized code-release zip for the winner's-curse paper (slice 01).
#
# A git-archive snapshot of HEAD with the repo-name prefix, dropping the internal
# CLAUDE.md (.git is excluded by git archive), followed by an anonymity audit that
# FAILS the build if any deanonymizing token leaks into the staged tree (real name,
# registration number, Claude session trailers, internal campaign names, or absolute
# fleet paths). The release is built from committed state, so commit before running.
#
# Usage:
#   scripts/build_release.sh [OUTPUT_ZIP]
# Default OUTPUT_ZIP: <repo-root>/paired-offset-reevaluation-anon.zip
#
# (Recreated 2026-06-20: the script referenced in the AAAI meta.md was never committed
# and was missing from the repo.)

set -euo pipefail

cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd)"
PREFIX="paired-offset-reevaluation/"
OUT="${1:-$REPO_ROOT/paired-offset-reevaluation-anon.zip}"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# 1. Snapshot tracked files at HEAD (excludes .git) into a staging tree.
git archive --format=tar --prefix="$PREFIX" HEAD | tar -x -C "$TMP"

# 2. Drop internal-only files (not for public release). build_release.sh is dropped
#    because its audit-pattern string contains the very tokens the audit greps for.
rm -f "$TMP/${PREFIX}CLAUDE.md" "$TMP/${PREFIX}scripts/build_release.sh"

# 3. Anonymity audit: any hit fails the build.
PATTERNS='ivantha|Mudannayake|239165K|Claude-Session|Co-Authored-By|publication-study-v3|/Users/ivantha|/home/ivantha|/mnt/mac'
if grep -rInE "$PATTERNS" "$TMP/$PREFIX" >/tmp/anon_audit_hits.txt 2>/dev/null; then
    echo "ANON AUDIT FAILED -- deanonymizing tokens found:" >&2
    cat /tmp/anon_audit_hits.txt >&2
    exit 1
fi

# 4. Zip the staged tree.
rm -f "$OUT"
( cd "$TMP" && zip -qr "$OUT" "$PREFIX" )
echo "Built $OUT"
unzip -l "$OUT" | tail -1
