#!/usr/bin/env bash
#
# verify_snapshot.sh — prove this release is a faithful export of its sources.
#
# For each subtree, re-export the source repository at the commit recorded in
# PROVENANCE.md, diff it against what shipped, and filter out ONLY the
# deviations declared there. Anything left over is an unexpected difference and
# fails the run.
#
# Requires read access to the private source repositories, so this is a check
# the author can run, not a reader. Point SRC_ROOT at the workspace holding
# them.
#
# Usage:  ./scripts/verify_snapshot.sh [SRC_ROOT]
# Exit:   0 = every subtree matches source plus declared patches
#         1 = at least one unexpected difference

set -uo pipefail

SRC_ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
REL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# --- Subtree table: "<source repo>|<commit>|<path in this release>" -----------
SUBTREES=(
  "exp-0-ga-optimized-reward-weights|192d91a|experiments/strand-a-reward/exp-0-ga-optimized-reward-weights"
  "exp-1-cross-space-optimizer-comparison|e8f6376|experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison"
  "exp-3-foveated-vision|a9e7e02|experiments/strand-b1-prescribed"
  "exp-3-crafter-crossenv|6eabcd2|experiments/strand-b1-crossenv"
  "exp-4-emergent-foveation|4119a18|experiments/strand-b2-emergent"
  "exp-2-progressive-sensory-development|3136b23|experiments/strand-b3-sensory"
  "exp-6-cortical-frequency-scaffolding|c6e55b7|experiments/strand-b4-cfs"
  "exp-5-reward-sensory-coevolution|d9afe6c|experiments/strand-c-coevo"
  "paired-offset-reevaluation|3fca821|experiments/thread-t-reeval"
  "atlas-commons|8d46079|common"
  "odysseus|0c3df22|tools/odysseus"
)

# --- Declared deviations, per PROVENANCE.md ----------------------------------
# Internal instructions are removed only when they occur at a source-export
# root. A nested file with the same basename is not covered by this allowance.
EXPECTED_REMOVED=( "CLAUDE.md" "AGENTS.md" )

# Curated files are approved by exact subtree-relative path *and* exact release
# digest. This prevents a newly modified README.pyproject.toml/.gitignore from
# being accepted merely because its basename happens to be familiar, and it
# makes later edits to the declared patch set fail until reviewed here.
# Each entry is "<release subtree>|<relative path>|<sha256>".
EXPECTED_MODIFIED_PATHS=(
  "experiments/strand-a-reward/exp-0-ga-optimized-reward-weights|README.md|0662c64c305e943f020a0d549a1092ead450de68b696f06f0965888bc66187e1"
  "experiments/strand-a-reward/exp-0-ga-optimized-reward-weights|pyproject.toml|b6b04024fab09cb1930449cc420e214c040c0dee529f623bf52e81d90d4808b6"
  "experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison|.gitignore|72b8ba1f027eaade74a8c6a029f3f1fec9df444663feac45a933c8e232a580f8"
  "experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison|README.md|93d166f45e2a270e9cd122c9468b17bc7d462557e06b0824f76904abedd47ad1"
  "experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison|pyproject.toml|9439a7580807a26068a51824baa7acc5edbec3562389733532c717787539fdb9"
  "experiments/strand-b1-prescribed|.gitignore|7b33b4247a40b3f4bae84de29fe4439a4f1d390159c410ad36130fec533bc503"
  "experiments/strand-b1-prescribed|exp3/training/trainer.py|e210ed0da460b90e01baa868847716e013733bbf46012149d3fbbd38ab216532"
  "experiments/strand-b1-prescribed|README.md|5b466e3676397463c2e469377771c255442969ef6a9135978ff42d2a85861037"
  "experiments/strand-b1-prescribed|pyproject.toml|a23f15d4f4504c65ce520a69f3f5d22ced84bfbb978d9c55231dfb688381723e"
  "experiments/strand-b1-crossenv|exp3/training/trainer.py|d110b084f39555f2452b86a942d43930d7a142ead990b306d3e556d94bc81e9d"
  "experiments/strand-b1-crossenv|README.md|66ff3fec2c8631f37f445832f548bb39c5ceab84f0686eeb5a88829bfa17c08d"
  "experiments/strand-b1-crossenv|pyproject.toml|e4bbeedc9ed8915f4b32d5321565a9a580068bb26e918b06ca978af666035936"
  "experiments/strand-b2-emergent|.gitignore|5a3811677230862095884d7e71654f0dc1d99c843b244c9c8b4069a2af6241d4"
  "experiments/strand-b2-emergent|exp4/training/trainer.py|17a9fe82ed285a99f567fef0316bb3fb2dcb4c491180160aad88c76106b28e4f"
  "experiments/strand-b2-emergent|README.md|de624a746d8ad0ffd0ab443fead61f3e05abbbb43576bd0afda98b9c30a2d325"
  "experiments/strand-b2-emergent|pyproject.toml|3b99516a5813dddc542f7f474dead5c487a83e2e86007758d4ef7b7f52e93d05"
  "experiments/strand-b3-sensory|exp2/distillation/trainer.py|8fa608bc18564dbe5eb8880d0cd1e5ce8dc64db56c20b3375719dab4c5b47df0"
  "experiments/strand-b3-sensory|exp2/training/trainer.py|e002f452c939f26528dca638de3b641aff7a53e7d00938f5777952d57e612d9d"
  "experiments/strand-b3-sensory|README.md|f5e621f78f5db77d84e0474339910717b5dcd1c033f030284d839394dafa7cb3"
  "experiments/strand-b3-sensory|pyproject.toml|675db578841c6a1121792b9f94fdec694b48ca55a66a66597110abc0da50f5b8"
  "experiments/strand-b4-cfs|README.md|5f42eaa8f4412c30649dc92c320f0c8bdb5b1e5f47e3b85ea6597e8eb7258e44"
  "experiments/strand-b4-cfs|pyproject.toml|364cb4e39487ad490bde923a2b7b9ed4bd426c5bc4273f5c675a3ac273cafa87"
  "experiments/strand-c-coevo|.gitignore|b13dc3a7c5b949afa6dc2c4bcdd0f894f1a5bdd109bfb2ea9b6217ae33c4ace5"
  "experiments/strand-c-coevo|README.md|27c631bf74c10422324fb9ccbeb34f2ff6f1d4efe79f51969aeadc822f00b4c3"
  "experiments/strand-c-coevo|scripts/analyze_phase3.py|69977775652c3fe6f083587988d8fe9eb34545379a5756db15805343ddf342a3"
  "experiments/strand-c-coevo|scripts/analyze_h3_power.py|28163a5260fae60c5aea9f82d979842acee29fca18083930c80d9a485b2e8dbe"
  "experiments/strand-c-coevo|exp5/analysis/interaction_analysis.py|7183befe1daeb9d1b8c197622334d47deeed89b61f0700ff65c18456f6df4730"
  "experiments/strand-c-coevo|tests/test_interaction_analysis.py|771e863d1b24894af8ff16fada4a4d6430a60e9e8a27bdeb097982586f5e5a39"
  "experiments/strand-c-coevo|pyproject.toml|9572bc21960e1e0739ab1ef8a5ee92878753a886151f2deebafc2454fa9e6173"
  "experiments/thread-t-reeval|README.md|7b137bf7c81bc5860337604a2e98a7805dbbf190c753f14f5eb46efd9bc2d81c"
  "experiments/strand-a-reward/exp-0-ga-optimized-reward-weights|uv.lock|c985831d538c3c88860f4031d15b8d853c8a1b7ee7b3cab00b5219f6eb0df0d4"
  "experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison|uv.lock|e6bc2c5bf0dcfb293e810eee37e1dd4721baca88cdce233f2b65b62b4dd41f27"
  "experiments/strand-b1-prescribed|uv.lock|e1f51e43378bcc94a556f7213daa22f32ba61f580a82c6f7ac92c9bc9d3d7ac1"
  "experiments/strand-b1-crossenv|uv.lock|6c22cf849ab45797283d6f760955b656be8d2b588e22339434233158694ab29e"
  "experiments/strand-b2-emergent|uv.lock|d36c7c1aa0027e6256229cda46c3bc05847772dafb7df54c0edd6d9e05ca14b7"
  "experiments/strand-b3-sensory|uv.lock|50399b311a2891709388f3684ea7531dd0b3b2307aa05fec287997a546e46c54"
  "experiments/strand-c-coevo|uv.lock|a53dfdaf8b6b58704dbc882ba87a4a05ba3687893fcb9d5bccbcb66057b011a4"
  "experiments/strand-b3-sensory|runs/2026-04-14_00-50_plan3-a1-aux-prediction/aggregate_plan3_a1.json|c3818cb149d4a723f4678c3b56e8e911064fcf1a839fc7fc0ce8d55948d8c858"
  "experiments/strand-b3-sensory|runs/2026-04-14_22-15_plan3-a1-n10-confirm/aggregate_plan3_a1.json|4b0ced520f5ff6bde3a339655b4d2d5b51c5696ef0f054d64522da67adbdb3ab"
  "experiments/strand-b3-sensory|runs/2026-04-15_08-55_plan3-a1-n15-extend/aggregate_plan3_a1.json|acc05c6f4bc40537b7b15f1cd0a2fcc442a57325557133a29d8b423c22fad4ff"
  "experiments/strand-b3-sensory|runs/2026-04-15_16-55_plan4-a1/aggregate_plan4_a1.json|3532031d30134083216951efb08f3c2f38a40155e628f5fbedf0b9c4a023f2a9"
)

# Exact release-added files are approved by path and digest, like modified files.
EXPECTED_ADDED_FILE_PATHS=(
  "experiments/strand-c-coevo|tests/test_h4.py|d7cc906631af996bf12223acb2cb5034cac8c93476ac713d393fde7e30377030"
  "experiments/strand-c-coevo|tests/test_phase3_factorial.py|1f093718b85e37c211fc7bbec475262a988eb027a89c778d4cd9e3ceb4dc7591"
  "experiments/strand-b4-cfs|uv.lock|29314c25d4a1433e481a32d8402398ab7b2b47c4a8c284c391b546762c1249ae"
)

# Recovered payload directories, declared per subtree so the allowance cannot
# leak to a subtree that has no business carrying it. Each entry is
# "<release path>|<extended-regex matching the subtree-relative path>".
# These exist because the source repositories left this data untracked; see
# PROVENANCE.md "Recovered payload" for what each one is and why it ships.
EXPECTED_ADDED_PATHS=(
  "experiments/strand-b1-prescribed|^runs/[^/]+/seeds$"
  "experiments/strand-b1-prescribed|^tmp$"
  "experiments/strand-b2-emergent|^runs/[^/]+/seeds$"
  "experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison|^tmp$"
  "experiments/strand-c-coevo|^tmp$"
)

is_expected() {  # $1 = subtree-relative path, $2 = diff kind, $3 = release path
  local rel="$1" kind="$2" subtree="${3:-}" entry pfx re declared_rel declared_sha actual_sha
  case "$kind" in
    removed)
      for e in "${EXPECTED_REMOVED[@]}"; do [[ "$rel" == "$e" ]] && return 0; done ;;
    modified)
      for entry in "${EXPECTED_MODIFIED_PATHS[@]}"; do
        pfx="${entry%%|*}"
        declared_rel="${entry#*|}"; declared_rel="${declared_rel%%|*}"
        declared_sha="${entry##*|}"
        if [[ "$subtree" == "$pfx" && "$rel" == "$declared_rel" ]]; then
          actual_sha="$(shasum -a 256 "$REL_ROOT/$subtree/$rel" | awk '{print $1}')"
          [[ "$actual_sha" == "$declared_sha" ]] && return 0
          return 1
        fi
      done ;;
    added)
      for entry in "${EXPECTED_ADDED_FILE_PATHS[@]}"; do
        pfx="${entry%%|*}"
        declared_rel="${entry#*|}"; declared_rel="${declared_rel%%|*}"
        declared_sha="${entry##*|}"
        if [[ "$subtree" == "$pfx" && "$rel" == "$declared_rel" ]]; then
          actual_sha="$(shasum -a 256 "$REL_ROOT/$subtree/$rel" | awk '{print $1}')"
          [[ "$actual_sha" == "$declared_sha" ]] && return 0
          return 1
        fi
      done
      for entry in "${EXPECTED_ADDED_PATHS[@]}"; do
        pfx="${entry%%|*}"; re="${entry##*|}"
        [[ "$subtree" == "$pfx" && "$rel" =~ $re ]] && return 0
      done ;;
  esac
  return 1
}

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

fail=0
total_expected=0

for entry in "${SUBTREES[@]}"; do
  IFS='|' read -r repo commit path <<< "$entry"
  src="$SRC_ROOT/$repo"
  dst="$REL_ROOT/$path"

  if [[ ! -d "$src/.git" ]]; then
    printf '  MISSING  %-52s (required source repo not found at %s)\n' "$path" "$src"
    fail=1
    continue
  fi
  if [[ ! -d "$dst" ]]; then
    printf '  MISSING  %-52s (not in this release)\n' "$path"
    fail=1
    continue
  fi

  ref="$TMP/$(echo "$path" | tr '/' '_')"
  mkdir -p "$ref"
  if ! git -C "$src" archive "$commit" 2>/dev/null | tar -x -C "$ref"; then
    printf '  ERROR    %-52s (cannot export %s@%s)\n' "$path" "$repo" "$commit"
    fail=1
    continue
  fi

  unexpected=()
  expected=0

  diff_out="$TMP/$(echo "$path" | tr '/' '_').diff"
  diff_err="$TMP/$(echo "$path" | tr '/' '_').err"
  diff -rq "$ref" "$dst" >"$diff_out" 2>"$diff_err"
  diff_status=$?
  if [[ $diff_status -gt 1 ]]; then
    printf '  ERROR    %-52s (diff failed with status %d)\n' "$path" "$diff_status"
    sed 's/^/           /' "$diff_err"
    fail=1
    continue
  fi

  while IFS= read -r line; do
    case "$line" in
      "Only in $ref"*)
        f="${line#Only in }"; d="${f%%: *}"; b="${f##*: }"
        rel="${d#$ref}"; rel="${rel#/}"; rel="${rel:+$rel/}$b"
        if is_expected "$rel" removed "$path"; then expected=$((expected+1))
        else unexpected+=("removed: $rel"); fi ;;
      "Only in $dst"*)
        f="${line#Only in }"; d="${f%%: *}"; b="${f##*: }"
        rel="${d#$dst}"; rel="${rel#/}"; rel="${rel:+$rel/}$b"
        if is_expected "$rel" added "$path"; then expected=$((expected+1))
        else unexpected+=("added: $rel"); fi ;;
      "Files "*" differ")
        f="${line#Files }"; f="${f%% and *}"
        rel="${f#$ref/}"
        if is_expected "$rel" modified "$path"; then expected=$((expected+1))
        else unexpected+=("modified: $rel"); fi ;;
      *)
        if [[ -n "$line" ]]; then
          unexpected+=("unclassified diff output: $line")
        fi ;;
    esac
  done <"$diff_out"

  total_expected=$((total_expected + expected))

  if [[ ${#unexpected[@]} -eq 0 ]]; then
    printf '  OK       %-52s %s@%s (%d declared)\n' "$path" "$repo" "$commit" "$expected"
  else
    printf '  FAIL     %-52s %s@%s\n' "$path" "$repo" "$commit"
    for u in "${unexpected[@]}"; do printf '           UNEXPECTED DIFF  %s\n' "$u"; done
    fail=1
  fi
done

# --- Recovered payload: compare against the source WORKING TREE ---------------
# The loop above compares against `git archive`, which by construction cannot
# see files the source repositories left untracked. The recovered payload is
# exactly that, so it needs its own check against the working tree. Paths and
# contents are both compared: an earlier repair pass restored five seed
# directories into the wrong campaign, and the per-study counts still matched,
# so counting is not sufficient here.
echo
echo "  Recovered payload (compared against the source working tree):"
if ! python3 - "$SRC_ROOT" "$REL_ROOT" <<'PY'
import hashlib, sys
from pathlib import Path

SRC, REL = Path(sys.argv[1]), Path(sys.argv[2])
# Each tuple ends in the exact file count and SHA-256 of a sorted
# ``relative-path NUL content-digest NEWLINE`` manifest. The digest binds the
# filtered exp-1 payload without claiming that every source tmp file ships, and
# it rejects additions, omissions, renames, and content changes in every class.
CHECKS = [
    ("exp-3-foveated-vision", "experiments/strand-b1-prescribed",
     "runs/**/seeds", 554,
     "d2a8da31eeae4d5487e5785681333bf26436219a4edd82caaac708fd4d034c8f"),
    ("exp-4-emergent-foveation", "experiments/strand-b2-emergent",
     "runs/**/seeds", 240,
     "5a1d1057465274de5ddd18ccaf8f41c2b916a18210434ea186840111734eeee0"),
    ("exp-3-foveated-vision", "experiments/strand-b1-prescribed",
     "tmp", 1,
     "b4582fd5c674a20408092a09ed8e85ab50a68eac803b3f76622ab14d35d636bd"),
    ("exp-1-cross-space-optimizer-comparison",
     "experiments/strand-a-reward/exp-1-cross-space-optimizer-comparison",
     "tmp", 1699,
     "76571931a33e1ab9e3f6933c1f607666043f130ef8a65c1e52408679f6d993c0"),
    ("exp-5-reward-sensory-coevolution", "experiments/strand-c-coevo",
     "tmp", 543,
     "df8e0ed1dfa13eb2545a94182807fd873b4db8d0964ed15506484757c64c4830"),
]

def digest(p):
    if p.is_symlink():
        return "symlink:" + str(p.readlink())
    return hashlib.sha256(p.read_bytes()).hexdigest()

def tree_files(root, root_glob):
    found = {}
    for directory in root.glob(root_glob):
        if not directory.is_dir():
            continue
        for p in directory.rglob("*"):
            if p.is_file() or p.is_symlink():
                found[str(p.relative_to(root))] = p
    return found

def manifest_digest(files):
    h = hashlib.sha256()
    for rel, path in sorted(files.items()):
        h.update(rel.encode() + b"\0" + digest(path).encode() + b"\n")
    return h.hexdigest()

bad = 0
for src_repo, rel_dir, root_glob, expected_count, expected_manifest in CHECKS:
    s_root, r_root = SRC / src_repo, REL / rel_dir
    if not s_root.is_dir():
        print(f"    MISSING  {rel_dir} ({root_glob}) -- required source not found")
        bad = 1
        continue
    rel_map = tree_files(r_root, root_glob)
    manifest_ok = (
        len(rel_map) == expected_count
        and manifest_digest(rel_map) == expected_manifest
    )
    missing, differing = [], []
    for k, rp in sorted(rel_map.items()):
        sp = s_root / k
        if not (sp.exists() or sp.is_symlink()):
            missing.append(k)
        elif digest(sp) != digest(rp):
            differing.append(k)
    status = "OK" if manifest_ok and not (missing or differing) else "FAIL"
    print(f"    {status:8s} {rel_dir}  ({root_glob}) -- {len(rel_map)} files")
    if not manifest_ok:
        print("             RELEASE MANIFEST DIFFERS")
    for k in missing[:5]:
        print(f"             NOT IN SOURCE  {k}")
    for k in differing[:5]:
        print(f"             CONTENT DIFFERS  {k}")
    if not manifest_ok or missing or differing:
        bad = 1
sys.exit(bad)
PY
then
  fail=1
fi

echo
if [[ $fail -eq 0 ]]; then
  echo "SNAPSHOT VERIFIED: every subtree equals its source export plus $total_expected declared deviations,"
  echo "and each explicit recovered-payload manifest matches its source working-tree counterparts."
else
  echo "SNAPSHOT VERIFICATION FAILED."
  echo "An unexpected diff means a subtree was changed outside the patch set declared in"
  echo "PROVENANCE.md. Investigate the change rather than widening the filter above."
fi
exit $fail
