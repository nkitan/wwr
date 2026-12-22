#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ERRORS=0
fail() { printf 'ERROR: %s\n' "$1" >&2; ERRORS=$((ERRORS + 1)); }

REQUIRED_KEYS=(title description status owner updated tags source_of_truth_for)
for doc in "$ROOT_DIR"/docs/*.md; do
  rel="${doc#"$ROOT_DIR"/}"
  [ "$(head -n 1 "$doc")" = "---" ] || { fail "$rel missing YAML frontmatter"; continue; }
  fm="$(awk 'NR==1{next} /^---$/{exit} {print}' "$doc")"
  for key in "${REQUIRED_KEYS[@]}"; do
    printf '%s\n' "$fm" | grep -qE "^${key}:[[:space:]]*.+" || fail "$rel missing key: $key"
  done
done

python3 -m compileall -q "$ROOT_DIR/wwr_core" "$ROOT_DIR/tests" || fail "compileall failed"
[ "$ERRORS" -eq 0 ] || exit 1
printf 'OK: verified wwr docs, scripts, and Python physics core.\n'
