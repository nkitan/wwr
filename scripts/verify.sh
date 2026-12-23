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

python3 -m compileall -q "$ROOT_DIR/wwr_core" "$ROOT_DIR/scripts" "$ROOT_DIR/tests" || fail "compileall failed"
PYTHONPATH="$ROOT_DIR" python3 -m unittest discover -s "$ROOT_DIR/tests" -q || fail "python unit tests failed"
if command -v node >/dev/null 2>&1; then
  node --test "$ROOT_DIR/tests/test_web_physics.mjs" >/dev/null || fail "web physics tests failed"
fi
[ "$ERRORS" -eq 0 ] || exit 1
printf 'OK: verified wwr docs, scripts, tests, and physics core.\n'
