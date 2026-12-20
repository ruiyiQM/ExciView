#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
STATE_DIR="${STOP_HOOK_STATE_DIR:-${TMPDIR:-/tmp}}"
REPO_KEY="$(printf '%s' "$REPO_ROOT" | cksum | awk '{print $1 "-" $2}')"
COUNT_FILE="${STATE_DIR%/}/stop-hook-fails-${REPO_KEY}.count"

TMP_OUT="$(mktemp "${STATE_DIR%/}/stop-hook-out.XXXXXX")"
trap 'rm -f "$TMP_OUT"' EXIT

if bash "$REPO_ROOT/scripts/check.sh" >"$TMP_OUT" 2>&1; then
  rm -f "$COUNT_FILE"
  exit 0
fi

FAILS=0
if [[ -f "$COUNT_FILE" ]]; then
  RAW_FAILS="$(tr -d '[:space:]' <"$COUNT_FILE" || true)"
  if [[ "$RAW_FAILS" =~ ^[0-9]+$ ]]; then
    FAILS="$RAW_FAILS"
  fi
fi
FAILS=$((FAILS + 1))

if [[ "$FAILS" -ge 4 ]]; then
  rm -f "$COUNT_FILE"
  printf '{"systemMessage":"Stop hook circuit breaker opened after 3 failed auto-fix retries (4th consecutive failure); stopping for human review."}\n'
  exit 0
fi

printf '%s\n' "$FAILS" >"$COUNT_FILE"
tail -n 40 "$TMP_OUT" >&2
echo "Checks failed"
exit 2
