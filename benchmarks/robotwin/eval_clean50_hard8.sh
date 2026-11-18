#!/usr/bin/env bash
# Evaluate only Hard8 against an already-running server for this checkpoint.
set -euo pipefail

TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ $# -lt 1 || $# -gt 2 ]]; then
  printf 'Usage: %s CHECKPOINT_DIR [RUN_LABEL]\n' "$0" >&2
  printf 'Start the matching policy server first; configure ROBOTWIN_PORT and ROBOTWIN_GPU as needed.\n' >&2
  exit 2
fi
CHECKPOINT_DIR="$1"
RUN_LABEL="${2:-hard8_fdm_only}"
export ROBOTWIN_PATH="${ROBOTWIN_PATH:-/workspace/ly/robotwin_eval}"
export ROBOTWIN_PYTHON="${ROBOTWIN_PYTHON:-/workspace/ly/.venv-robotwin-download/bin/python}"
export ROBOTWIN_TEST_NUM="${ROBOTWIN_TEST_NUM:-10}"

exec bash "$TASK_ROOT/benchmarks/robotwin/multi_eval.sh" \
  --mode demo_clean --name "$RUN_LABEL" --ckpt-dir "$CHECKPOINT_DIR" \
  --host "${ROBOTWIN_POLICY_HOST:-127.0.0.1}" --port "${ROBOTWIN_PORT:-8848}" \
  --gpu "${ROBOTWIN_GPU:-0}" \
  "$TASK_ROOT/experiments/robotwin_clean50_hard8/tasks.txt"
