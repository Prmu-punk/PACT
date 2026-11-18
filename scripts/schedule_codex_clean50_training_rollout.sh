#!/usr/bin/env bash
set -Eeuo pipefail

# Schedule two follow-ups in the current Codex conversation:
#   +1h: start the Clean50 training without IDM/FDM consistency losses
#   +7h: inspect training progress and start Clean50 rollout, or schedule
#        another follow-up when training is not finished yet.
#
# This script is intentionally independent of the training/evaluation process.
# It only queues messages to the existing Codex thread; Codex performs the
# repository inspection and starts/stops GPU jobs when it receives them.

ROOT="/workspace/ly/OpenWAM"
CODEX_HOME="/workspace/ly/.codex"
CODEX_BIN="/root/.local/bin/codex"
THREAD_ID="01a1c9d1-e346-7df1-b847-a0e574c23e7e"
LOG_DIR="$ROOT/experiments/robotwin_clean50_fm_only"
LOG_FILE="$LOG_DIR/codex_schedule.log"
STATE_FILE="$LOG_DIR/codex_schedule.json"

mkdir -p "$LOG_DIR"

log() {
    printf '[%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" >> "$LOG_FILE"
}

queue_message() {
    local message="$1"
    local attempt
    for attempt in 1 2 3 4 5; do
        if env CODEX_HOME="$CODEX_HOME" "$CODEX_BIN" -C "$ROOT" queue \
            --thread "$THREAD_ID" --message "$message" >> "$LOG_FILE" 2>&1; then
            log "queued Codex message on attempt $attempt"
            return 0
        fi
        log "queue attempt $attempt failed; retrying in 60 seconds"
        sleep 60
    done
    log "ERROR: unable to queue Codex message after 5 attempts"
    return 1
}

sleep_until() {
    local target_epoch="$1"
    while :; do
        local now remaining
        now="$(date +%s)"
        remaining=$((target_epoch - now))
        (( remaining <= 0 )) && return 0
        # Short sleeps make the timer robust to clock adjustments and keep the
        # process responsive to a normal TERM signal.
        sleep "$(( remaining > 60 ? 60 : remaining ))"
    done
}

start_epoch="$(date +%s)"
first_epoch=$((start_epoch + 3600))
second_epoch=$((first_epoch + 21600))
cat > "$STATE_FILE" <<EOF
{
  "status": "scheduled",
  "thread_id": "$THREAD_ID",
  "started_at_utc": "$(date -u -d "@$start_epoch" '+%Y-%m-%dT%H:%M:%SZ')",
  "first_prompt_at_utc": "$(date -u -d "@$first_epoch" '+%Y-%m-%dT%H:%M:%SZ')",
  "second_prompt_at_utc": "$(date -u -d "@$second_epoch" '+%Y-%m-%dT%H:%M:%SZ')",
  "first_delay_seconds": 3600,
  "second_delay_after_first_seconds": 21600,
  "log": "$LOG_FILE"
}
EOF

log "schedule started; first prompt at $(date -u -d "@$first_epoch" '+%Y-%m-%dT%H:%M:%SZ'), second prompt at $(date -u -d "@$second_epoch" '+%Y-%m-%dT%H:%M:%SZ')"
sleep_until "$first_epoch"

queue_message '用前四张卡（GPU 0–3）挂上 clean50 的无一致性 loss 训练：优先使用现有 configs/consistency/robotwin_clean50_baseline.yaml，沿用当前 Clean50 一 epoch 和总 step 协议（max_steps=2970），只保留原本的 video FM + action FM，关闭 IDM/FDM consistency loss。先检查当前 rollout 是否仍占用 GPU；不要破坏正在进行的有效评测，若它仍在运行就根据实际结束时间安排训练并记录。确认实际训练配置、输出目录、起始 checkpoint、GPU 和预计完成时间。'

sleep_until "$second_epoch"
queue_message '检查刚才启动的 clean50 无一致性 loss 训练的实际剩余时间和当前 step。如果已经完成，确认 best checkpoint，然后立即用前四张卡（GPU 0–3）开启完整 clean50 rollout，沿用现有四卡评测协议。如果还没完成，根据日志中的实际 step 速度估算剩余时间，立刻埋一个后台计时脚本，在预计训练完成后自动再次唤起本对话检查并开启 rollout；不要凭固定时长猜测。'

python - "$STATE_FILE" <<'PY'
import json, sys
from datetime import datetime, timezone
path = sys.argv[1]
data = json.loads(open(path).read())
data["status"] = "messages_queued"
data["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
open(path, "w").write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
PY
log "schedule finished"
