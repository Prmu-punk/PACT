#!/usr/bin/env bash
set -u

# Keep this watcher independent from the training shell.  It observes the
# torchrun workers and queues a follow-up into the active Codex thread when a
# run that was previously alive disappears.

ROOT_DIR="/workspace/ly/OpenWAM"
THREAD_ID="01a14070-ae59-7123-bd17-d5f9cfc6d292"
EVENT_DIR="$ROOT_DIR/outputs/openwam_single_libero"
EVENT_LOG="$EVENT_DIR/watchdog.log"
POLL_SECONDS=5
ABSENT_POLLS=2

mkdir -p "$EVENT_DIR"
cd "$ROOT_DIR"

log_event() {
    printf '[%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" >> "$EVENT_LOG"
}

find_latest_log() {
    find "$EVENT_DIR" "$ROOT_DIR/outputs" -type f -name 'train.log' -printf '%T@ %p\n' 2>/dev/null \
        | sort -nr | awk 'NR==1 {sub(/^[^ ]+ /, ""); print}'
}

queue_inspection() {
    local reason_file="$1"
    local prompt
    prompt="训练守护通知：检测到当前 OpenWAM 训练进程已经停止。事件详情已写入 ${reason_file}。请立即检查该文件、对应 train.log、tmux train、torchrun 退出原因及 GPU 状态；确认原因后从最新有效 checkpoint 恢复训练，保持 8 卡 batch_size=64，并使用 dataset_num_workers=2（除非检查结果明确证明可以提高）。"
    if codex queue --thread "$THREAD_ID" --message "$prompt" >> "$EVENT_LOG" 2>&1; then
        log_event "queued inspection prompt for Codex thread $THREAD_ID"
    else
        log_event "failed to queue inspection prompt; inspect $reason_file manually"
    fi
}

was_running=0
absent_count=0
log_event "watcher started; polling every ${POLL_SECONDS}s"

while :; do
    # The bracket in [t]rain prevents pgrep from matching this watcher itself.
    pids="$(pgrep -f 'scripts/[t]rain.py.*model=single_system_libero.*dataloader=libero_single_system' || true)"
    if [[ -n "$pids" ]]; then
        if [[ "$was_running" -eq 0 ]]; then
            log_event "training detected; pids=$(tr '\n' ' ' <<<"$pids")"
        fi
        was_running=1
        absent_count=0
    elif [[ "$was_running" -eq 1 ]]; then
        absent_count=$((absent_count + 1))
        if [[ "$absent_count" -ge "$ABSENT_POLLS" ]]; then
            timestamp="$(date -u '+%Y%m%dT%H%M%SZ')"
            reason_file="$EVENT_DIR/stop-${timestamp}.txt"
            latest_log="$(find_latest_log)"
            {
                echo "detected_at=$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
                echo "remaining_train_pids=$(pgrep -f 'scripts/[t]rain.py.*model=single_system_libero.*dataloader=libero_single_system' || true)"
                echo "latest_train_log=${latest_log}"
                echo
                echo '--- latest training log ---'
                if [[ -n "$latest_log" && -f "$latest_log" ]]; then
                    tail -120 "$latest_log"
                else
                    echo 'no train.log found'
                fi
                echo
                echo '--- tmux train ---'
                tmux capture-pane -pt train:0 -S -120 2>&1 || true
                echo
                echo '--- gpu state ---'
                nvidia-smi 2>&1 || true
            } > "$reason_file"
            log_event "training stopped; details=$reason_file"
            queue_inspection "$reason_file"
            was_running=0
            absent_count=0
        fi
    fi
    sleep "$POLL_SECONDS"
done
