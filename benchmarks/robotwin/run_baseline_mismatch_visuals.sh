#!/usr/bin/env bash
set -u
PYTHON_BIN=/workspace/zxf/env/miniconda3/envs/fastwam_robotwin/bin/python
OPENWAM=/workspace/ly/OpenWAM
ROBOTWIN=/workspace/ly/robotwin_eval_runtime_novideo
CKPT=/workspace/ly/OpenWAM/outputs/consistency/robotwin_clean50/baseline/2026-11-04_08-21-35
ROOT=/workspace/ly/OpenWAM/outputs/eval/visualizations/robotwin_randomized_mismatch
GENERATED="$ROOT/baseline_generated"
HELPER="$OPENWAM/benchmarks/robotwin/make_randomized_mismatch_video.py"
mkdir -p "$GENERATED"
run_one() {
  local task=$1 seed=$2 gpu=$3 port=$4
  local label="baseline_mismatch_${task}"
  local server_log="$ROOT/${task}.baseline.server.log"
  local eval_log="$ROOT/${task}.baseline.eval.log"
  local record_dir="$GENERATED/$task"
  rm -rf "$record_dir"
  CUDA_VISIBLE_DEVICES=$gpu PYTHONUNBUFFERED=1 "$PYTHON_BIN" "$OPENWAM/scripts/deploy.py" \
    --ckpt-dir "$CKPT" --ckpt-name checkpoint_best.safetensors --device cuda:0 --port "$port" \
    --record-video-dir "$record_dir" >"$server_log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 180); do
    grep -q 'WebSocket server started' "$server_log" && break
    kill -0 "$pid" 2>/dev/null || { cat "$server_log"; return 1; }
    sleep 2
  done
  grep -q 'WebSocket server started' "$server_log" || { echo "server timeout: $task"; return 1; }
  ROBOTWIN_PATH="$ROBOTWIN" ROBOTWIN_PYTHON="$PYTHON_BIN" ROBOTWIN_TEST_NUM=1 ROBOTWIN_START_SEED="$seed" \
    CUDA_VISIBLE_DEVICES=$gpu bash "$OPENWAM/benchmarks/robotwin/single_eval.sh" "$task" demo_randomized "$label" "$gpu" "$port" 127.0.0.1 \
    >"$eval_log" 2>&1 || true
  "$PYTHON_BIN" "$HELPER" --task "$task" --seed "$seed" --eval-log "$eval_log" \
    --generated-root "$GENERATED" --rollout-root "$ROBOTWIN/eval_result" --rollout-label "$label" \
    --output-root "$ROOT/baseline" || true
  local out="$ROOT/baseline/${task}_seed${seed}/side_by_side.mp4"
  [ -f "$out" ] && mv -f "$out" "${out%/side_by_side.mp4}/baseline_side_by_side.mp4"
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}
run_one beat_block_hammer 100011 0 8870 &
run_one click_alarmclock 100007 2 8871 &
run_one dump_bin_bigbin 100020 4 8872 &
wait
echo BASELINE_MISMATCH_VISUALS_DONE
