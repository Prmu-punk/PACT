#!/usr/bin/env bash
set -u

GPU="${GPU:-3}"
PORT="${PORT:-8860}"
PYTHON_BIN="/workspace/zxf/env/miniconda3/envs/fastwam_robotwin/bin/python"
OPENWAM="/workspace/ly/OpenWAM"
ROBOTWIN="/workspace/ly/robotwin_eval_runtime_novideo"
CKPT="/workspace/ly/OpenWAM/outputs/consistency/robotwin_clean50/sg/2026-11-03_08-25-28"
ROOT="/workspace/ly/OpenWAM/outputs/eval/visualizations/robotwin_randomized_mismatch"
GENERATED="${ROOT}/generated"
ROLLOUT_ROOT="${ROBOTWIN}/eval_result"
HELPER="${OPENWAM}/benchmarks/robotwin/make_randomized_mismatch_video.py"

mkdir -p "${GENERATED}" "${ROOT}"

run_one() {
    local task="$1" seed="$2"
    local label="consistency_mismatch_${task}"
    local server_log="${ROOT}/${task}.server.log"
    local eval_log="${ROOT}/${task}.eval.log"
    local record_dir="${GENERATED}/${task}"
    local server_pid

    rm -rf "${record_dir}"
    CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 \
        "${PYTHON_BIN}" "${OPENWAM}/scripts/deploy.py" \
        --ckpt-dir "${CKPT}" --ckpt-name checkpoint_best.safetensors \
        --device cuda:0 --port "${PORT}" --record-video-dir "${record_dir}" \
        >"${server_log}" 2>&1 &
    server_pid=$!
    trap 'kill "${server_pid}" 2>/dev/null || true; wait "${server_pid}" 2>/dev/null || true' RETURN

    for _ in $(seq 1 180); do
        if grep -q "WebSocket server started" "${server_log}"; then
            break
        fi
        if ! kill -0 "${server_pid}" 2>/dev/null; then
            cat "${server_log}"
            return 1
        fi
        sleep 2
    done
    if ! grep -q "WebSocket server started" "${server_log}"; then
        echo "Timed out waiting for ${task} server" >&2
        return 1
    fi

    ROBOTWIN_PATH="${ROBOTWIN}" ROBOTWIN_PYTHON="${PYTHON_BIN}" \
        ROBOTWIN_TEST_NUM=1 ROBOTWIN_START_SEED="${seed}" CUDA_VISIBLE_DEVICES="${GPU}" \
        bash "${OPENWAM}/benchmarks/robotwin/single_eval.sh" \
        "${task}" demo_randomized "${label}" "${GPU}" "${PORT}" 127.0.0.1 \
        >"${eval_log}" 2>&1 || true

    "${PYTHON_BIN}" "${HELPER}" \
        --task "${task}" --seed "${seed}" --eval-log "${eval_log}" \
        --generated-root "${GENERATED}" --rollout-root "${ROLLOUT_ROOT}" \
        --rollout-label "${label}" --output-root "${ROOT}"

    kill "${server_pid}" 2>/dev/null || true
    wait "${server_pid}" 2>/dev/null || true
    trap - RETURN
}

run_one beat_block_hammer 100011 &
GPU=5 PORT=8861 run_one click_alarmclock 100007 &
GPU=7 PORT=8862 run_one dump_bin_bigbin 100020 &
wait
echo "RANDOMIZED_MISMATCH_VISUALS_DONE root=${ROOT}"
