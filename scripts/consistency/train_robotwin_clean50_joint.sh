#!/usr/bin/env bash
set -euo pipefail

TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-/workspace/zxf/env/miniconda3/envs/fastwam_robotwin/bin/python}"
OUTPUT_DIR="${OUTPUT_DIR:-${TASK_ROOT}/outputs/consistency/robotwin_clean50/teacher_joint/$(date -u +%Y-%m-%d_%H-%M-%S)}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
IFS=',' read -r -a TRAIN_GPUS <<< "$CUDA_VISIBLE_DEVICES"
if [ "${#TRAIN_GPUS[@]}" -ne 4 ]; then
  printf 'This launch uses four GPUs with effective batch 384; got %s\n' "$CUDA_VISIBLE_DEVICES" >&2
  exit 1
fi
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$TASK_ROOT"

# Match the original teacher's 6 x 64 = 384 windows/update and 1,300-step epoch.
# Microbatch backward keeps the joint IDM -> FDM graph within GPU memory.
exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=4 \
  scripts/consistency/train.py \
  --dataset-type robotwin \
  --dataset-dir "$TASK_ROOT/assets/benchmark_data/robotwin2.0/dataset" \
  --normalization-stats-path "$TASK_ROOT/assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Sim-RoboTwin-Clean2Random/normalization_stats.npy" \
  --output-dir "$OUTPUT_DIR" \
  --model both --feature-backend dinov3 \
  --feature-model-path "$TASK_ROOT/assets/visual_encoder_ckpt/dinov3-vitb16-pretrain-lvd1689m" \
  --batch-size 96 --teacher-micro-batch-size 16 --workers 8 \
  --epochs 1 --max-steps 1300 --learning-rate 1e-4 --weight-decay 1e-2 \
  --lambda-idm 1 --lambda-fdm 1 \
  --val-ratio 0.05 --test-ratio 0.05 --seed 42 \
  --log-every 10 --save-every 500 \
  "$@"
