#!/usr/bin/env bash
set -euo pipefail

TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRAIN_ENV=/workspace/zxf/env/miniconda3/envs/fastwam_robotwin
TRAIN_CONFIG="${TRAIN_CONFIG:-robotwin_clean50_hard8_fdm_only}"
cd "$TASK_ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
IFS=, read -r -a TRAIN_GPUS <<< "$CUDA_VISIBLE_DEVICES"
if [[ ${#TRAIN_GPUS[@]} -ne 4 ]]; then
  printf 'Hard8 training requires four GPUs; got %s\n' "$CUDA_VISIBLE_DEVICES" >&2
  exit 2
fi
export PATH="$TRAIN_ENV/bin:$PATH"
export CUDA_HOME="$TRAIN_ENV"
export PYTHONPATH="$TASK_ROOT"
export OPENWAM_TRAIN_EAGER=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1 NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_COMPILE_THREADS=1 WANDB_MODE=disabled

printf '[%s] START %s GPUs=%s batch_per_gpu=42 epochs=1\n' \
  "$(date -u '+%F %T UTC')" "$TRAIN_CONFIG" "$CUDA_VISIBLE_DEVICES"
exec "$TRAIN_ENV/bin/python" -m torch.distributed.run --standalone --nproc_per_node=4 \
  scripts/train.py --config-path "$TASK_ROOT/configs/consistency" \
  --config-name "$TRAIN_CONFIG" "$@"
