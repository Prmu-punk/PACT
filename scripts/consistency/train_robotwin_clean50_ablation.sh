#!/usr/bin/env bash
# Launch one of the two matched, four-GPU Clean50 consistency experiments.
set -euo pipefail

TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRAIN_ENV=/workspace/zxf/env/miniconda3/envs/fastwam_robotwin
case "${1:-}" in
  1)
    export CUDA_VISIBLE_DEVICES=0,1,2,3
    TRAIN_CONFIG=robotwin_clean50_alternating_fdm1_idm3
    ;;
  2)
    export CUDA_VISIBLE_DEVICES=4,5,6,7
    TRAIN_CONFIG=robotwin_clean50_alternating_projected
    ;;
  *)
    printf 'Usage: %s {1|2}\n' "$0" >&2
    exit 2
    ;;
esac

cd "$TASK_ROOT"
export PATH="$TRAIN_ENV/bin:$PATH"
export CUDA_HOME="$TRAIN_ENV"
export PYTHONPATH="$TASK_ROOT"
export OPENWAM_TRAIN_EAGER=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1 NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_COMPILE_THREADS=1 WANDB_MODE=disabled

printf '[%s] START %s GPUs=%s world_size=4 batch_per_gpu=42 epochs=1\n' \
  "$(date -u '+%F %T UTC')" "$TRAIN_CONFIG" "$CUDA_VISIBLE_DEVICES"
exec "$TRAIN_ENV/bin/python" -m torch.distributed.run --standalone --nproc_per_node=4 \
  scripts/train.py --config-path "$TASK_ROOT/configs/consistency" \
  --config-name "$TRAIN_CONFIG" project.wandb.project=null
