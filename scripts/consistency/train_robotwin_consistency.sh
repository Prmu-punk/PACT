#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV=/workspace/zxf/env/miniconda3/envs/fastwam_robotwin
cd "$ROOT"
export PATH="$ENV/bin:$PATH" CUDA_HOME="$ENV" PYTHONPATH="$ROOT"
export CUDA_VISIBLE_DEVICES=2,3,4,5,6,7
export OPENWAM_TRAIN_EAGER=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1 NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1
exec "$ENV/bin/python" -m torch.distributed.run --standalone --nproc_per_node=6 \
  scripts/train.py --config-path "$ROOT/configs/consistency" --config-name robotwin_clean50 "$@"
