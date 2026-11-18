#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-/workspace/zxf/env/miniconda3/envs/fastwam_robotwin/bin/python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
NPROC="${NPROC:-4}"
CUDA_HOME="${CUDA_HOME:-$(cd "$(dirname "${PYTHON}")/.." && pwd)}"

cd "${ROOT}"
export CUDA_VISIBLE_DEVICES
export CUDA_HOME
export PATH="${CUDA_HOME}/bin:${PATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec "${PYTHON}" -m torch.distributed.run --standalone --nproc_per_node="${NPROC}" \
  scripts/train.py \
  --config-path "${ROOT}/configs/consistency" \
  --config-name robotwin_clean50_contrastive_wam \
  "$@"
