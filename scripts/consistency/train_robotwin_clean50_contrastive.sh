#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-/workspace/zxf/env/miniconda3/envs/fastwam_robotwin/bin/python}"
NPROC="${NPROC:-8}"
STAGE="${1:-train}"
if [[ $# -gt 0 ]]; then shift; fi
cd "${ROOT}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "${PYTHON}" -m torch.distributed.run --standalone --nproc_per_node="${NPROC}" \
  scripts/consistency/contrastive.py "${STAGE}" "$@"
