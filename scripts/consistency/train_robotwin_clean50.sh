#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-/workspace/zxf/env/miniconda3/envs/fastwam_robotwin/bin/python}"
DATASET_DIR="${DATASET_DIR:-${ROOT}/assets/benchmark_data/robotwin2.0/dataset}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/consistency/robotwin_clean50/teacher}"
STATS="${ROOT}/assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Sim-RoboTwin-Clean2Random/normalization_stats.npy"

"${PYTHON}" - "${DATASET_DIR}" <<'PY'
import sys
from pathlib import Path
roots = sorted(Path(sys.argv[1]).glob('*/aloha-agilex_clean_50/data'))
assert len(roots) == 50, f'Expected 50 clean50 tasks, found {len(roots)}'
for root in roots:
    episodes = {p.name for p in root.glob('episode*.hdf5')}
    assert episodes == {f'episode{i}.hdf5' for i in range(50)}, f'Incomplete clean50 data: {root}'
print('Verified clean50: 50 tasks, 2500 episodes', flush=True)
PY

cd "${ROOT}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3,4,5,6,7}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "${PYTHON}" -m torch.distributed.run --standalone --nproc_per_node=6 \
  scripts/consistency/train.py \
  --dataset-type robotwin \
  --dataset-dir "${DATASET_DIR}" \
  --normalization-stats-path "${STATS}" \
  --output-dir "${OUTPUT_DIR}" \
  --model both \
  --feature-backend dinov3 \
  --feature-model-path "${ROOT}/assets/visual_encoder_ckpt/dinov3-vitb16-pretrain-lvd1689m" \
  --batch-size 64 --workers 8 \
  --epochs 1 --learning-rate 1e-4 --weight-decay 1e-2 \
  --val-ratio 0.05 --test-ratio 0.05 --seed 42 \
  --log-every 10 --save-every 500 \
  "$@"
