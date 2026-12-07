#!/usr/bin/env python3
"""Fresh clean-policy randomized expert-state candidates -> unchanged asymmetric NFT -> eval.

One round only. No existing candidate buffer and no imagined/policy-state buf1.
The existing buf0 launcher retains the 374-step training recipe and Mix16 evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path('/workspace/ly/OpenWAM')
HERE = Path(__file__).resolve().parent
OFFLINE = ROOT / 'ccfa-workfiles/experiments/offline_expert_rl'
PROG = ROOT / 'ccfa-workfiles/experiments/progress_bon_hard8'
sys.path.insert(0, str(PROG))
from launch_hard8_3way import FASTWAM_PYTHON, REF_DEPLOY_YAML, TEACHER_CKPT, BASELINE_CKPT_DIR

NORM = ROOT / 'assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Sim-RoboTwin-Clean2Random/normalization_stats.npy'


def parallel_stage(commands, log_dir, gpus):
    log_dir.mkdir(parents=True, exist_ok=True)
    procs, files = [], []
    try:
        for rank, (cmd, gpu) in enumerate(zip(commands, gpus)):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH='/workspace/ly',
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
            fp = (log_dir / f'worker_{rank}.log').open('x', encoding='utf-8')
            files.append(fp)
            procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fp, stderr=subprocess.STDOUT))
        while any(p.poll() is None for p in procs):
            failed = [(i, p.returncode) for i, p in enumerate(procs) if p.poll() not in (None, 0)]
            if failed:
                raise RuntimeError(f'{log_dir.name} failed: {failed}; see {log_dir}')
            time.sleep(5)
        if any(p.returncode != 0 for p in procs):
            raise RuntimeError(f'{log_dir.name} failed: {[p.returncode for p in procs]}')
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        for fp in files:
            fp.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', default='0,1,2,3')
    parser.add_argument('--init-ckpt-dir', default=str(BASELINE_CKPT_DIR))
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--master-port', type=int, default=29916)
    parser.add_argument('--base-port', type=int, default=9010)
    args = parser.parse_args()
    gpus = [int(s) for s in args.gpus.split(',')]
    if len(gpus) != 4 or len(set(gpus)) != 4:
        raise ValueError('Preserve the existing 4-GPU training recipe.')
    run = Path(args.run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.init_ckpt_dir).resolve()
    tasks_file = OFFLINE / 'tasks_mix16.txt'
    tasks = tasks_file.read_text(encoding='utf-8').split()
    dataset = Path('/tmp/robotwin_randomized_50')
    for path in [ckpt / 'checkpoint_best.safetensors', ckpt / 'config.yaml', NORM, TEACHER_CKPT, REF_DEPLOY_YAML]:
        if not path.is_file():
            raise FileNotFoundError(path)
    for task in tasks:
        if not list((dataset / task / 'aloha-agilex_randomized_50/data').glob('*.hdf5')):
            raise FileNotFoundError(f'No randomized HDF5: {task}')
    if (run / 'manifest.json').exists():
        raise FileExistsError(f'Refusing to reuse run: {run}')
    raw, scored, weighted = (run / name for name in ('fresh_buf0', 'scored_buf0', 'weighted_buf0'))
    commands = []
    for rank in range(len(gpus)):
        commands.append([FASTWAM_PYTHON, '-u', str(OFFLINE / 'offline_expert_worker.py'),
                         '--config', str(REF_DEPLOY_YAML), '--ckpt-dir', str(ckpt),
                         '--teacher-ckpt', str(TEACHER_CKPT), '--dataset-dir', str(dataset),
                         '--variant', 'randomized_50', '--norm-stats', str(NORM),
                         '--tasks-file', str(tasks_file), '--buffer-dir', str(raw),
                         '--worker-rank', str(rank), '--num-workers', str(len(gpus)),
                         '--groups-per-task', '200', '--num-candidates', '5',
                         '--seed', '142', '--skip-robometer'])
    rescore = [[FASTWAM_PYTHON, '-u', str(HERE / 'rescore_cf2x2_worker.py'),
                '--src-dirs', str(raw), '--dst-dirs', str(scored),
                '--teacher-ckpt', str(TEACHER_CKPT), '--worker-rank', str(rank),
                '--num-workers', str(len(gpus)), '--stats-out', str(run / f'rescore_stats_{rank}.json')]
               for rank in range(len(gpus))]
    train = [FASTWAM_PYTHON, '-u', str(HERE / 'run_asym_gate_loss_buf0_gpu47.py'),
             '--gpus', args.gpus, '--init-ckpt-dir', str(ckpt), '--source-buffer', str(scored),
             '--buffer-dir', str(weighted), '--run-dir', str(run),
             '--master-port', str(args.master_port), '--base-port', str(args.base_port)]
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), args=vars(args),
                    policy_checkpoint=str(ckpt / 'checkpoint_best.safetensors'),
                    checkpoint_size=(ckpt / 'checkpoint_best.safetensors').stat().st_size,
                    teacher_checkpoint=str(TEACHER_CKPT), state_source='randomized expert dataset',
                    buf1_used=False, reused_candidates=False, rounds=1,
                    expected_groups=len(tasks)*200, candidates_per_group=5, train_steps=374,
                    collection_commands=commands, rescore_commands=rescore, train_eval_command=train,
                    source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                        [Path(__file__), OFFLINE/'offline_expert_worker.py', HERE/'rescore_cf2x2_worker.py',
                         HERE/'run_asym_gate_loss_buf0_gpu47.py',
                         ROOT/'ccfa-workfiles/experiments/wam_rl_nft/train_joint_video_action_nft.py']})
    (run / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    status = {'stage': 'collect', 'started_at': manifest['created_at']}
    def save_status():
        (run / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
        print(json.dumps(status), flush=True)
    try:
        save_status()
        parallel_stage(commands, run / 'collect_logs', gpus)
        if len(list(raw.glob('*.pt'))) != manifest['expected_groups']:
            raise RuntimeError('Incomplete fresh collection')
        status['stage'] = 'rescore'
        save_status()
        parallel_stage(rescore, run / 'rescore_logs', gpus)
        if len(list(scored.glob('*.pt'))) != manifest['expected_groups']:
            raise RuntimeError('Incomplete rescore')
        status['stage'] = 'train_then_eval'
        save_status()
        subprocess.run(train, cwd=ROOT, check=True)
        status['stage'] = 'complete'
        save_status()
    except BaseException as exc:
        status.update(stage='failed', error=repr(exc))
        save_status()
        raise


if __name__ == '__main__':
    main()
