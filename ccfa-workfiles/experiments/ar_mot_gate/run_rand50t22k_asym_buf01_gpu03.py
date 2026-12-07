#!/usr/bin/env python3
"""GPUs 0-3 Experiment: New Symmetric 4-Term Teacher (contrastive_sym4_4gpu) + Method 1 x 2 on buf_0 + buf_1 (5,978 groups, Zero Robometer, Ungated).

Direct single-variable upgrade over Old-Teacher Method 1 x 2 on buf_0 + buf_1 (127/160 = 79.37%, Hard8 52/80 = 65.00%):
  - ONLY difference: rescore buf_0 + buf_1 with the new symmetric 4-term contrastive teacher
    (f_video + f_action + i_video + i_action) instead of the old 3-term teacher.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT_ROOT = Path("/workspace/ly/OpenWAM")
PROG_ROOT = PROJECT_ROOT / "ccfa-workfiles/experiments/progress_bon_hard8"
NFT_ROOT = PROJECT_ROOT / "ccfa-workfiles/experiments/wam_rl_nft"
OFFLINE_DIR = PROJECT_ROOT / "ccfa-workfiles/experiments/offline_expert_rl"
AIDC_DIR = PROJECT_ROOT / "ccfa-workfiles/experiments/aidc_critic"
THIS_DIR = Path(__file__).resolve().parent

RAND50_CKPT_DIR = PROJECT_ROOT / "ccfa-workfiles/experiments/randomized50_sft/ckpt_1ep/2026-11-22_16-05-50"
SYM4_TEACHER_CKPT = PROJECT_ROOT / "outputs/consistency/robotwin_clean50/../robotwin_randomized50/contrastive_full22k_4gpu/checkpoint_best.pt"
SRC_ROOT = Path("/tmp/wam_rl_offline_runs/cf2x2_armot_norbm_mix16_2026-12-02_16-27-33")
DST_ROOT = Path("/tmp/wam_rl_offline_runs/rand50t22k_asym_loss_gate_buf01_norbm_mix16")
SRC_BUF0, SRC_BUF1 = SRC_ROOT / "buf_0", SRC_ROOT / "buf_1"
DST_BUF0, DST_BUF1 = DST_ROOT / "buf_0", DST_ROOT / "buf_1"
MIX16_TASKS_FILE = OFFLINE_DIR / "tasks_mix16.txt"
TORCHRUN = "/workspace/zxf/env/miniconda3/envs/fastwam_robotwin/bin/torchrun"

for p in (PROJECT_ROOT, PROG_ROOT, OFFLINE_DIR, AIDC_DIR, THIS_DIR):
    sys.path.insert(0, str(p))

from fast_episode_eval import run_episode_queue_eval
from launch_hard8_3way import (
    FASTWAM_PYTHON,
    REF_DEPLOY_YAML,
    REF_POLICY_CONFIG,
    ROBOTWIN_PATH,
    TEACHER_CKPT,
    wait_for_wam,
)
from run_ablation_fdm_vs_idm_4gpu import SFT_BASELINE, _kill_procs


def rescore_with_sym4(gpus: list[int], run_dir: Path) -> dict:
    t0 = time.monotonic()
    rescore_dir = run_dir / "rescore_logs"
    rescore_dir.mkdir(parents=True, exist_ok=True)
    DST_BUF0.mkdir(parents=True, exist_ok=True)
    DST_BUF1.mkdir(parents=True, exist_ok=True)

    procs, fps = [], []
    for rank, gpu in enumerate(gpus):
        env = os.environ.copy()
        env.update({
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "PYTHONPATH": "/workspace/ly",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        })
        cmd = [
            FASTWAM_PYTHON, "-u", str(THIS_DIR / "rescore_cf2x2_worker.py"),
            "--src-dirs", str(SRC_BUF0), str(SRC_BUF1),
            "--dst-dirs", str(DST_BUF0), str(DST_BUF1),
            "--worker-rank", str(rank),
            "--num-workers", str(len(gpus)),
            "--teacher-ckpt", str(SYM4_TEACHER_CKPT),
            "--stats-out", str(rescore_dir / f"stats_w{rank}.json"),
        ]
        fp = (rescore_dir / f"worker_{rank}_gpu{gpu}.log").open("w", encoding="utf-8")
        fps.append(fp)
        procs.append(subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env, stdout=fp, stderr=subprocess.STDOUT))

    rcs = [pr.wait() for pr in procs]
    for fp in fps:
        fp.close()
    if any(rc != 0 for rc in rcs):
        raise RuntimeError(f"Sym4 rescore workers failed: rcs={rcs}")

    # Pass 2: compute global sigma_delta, z_s, and write Method 1 x 2 gates in-place
    diffs, shh_c_list = [], []
    sva_all, sav_all, shh_all = [], [], []
    files = []
    counts = {}
    for d in (DST_BUF0, DST_BUF1):
        fs = sorted(d.glob("*.pt"))
        counts[d.name] = len(fs)
        for f in fs:
            g = torch.load(f, map_location="cpu", weights_only=False)
            s_va = g["cf_s_va"].float()
            s_av = g["cf_s_av"].float()
            s_hh = g["cf_s_hh"].float()
            diffs.append(s_av - s_va)
            shh_c_list.append(s_hh - s_hh.mean())
            sva_all.append(s_va)
            sav_all.append(s_av)
            shh_all.append(s_hh)
            files.append(f)

    sigma_delta = max(float(torch.cat(diffs).std(unbiased=False).item()), 1e-4)
    z_s = max(2.0 * float(torch.cat(shh_c_list).std(unbiased=False).item()), 1e-4)

    pa_means = []
    for f in files:
        g = torch.load(f, map_location="cpu", weights_only=False)
        s_va = g["cf_s_va"].float()
        s_av = g["cf_s_av"].float()
        s_hh = g["cf_s_hh"].float()
        p_a = torch.sigmoid((s_av - s_va) / sigma_delta)
        p_v = 1.0 - p_a
        w_cons = (0.5 + 0.5 * ((s_hh - s_hh.mean()) / z_s).clamp(-1.0, 1.0)).float()
        g["w_video"] = w_cons
        g["w_action"] = w_cons
        g["loss_gate_v"] = (2.0 * p_a).float()
        g["loss_gate_a"] = (2.0 * p_v).float()
        g["route_target_a_wins"] = p_a.float()
        torch.save(g, f)
        pa_means.append(float(p_a.mean().item()))

    return {
        "teacher_ckpt": str(SYM4_TEACHER_CKPT),
        "counts": counts,
        "n_files": len(files),
        "sigma_delta": round(sigma_delta, 5),
        "z_s_cons": round(z_s, 5),
        "mean_s_va": round(float(torch.cat(sva_all).mean().item()), 4),
        "mean_s_av": round(float(torch.cat(sav_all).mean().item()), 4),
        "mean_s_hh": round(float(torch.cat(shh_all).mean().item()), 4),
        "mean_pa": round(sum(pa_means) / max(1, len(pa_means)), 4),
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", type=str, default="0,1,2,3")
    p.add_argument("--master-port", type=int, default=29897)
    p.add_argument("--base-port", type=int, default=8960)
    args = p.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    gpu_str = ",".join(str(g) for g in gpus)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = THIS_DIR / f"rand50t22k_asym_loss_gate_buf01_norbm_mix16_{ts}"
    ckpt_rl_dir = run_dir / "ckpt_rl"
    eval_dir = run_dir / "eval_n1"
    bin_dir = run_dir / "bin"
    for d in (ckpt_rl_dir, eval_dir / "logs", bin_dir):
        d.mkdir(parents=True, exist_ok=True)
    ff = bin_dir / "ffmpeg"
    ff.write_text("#!/bin/sh\ncat >/dev/null\n", encoding="utf-8")
    ff.chmod(0o755)
    print(f"[rand50t22k-asym-buf01] run_dir={run_dir} gpus={gpu_str}", flush=True)

    buf_info = rescore_with_sym4(gpus, run_dir)
    print(f"[rand50t22k-asym-buf01] Stage 0 sym4 rescore + normalize ready: {buf_info}", flush=True)

    # Stage 1: 4-GPU DDP Method 1 x 2 on sym4-rescored buf_0 + buf_1 (374 steps)
    t1 = time.monotonic()
    tr_env = os.environ.copy()
    tr_env.update({
        "CUDA_VISIBLE_DEVICES": gpu_str, "PYTHONPATH": "/workspace/ly",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1",
    })
    s1_cmd = [
        TORCHRUN, f"--nproc_per_node={len(gpus)}", f"--master_port={args.master_port}",
        str(NFT_ROOT / "train_joint_video_action_nft.py"),
        "--init-ckpt-dir", str(RAND50_CKPT_DIR),
        "--ckpt-name", "checkpoint_best.safetensors",
        "--buffer-dirs", str(DST_BUF0), str(DST_BUF1),
        "--out-ckpt-dir", str(ckpt_rl_dir),
        "--score-mode", "prog_top_k_lift",
        "--decoupled-va-weights",
        "--asymmetric-loss-gate",
        "--steps", "374",
        "--lr-action", "1.5e-5",
        "--lr-video", "4e-5",
        "--min-lr-ratio", "1.0",
        "--beta-action", "0.5",
        "--beta-video", "0.5",
        "--lambda-anchor-action", "0.05",
        "--lambda-anchor-video", "0.25",
        "--video-loss-weight", "0.005",
        "--lora-rank", "16",
        "--lora-alpha", "16.0",
        "--grad-accum", "4",
        "--log-every", "25",
    ]
    with (run_dir / "train_rand50t22k_asym_buf01.log").open("w", encoding="utf-8") as fp:
        rc1 = subprocess.call(s1_cmd, cwd=str(PROJECT_ROOT), env=tr_env, stdout=fp, stderr=subprocess.STDOUT)
    s1_min = (time.monotonic() - t1) / 60.0
    print(f"[rand50t22k-asym-buf01] Stage 1 train done rc={rc1} in {s1_min:.2f}m", flush=True)
    if rc1 != 0:
        raise RuntimeError(f"Sym4 asym buf01 train failed rc={rc1}")

    # Stage 2: Full Mix16 160-ep N=1 eval
    t2 = time.monotonic()
    ev_workers = [(g, args.base_port + i) for i, g in enumerate(gpus)]
    ev_procs, ev_fps = [], []
    tasks = [l.strip() for l in MIX16_TASKS_FILE.read_text().splitlines() if l.strip()]
    try:
        for gpu, port in ev_workers:
            env = os.environ.copy()
            env.update({
                "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": "/workspace/ly",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1",
            })
            cmd = [
                FASTWAM_PYTHON, "-u", str(NFT_ROOT / "nft_collector_server.py"),
                "--eval-only-n1",
                "--teacher-ckpt", str(TEACHER_CKPT),
                "--config", str(REF_DEPLOY_YAML),
                "--ckpt-dir", str(RAND50_CKPT_DIR),
                "--ckpt-name", "checkpoint_best.safetensors",
                "--action-delta-ckpt", str(ckpt_rl_dir / "action_delta.safetensors"),
                "--video-lora-ckpt", str(ckpt_rl_dir / "video_lora.safetensors"),
                "--compile-enabled", "false",
                "--device", "cuda:0", "--host", "127.0.0.1", "--port", str(port),
                "--denoise-steps", "10", "--inference-mode", "sync", "--inference-horizon", "32",
            ]
            fp = (eval_dir / f"wam_gpu{gpu}.log").open("w", encoding="utf-8")
            ev_fps.append(fp)
            ev_procs.append(subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env, stdout=fp, stderr=subprocess.STDOUT))

        wait_for_wam(ev_workers, ev_procs, timeout_s=600.0)
        mgr_env = os.environ.copy()
        mgr_env.update({
            "PATH": f"{bin_dir}:{mgr_env.get('PATH', '')}",
            "PYTHONPATH": "/workspace/ly",
            "ROBOTWIN_PATH": str(ROBOTWIN_PATH),
            "ROBOTWIN_PYTHON": FASTWAM_PYTHON,
            "POLICY_CONFIG_PATH": str(REF_POLICY_CONFIG),
            "ROBOTWIN_SKIP_VERSION_CHECK": "1",
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
        })
        rc2, counts = run_episode_queue_eval(
            tasks=tasks,
            workers=ev_workers,
            log_root=eval_dir / "logs",
            run_name="rand50t22k_asym_loss_gate_buf01_norbm_mix16_eval",
            base_env=mgr_env,
            mode="demo_randomized",
            slots_per_worker=3,
            timeout_s=3600.0,
        )
    finally:
        _kill_procs(ev_procs, ev_fps)
    s2_min = (time.monotonic() - t2) / 60.0

    hard8_set = set(SFT_BASELINE.keys())
    per_task = []
    tot_s = tot_e = h8_s = h8_e = e8_s = e8_e = 0
    for t in tasks:
        s, e = counts.get(t, (0, 0))
        tot_s += s; tot_e += e
        if t in hard8_set:
            h8_s += s; h8_e += e; grp = "hard8"
        else:
            e8_s += s; e8_e += e; grp = "easy8"
        per_task.append({"task": t, "group": grp, "n1": f"{s}/{e}"})

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "formula": "L = (2*p_a)*L_NFT_v(w_cons) + (2*p_v)*L_NFT_a(w_cons) [rand50_full22k teacher, buf_0 + buf_1 = 5,978 groups]",
        "buf_info": buf_info,
        "timing_min": {
            "rescore_sym4": buf_info["elapsed_min"],
            "train_sym4_asym_buf01": round(s1_min, 2),
            "eval_160": round(s2_min, 2),
        },
        "eval_rc": rc2,
        "total": {"successes": tot_s, "episodes": tot_e, "rate": round(tot_s / max(1, tot_e), 4)},
        "hard8": {"successes": h8_s, "episodes": h8_e, "rate": round(h8_s / max(1, h8_e), 4)},
        "easy8": {"successes": e8_s, "episodes": e8_e, "rate": round(e8_s / max(1, e8_e), 4)},
        "per_task": per_task,
    }
    (run_dir / "summary_rand50t22k_asym_buf01_mix16.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
