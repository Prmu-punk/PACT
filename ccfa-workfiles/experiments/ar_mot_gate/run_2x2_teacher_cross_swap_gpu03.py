#!/usr/bin/env python3
"""GPUs 0-3 2x2 Teacher Cross-Swap on buf_0 + buf_1 (5,978 groups, 0-Robometer).

Isolates whether the 127/160 (old clean50 teacher) vs 120/160 (new rand50_22k teacher) gap
comes from w_cons (w_action/w_video) or from p_a (loss_gate_v/loss_gate_a):
  - Arm A (old_w_new_p): old w_cons + new p_a
  - Arm B (new_w_old_p): new w_cons + old p_a
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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
OLD_ROOT = Path("/tmp/wam_rl_offline_runs/asym_loss_gate_buf01_norbm_mix16")
NEW_ROOT = Path("/tmp/wam_rl_offline_runs/rand50t22k_asym_loss_gate_buf01_norbm_mix16")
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


def build_cross_buffer(arm: str, dst_root: Path) -> dict:
    t0 = time.monotonic()
    w_root = OLD_ROOT if arm == "old_w_new_p" else NEW_ROOT
    p_root = NEW_ROOT if arm == "old_w_new_p" else OLD_ROOT
    n_files = 0
    for sub in ("buf_0", "buf_1"):
        dst_sub = dst_root / sub
        dst_sub.mkdir(parents=True, exist_ok=True)
        for wf in sorted((w_root / sub).glob("*.pt")):
            pf = p_root / sub / wf.name
            gw = torch.load(wf, map_location="cpu", weights_only=False)
            gp = torch.load(pf, map_location="cpu", weights_only=False)
            gw["loss_gate_v"] = gp["loss_gate_v"].float()
            gw["loss_gate_a"] = gp["loss_gate_a"].float()
            gw["route_target_a_wins"] = gp["route_target_a_wins"].float()
            torch.save(gw, dst_sub / wf.name)
            n_files += 1
    return {
        "arm": arm,
        "w_source": w_root.name,
        "p_source": p_root.name,
        "n_files": n_files,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }


def run_arm(arm: str, gpus: list[int], master_port: int, base_port: int) -> dict:
    gpu_str = ",".join(str(g) for g in gpus)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = THIS_DIR / f"xswap_{arm}_buf01_norbm_mix16_{ts}"
    dst_root = Path(f"/tmp/wam_rl_offline_runs/xswap_{arm}_buf01_norbm_mix16")
    ckpt_rl_dir = run_dir / "ckpt_rl"
    eval_dir = run_dir / "eval_n1"
    bin_dir = run_dir / "bin"
    for d in (ckpt_rl_dir, eval_dir / "logs", bin_dir):
        d.mkdir(parents=True, exist_ok=True)
    ff = bin_dir / "ffmpeg"
    ff.write_text("#!/bin/sh\ncat >/dev/null\n", encoding="utf-8")
    ff.chmod(0o755)
    print(f"[xswap-{arm}] run_dir={run_dir} gpus={gpu_str}", flush=True)

    buf_info = build_cross_buffer(arm, dst_root)
    print(f"[xswap-{arm}] Stage 0 buffers ready: {buf_info}", flush=True)

    # Stage 1: 4-GPU DDP training (374 steps)
    t1 = time.monotonic()
    tr_env = os.environ.copy()
    tr_env.update({
        "CUDA_VISIBLE_DEVICES": gpu_str, "PYTHONPATH": "/workspace/ly",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1",
    })
    s1_cmd = [
        TORCHRUN, f"--nproc_per_node={len(gpus)}", f"--master_port={master_port}",
        str(NFT_ROOT / "train_joint_video_action_nft.py"),
        "--init-ckpt-dir", str(RAND50_CKPT_DIR),
        "--ckpt-name", "checkpoint_best.safetensors",
        "--buffer-dirs", str(dst_root / "buf_0"), str(dst_root / "buf_1"),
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
    with (run_dir / f"train_xswap_{arm}.log").open("w", encoding="utf-8") as fp:
        rc1 = subprocess.call(s1_cmd, cwd=str(PROJECT_ROOT), env=tr_env, stdout=fp, stderr=subprocess.STDOUT)
    s1_min = (time.monotonic() - t1) / 60.0
    print(f"[xswap-{arm}] Stage 1 train done rc={rc1} in {s1_min:.2f}m", flush=True)
    if rc1 != 0:
        raise RuntimeError(f"xswap {arm} train failed rc={rc1}")

    # Clean temporary merged buffer immediately after training finishes
    shutil.rmtree(dst_root, ignore_errors=True)

    # Stage 2: Full Mix16 160-ep N=1 eval
    t2 = time.monotonic()
    ev_workers = [(g, base_port + i) for i, g in enumerate(gpus)]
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
            run_name=f"xswap_{arm}_buf01_norbm_mix16_eval",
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

    # Clean safetensors if <= current 127/160 SOTA
    if tot_s <= 127:
        for sf in ckpt_rl_dir.glob("*.safetensors"):
            sf.unlink(missing_ok=True)
        ckpt_kept = False
    else:
        ckpt_kept = True

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "arm": arm,
        "run_dir": str(run_dir),
        "buf_info": buf_info,
        "ckpt_kept": ckpt_kept,
        "timing_min": {"train": round(s1_min, 2), "eval_160": round(s2_min, 2)},
        "eval_rc": rc2,
        "total": {"successes": tot_s, "episodes": tot_e, "rate": round(tot_s / max(1, tot_e), 4)},
        "hard8": {"successes": h8_s, "episodes": h8_e, "rate": round(h8_s / max(1, h8_e), 4)},
        "easy8": {"successes": e8_s, "episodes": e8_e, "rate": round(e8_s / max(1, e8_e), 4)},
        "per_task": per_task,
    }
    (run_dir / f"summary_xswap_{arm}_buf01_mix16.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", type=str, default="0,1,2,3")
    p.add_argument("--master-port", type=int, default=29895)
    p.add_argument("--base-port", type=int, default=8970)
    args = p.parse_args()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]

    res_a = run_arm("old_w_new_p", gpus, args.master_port, args.base_port)
    res_b = run_arm("new_w_old_p", gpus, args.master_port + 1, args.base_port + 10)
    print("\n=== 2x2 CROSS-SWAP COMPLETE ===", flush=True)
    print(f"old_w_new_p: {res_a['total']['successes']}/160 (Hard8 {res_a['hard8']['successes']}/80, Easy8 {res_a['easy8']['successes']}/80)", flush=True)
    print(f"new_w_old_p: {res_b['total']['successes']}/160 (Hard8 {res_b['hard8']['successes']}/80, Easy8 {res_b['easy8']['successes']}/80)", flush=True)


if __name__ == "__main__":
    main()
