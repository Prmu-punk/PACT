#!/usr/bin/env python3
"""4-GPU parallel worker to rescore Mix16 H=2 buffer with 2x2 Counterfactual Swap Attribution (Zero Robometer).

For each group with K rollouts {(v^_k, a^_k)} and matched expert (v*, a*):
  - S_va = comb_lift(v^_k, a*)
  - S_av = comb_lift(v*, a^_k)
  - S_hh = comb_lift(v^_k, a^_k)
  - p_v = sigmoid((S_va - S_av) / tau),  p_a = 1 - p_v   (tau = 0.10)
  - Asymmetric pull reward (preserving self-consistent new paths via max(., S_hh)):
      r_v = max(p_v * S_va + p_a * max(S_av, 0) * S_hh, S_hh)
      r_a = max(p_a * S_av + p_v * max(S_va, 0) * S_hh, S_hh)
  - Saves route_target_a_wins = p_a, cf_rv = r_v, cf_ra = r_a into dst .pt files.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path("/workspace/ly/OpenWAM")
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "third_party"))
sys.path.insert(0, str(PROJECT_ROOT / "ccfa-workfiles/analysis/perturbation_sensitivity"))

from openwam.dataloader.robotwin import RoboTwinDataset
from openwam.model.consistency.contrastive.training import load_teacher
from openwam.model.consistency.contrastive_loss import EEF20_FROM_UNIFIED80
from openwam.model.video_backbone.wan.models.vae import WanVideoVAE38
from openwam.model.video_backbone.wan.shared.utils.state_dict_converters.wan_video_vae import (
    WanVideoVAEStateDictConverter,
)
from run_perturb_audit import TEACHER_CKPT, score_batch

VAE_CKPT = PROJECT_ROOT / "assets/video_backbone_ckpt/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"
DATASET_DIR = Path("/tmp/robotwin_randomized_50")
NORM_STATS = (
    "/workspace/ly/OpenWAM/assets/openwam_ckpt/openwam_alpha/"
    "OpenWAM-Alpha-Sim-RoboTwin-Clean2Random/normalization_stats.npy"
)


def pil_list_to_vae_tensor(frames) -> torch.Tensor:
    arr = np.stack([np.asarray(im, dtype=np.float32) for im in frames], axis=0)
    arr = arr / 127.5 - 1.0
    return torch.from_numpy(arr).permute(3, 0, 1, 2).contiguous()


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src-dirs", nargs="+", required=True)
    p.add_argument("--dst-dirs", nargs="+", required=True)
    p.add_argument("--worker-rank", type=int, required=True)
    p.add_argument("--num-workers", type=int, required=True)
    p.add_argument("--tau", type=float, default=0.10)
    p.add_argument("--teacher-ckpt", type=str, default=str(TEACHER_CKPT))
    p.add_argument("--stats-out", type=str, required=True)
    args = p.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda:0")  # launched with CUDA_VISIBLE_DEVICES=<gpu>
    teacher, _, _ = load_teacher(args.teacher_ckpt, device=device, freeze=True)
    teacher.eval()
    tdtype = next(teacher.parameters()).dtype

    vae = WanVideoVAE38()
    raw_sd = torch.load(VAE_CKPT, map_location="cpu")
    vae.load_state_dict(WanVideoVAEStateDictConverter(raw_sd), strict=True)
    vae = vae.to(device=device, dtype=torch.bfloat16).eval()
    del raw_sd

    eef_idx = list(EEF20_FROM_UNIFIED80)
    datasets: dict[str, RoboTwinDataset] = {}

    items: list[tuple[Path, Path]] = []
    for sd, dd in zip(args.src_dirs, args.dst_dirs):
        Path(dd).mkdir(parents=True, exist_ok=True)
        for sf in sorted(Path(sd).glob("*.pt")):
            items.append((sf, Path(dd) / sf.name))

    my_items = [it for i, it in enumerate(items) if i % args.num_workers == args.worker_rank]
    print(f"[cf2x2-w{args.worker_rank}] Assigned {len(my_items)}/{len(items)} groups", flush=True)

    rv_c_list: list[np.ndarray] = []
    ra_c_list: list[np.ndarray] = []
    pa_means: list[float] = []
    skipped = 0

    for idx, (sf, df) in enumerate(my_items, 1):
        g = torch.load(sf, map_location="cpu", weights_only=False)
        task = str(g["task"])
        ep_idx = int(g["ep_idx"])
        t_start = int(g["t_start"])

        if task not in datasets:
            data_root = DATASET_DIR / task / "aloha-agilex_randomized_50" / "data"
            if not data_root.exists():
                skipped += 1
                continue
            datasets[task] = RoboTwinDataset(
                data_root=str(data_root),
                task_name=task,
                num_frames=33,
                video_stride=4,
                window_stride=1,
                split="train",
                height=384,
                width=320,
                multiview=True,
                camera_layout=["head_camera", "left_camera", "right_camera"],
                target_camera="head_camera",
                action_mode="eef",
                unify_action=True,
                unify_action_map=["0-9", "34-43"],
                normalize_mode="min-max",
                normalization_stats_path=NORM_STATS,
            )
        ds = datasets[task]
        ep_len = ds._episode_lengths[ep_idx]
        t_clamped = min(max(0, t_start), max(0, ep_len - 2))
        sample = ds._build_sample(ep_idx, t_clamped)
        exp_frames = sample["video"]
        exp_a = sample["action"][:32, eef_idx].float()

        exp_v_t = pil_list_to_vae_tensor(exp_frames).to(dtype=torch.bfloat16)
        exp_v_lat = vae.encode([exp_v_t], device=device)[0].float().cpu()  # (48, 3, 24, 20)

        mod_vs = g["video_latents"].float()[:, :, :3]
        mod_as = g["action_latents"].float()[:, :32, eef_idx]
        K = mod_vs.shape[0]

        v_star_b = exp_v_lat.unsqueeze(0).expand(K, -1, -1, -1, -1)
        a_star_b = exp_a.unsqueeze(0).expand(K, -1, -1)

        s_va = torch.from_numpy(score_batch(teacher, mod_vs, a_star_b, tdtype, device)["comb_lift"]).float()
        s_av = torch.from_numpy(score_batch(teacher, v_star_b, mod_as, tdtype, device)["comb_lift"]).float()
        s_hh = torch.from_numpy(score_batch(teacher, mod_vs, mod_as, tdtype, device)["comb_lift"]).float()

        p_v = torch.sigmoid((s_va - s_av) / max(args.tau, 1e-4))
        p_a = 1.0 - p_v

        r_v_raw = p_v * s_va + p_a * s_av.clamp_min(0.0) * s_hh
        r_a_raw = p_a * s_av + p_v * s_va.clamp_min(0.0) * s_hh
        r_v = torch.maximum(r_v_raw, s_hh)
        r_a = torch.maximum(r_a_raw, s_hh)

        g["cf_s_va"] = s_va
        g["cf_s_av"] = s_av
        g["cf_s_hh"] = s_hh
        g["cf_rv"] = r_v
        g["cf_ra"] = r_a
        g["route_target_a_wins"] = p_a.float()
        torch.save(g, df)

        rv_c_list.append((r_v - r_v.mean()).numpy())
        ra_c_list.append((r_a - r_a.mean()).numpy())
        pa_means.append(float(p_a.mean().item()))

        if idx % 200 == 0 or idx == len(my_items):
            print(
                f"[cf2x2-w{args.worker_rank}] {idx}/{len(my_items)} done ({time.monotonic()-t0:.1f}s) "
                f"mean_pa={np.mean(pa_means):.3f}",
                flush=True,
            )

    rv_cat = np.concatenate(rv_c_list) if rv_c_list else np.zeros(1)
    ra_cat = np.concatenate(ra_c_list) if ra_c_list else np.zeros(1)
    stats = {
        "worker_rank": args.worker_rank,
        "n_groups": len(rv_c_list),
        "skipped": skipped,
        "rv_sq_sum": float((rv_cat ** 2).sum()),
        "ra_sq_sum": float((ra_cat ** 2).sum()),
        "n_elems": int(len(rv_cat)),
        "mean_pa": float(np.mean(pa_means)) if pa_means else 0.5,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    Path(args.stats_out).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[cf2x2-w{args.worker_rank}] Finished in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
