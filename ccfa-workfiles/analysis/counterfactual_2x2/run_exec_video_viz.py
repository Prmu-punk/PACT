#!/usr/bin/env python3
"""Scan 600 real Mix16 rollouts with 2x2 counterfactual attribution S(v^, a*) vs S(v*, a^),
pick the Top 12 largest-gap 'Video Worse / Action Better' and Top 12 largest-gap 'Action Worse / Video Better'
cases, execute each model's generated action a^ in RoboTwin from the exact expert state (task, ep_idx, t_start),
and build an HTML visualization comparing:
  - Left:  Model Generated Video v^ (GIF + t=0,4,8 keyframes)
  - Right: Model Generated Action a^ Real Executed Video in RoboTwin (GIF + t=0,4,8 keyframes)
  - Optional collapsible expert video v* + action curves + 2x2 scores.
"""

from __future__ import annotations

import base64
import glob
import importlib
import io
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

PROJECT_ROOT = Path("/workspace/ly/OpenWAM")
ROBOTWIN_DIR = Path("/workspace/ly/robotwin_eval")
OUT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "third_party"))
sys.path.insert(0, str(PROJECT_ROOT / "ccfa-workfiles/analysis/perturbation_sensitivity"))

from openwam.dataloader.robotwin import RoboTwinDataset
from benchmarks.utils import action_conversion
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
BUF_DIR = "/tmp/wam_rl_offline_runs/lift_split_norbm_mix16_2026-12-01_10-29-11/buf_0"


def pil_list_to_vae_tensor(frames: list[Image.Image]) -> torch.Tensor:
    arr = np.stack([np.asarray(im, dtype=np.float32) for im in frames], axis=0)
    arr = arr / 127.5 - 1.0
    return torch.from_numpy(arr).permute(3, 0, 1, 2).contiguous()


def vae_tensor_to_pil_list(video: torch.Tensor) -> list[Image.Image]:
    v = ((video.float().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    v = v.permute(1, 2, 3, 0).numpy()
    return [Image.fromarray(v[t]) for t in range(v.shape[0])]


def compose_multiview_384x320(obs: dict) -> Image.Image:
    o = obs["observation"]
    head = Image.fromarray(o["head_camera"]["rgb"]).resize((320, 256), Image.BILINEAR)
    left = Image.fromarray(o["left_camera"]["rgb"]).resize((160, 128), Image.BILINEAR)
    right = Image.fromarray(o["right_camera"]["rgb"]).resize((160, 128), Image.BILINEAR)
    canvas = Image.new("RGB", (320, 384))
    canvas.paste(head, (0, 0))
    canvas.paste(left, (0, 256))
    canvas.paste(right, (160, 256))
    return canvas


def frames_to_gif_b64(frames: list[Image.Image], size=(240, 288), duration_ms: int = 220) -> str:
    rs = [im.resize(size, Image.BILINEAR) for im in frames]
    buf = io.BytesIO()
    rs[0].save(buf, format="GIF", save_all=True, append_images=rs[1:], duration=duration_ms, loop=0)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def frames_to_strip_b64(frames: list[Image.Image], indices=(0, 4, 8), size=(160, 192)) -> str:
    sel = [frames[min(i, len(frames) - 1)].resize(size, Image.BILINEAR) for i in indices]
    w, h = sel[0].size
    pad = 4
    canvas = Image.new("RGB", (w * len(sel) + pad * (len(sel) - 1), h), (24, 24, 28))
    for i, im in enumerate(sel):
        canvas.paste(im, (i * (w + pad), 0))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def plot_action_comparison_b64(a_exp: np.ndarray, a_mod: np.ndarray) -> str:
    t = np.arange(a_exp.shape[0])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.4), dpi=95)
    fig.patch.set_facecolor("#161922")
    colors = ["#4cc9f0", "#f72585", "#80ed99"]
    labels = ["x", "y", "z"]
    for ax, title, idxs in [
        (axes[0], "Left EEF XYZ", [0, 1, 2]),
        (axes[1], "Right EEF XYZ", [10, 11, 12]),
    ]:
        ax.set_facecolor("#1e2230")
        for c, lb, d in zip(colors, labels, idxs):
            ax.plot(t, a_exp[:, d], color=c, lw=1.8, label=f"exp {lb}")
            ax.plot(t, a_mod[:, d], color=c, lw=1.5, ls="--", alpha=0.85, label=f"mod {lb}")
        ax.set_title(title, color="#e6edf3", fontsize=9)
        ax.tick_params(colors="#9aa5b1", labelsize=7.5)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=6, ncol=2, facecolor="#161922", edgecolor="#333", labelcolor="#e6edf3")
    ax = axes[2]
    ax.set_facecolor("#1e2230")
    ax.plot(t, a_exp[:, 9], color="#ffd166", lw=1.8, label="exp L-grip")
    ax.plot(t, a_mod[:, 9], color="#ffd166", lw=1.5, ls="--", label="mod L-grip")
    ax.plot(t, a_exp[:, 19], color="#a8dadc", lw=1.8, label="exp R-grip")
    ax.plot(t, a_mod[:, 19], color="#a8dadc", lw=1.5, ls="--", label="mod R-grip")
    ax.set_title("Grippers (Solid=Exp, Dash=Mod)", color="#e6edf3", fontsize=9)
    ax.tick_params(colors="#9aa5b1", labelsize=7.5)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=6, ncol=2, facecolor="#161922", edgecolor="#333", labelcolor="#e6edf3")
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def execute_action_in_robotwin(
    task: str,
    real_ep: int,
    t_start: int,
    a20_denorm: np.ndarray,
) -> list[Image.Image] | None:
    """Instantiate RoboTwin demo_randomized with exact episode seed (is_test=False, matching data collection),
    replay expert qpos[0:t_start], then step the 32-step model EEF action and return 9 multiview frames.
    """
    orig_cwd = os.getcwd()
    try:
        os.chdir(ROBOTWIN_DIR)
        if str(ROBOTWIN_DIR) not in sys.path:
            sys.path.insert(0, str(ROBOTWIN_DIR))
            sys.path.insert(0, str(ROBOTWIN_DIR / "policy"))
            sys.path.insert(0, str(ROBOTWIN_DIR / "description/utils"))

        from envs import CONFIGS_PATH

        seed_file = DATASET_DIR / task / "aloha-agilex_randomized_50" / "seed.txt"
        seeds = [int(x) for x in seed_file.read_text().split()]
        seed = seeds[real_ep]

        h5_path = DATASET_DIR / task / "aloha-agilex_randomized_50" / "data" / f"episode{real_ep}.hdf5"
        with h5py.File(h5_path, "r") as f:
            qpos_all = np.asarray(f["joint_action/vector"][:], dtype=np.float32)

        with open(ROBOTWIN_DIR / "task_config/demo_randomized.yml", "r", encoding="utf-8") as f:
            args = yaml.load(f.read(), Loader=yaml.FullLoader)
        args["task_name"] = task
        args["task_config"] = "demo_randomized"
        args["ckpt_setting"] = "demo_randomized"
        args["eval_mode"] = False
        args["render_freq"] = 0
        args["eval_video_log"] = False

        with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), "r", encoding="utf-8") as f:
            emb_types = yaml.load(f.read(), Loader=yaml.FullLoader)
        with open(os.path.join(CONFIGS_PATH, "_camera_config.yml"), "r", encoding="utf-8") as f:
            cam_cfg = yaml.load(f.read(), Loader=yaml.FullLoader)

        head_cam = args["camera"]["head_camera_type"]
        args["head_camera_h"] = cam_cfg[head_cam]["h"]
        args["head_camera_w"] = cam_cfg[head_cam]["w"]

        emb_type = args.get("embodiment")
        robot_file = emb_types[emb_type[0]]["file_path"]
        args["left_robot_file"] = robot_file
        args["right_robot_file"] = robot_file
        args["dual_arm_embodied"] = True
        with open(os.path.join(robot_file, "config.yml"), "r", encoding="utf-8") as f:
            emb_cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
        args["left_embodiment_config"] = emb_cfg
        args["right_embodiment_config"] = emb_cfg

        envs_module = importlib.import_module(f"envs.{task}")
        env = getattr(envs_module, task)()
        env.setup_demo(now_ep_num=real_ep, seed=seed, is_test=False, **args)
        env.check_success = lambda: False

        # Replay expert joint actions up to t_start
        replay_end = min(t_start, len(qpos_all))
        for t in range(replay_end):
            env.take_action(qpos_all[t], action_type="qpos")

        frames: list[Image.Image] = [compose_multiview_384x320(env.get_obs())]
        for s in range(32):
            a16 = action_conversion.eef20d_to_ee16d(a20_denorm[s])
            env.take_action(a16, action_type="ee")
            if (s + 1) % 4 == 0:
                frames.append(compose_multiview_384x320(env.get_obs()))

        env.close_env()
        return frames
    except Exception as e:
        print(f"  [WARN] RoboTwin replay failed for {task} episode{real_ep} t={t_start}: {e}", flush=True)
        traceback.print_exc()
        return None
    finally:
        os.chdir(orig_cwd)


def main() -> None:
    t0 = time.monotonic()
    device = torch.device("cuda:0")  # script runs with CUDA_VISIBLE_DEVICES=6

    with torch.inference_mode():
        teacher, _, _ = load_teacher(TEACHER_CKPT, device=device, freeze=True)
        teacher.eval()
        tdtype = next(teacher.parameters()).dtype

        vae = WanVideoVAE38()
        raw_sd = torch.load(VAE_CKPT, map_location="cpu")
        vae.load_state_dict(WanVideoVAEStateDictConverter(raw_sd), strict=True)
        vae = vae.to(device=device, dtype=torch.bfloat16).eval()
        del raw_sd

        all_files = sorted(glob.glob(f"{BUF_DIR}/*.pt"))
        rng = np.random.default_rng(2026)
        pick_idx = sorted(rng.choice(len(all_files), size=min(120, len(all_files)), replace=False))

        datasets: dict[str, RoboTwinDataset] = {}
        eef_idx = list(EEF20_FROM_UNIFIED80)
        records = []

        print(f"Scanning {len(pick_idx)} Mix16 groups (~{len(pick_idx)*5} rollouts)...", flush=True)
        for idx_i, fi in enumerate(pick_idx, 1):
            g = torch.load(all_files[fi], map_location="cpu", weights_only=False)
            task = str(g["task"])
            ep_idx = int(g["ep_idx"])
            t_start = int(g["t_start"])
            if task not in datasets:
                data_root = DATASET_DIR / task / "aloha-agilex_randomized_50" / "data"
                if not data_root.exists():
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
            sample = ds._build_sample(ep_idx, t_start)
            exp_frames = sample["video"]
            exp_a = sample["action"][:32, eef_idx].float()

            exp_v_t = pil_list_to_vae_tensor(exp_frames).to(dtype=torch.bfloat16)
            exp_v_lat = vae.encode([exp_v_t], device=device)[0].float().cpu()

            mod_vs = g["video_latents"].float()[:, :, :3]
            mod_as_80 = g["action_latents"].float()[:, :32, :]
            mod_as = mod_as_80[:, :, eef_idx]
            K = mod_vs.shape[0]

            v_star_b = exp_v_lat.unsqueeze(0).expand(K, -1, -1, -1, -1)
            a_star_b = exp_a.unsqueeze(0).expand(K, -1, -1)

            s_star = float(score_batch(teacher, exp_v_lat.unsqueeze(0), exp_a.unsqueeze(0), tdtype, device)["comb_lift"][0])
            s_vh_astar = score_batch(teacher, mod_vs, a_star_b, tdtype, device)["comb_lift"]
            s_vstar_ah = score_batch(teacher, v_star_b, mod_as, tdtype, device)["comb_lift"]
            s_vh_ah = score_batch(teacher, mod_vs, mod_as, tdtype, device)["comb_lift"]

            for k in range(K):
                sva = float(s_vh_astar[k])
                sav = float(s_vstar_ah[k])
                shh = float(s_vh_ah[k])
                diff = sva - sav  # >0 => Action worse / Video better; <0 => Video worse / Action better
                records.append(
                    {
                        "task": task,
                        "ep_idx": ep_idx,
                        "t_start": t_start,
                        "cand_idx": k,
                        "s_star": s_star,
                        "s_vh_astar": sva,
                        "s_vstar_ah": sav,
                        "s_vh_ah": shh,
                        "diff": diff,
                        "a_l2": float(torch.sqrt(((mod_as[k] - exp_a) ** 2).mean()).item()),
                        "v_l2": float(torch.sqrt(((mod_vs[k, :, 1:] - exp_v_lat[:, 1:]) ** 2).mean()).item()),
                        "exp_frames": exp_frames,
                        "exp_a": exp_a.numpy(),
                        "mod_v_lat": mod_vs[k],
                        "mod_a": mod_as[k].numpy(),
                        "mod_a_80": mod_as_80[k].numpy(),
                    }
                )
            if idx_i % 30 == 0:
                print(f"  scanned {idx_i}/{len(pick_idx)} groups ({len(records)} rollouts) in {time.monotonic()-t0:.1f}s", flush=True)

        # Select Top 12 largest-gap cases per side (distinct (task, ep_idx, t_start))
        def select_top(subset, key_fn, n=12):
            seen = set()
            out = []
            for item in sorted(subset, key=key_fn, reverse=True):
                gid = (item["task"], item["ep_idx"], item["t_start"])
                if gid in seen:
                    continue
                seen.add(gid)
                out.append(item)
                if len(out) >= n:
                    break
            return out

        top_v_worse = select_top(
            [r for r in records if r["diff"] < -0.05],
            key_fn=lambda r: (r["s_vstar_ah"] - r["s_vh_astar"]),
            n=12,
        )
        top_a_worse = select_top(
            [r for r in records if r["diff"] > 0.05],
            key_fn=lambda r: (r["s_vh_astar"] - r["s_vstar_ah"]),
            n=12,
        )

        print(
            f"\nSelected {len(top_v_worse)} Video-Worse (max gap={abs(top_v_worse[0]['diff']):.3f}) and "
            f"{len(top_a_worse)} Action-Worse (max gap={abs(top_a_worse[0]['diff']):.3f}) cases.",
            flush=True,
        )

        # Decode model generated videos first while VAE is on GPU
        selected = [("vbad", top_v_worse), ("abad", top_a_worse)]
        for _, lst in selected:
            for item in lst:
                mod_lat = item["mod_v_lat"].to(device=device, dtype=torch.bfloat16)
                dec = vae.decode([mod_lat], device=device)[0]
                item["mod_frames"] = vae_tensor_to_pil_list(dec)

        del teacher, vae
        torch.cuda.empty_cache()

    # Execute generated actions in RoboTwin simulator (autograd enabled for Curobo planner!)
    torch.set_grad_enabled(True)
    for tag, lst in selected:
        for i, item in enumerate(lst, 1):
            ds = datasets[item["task"]]
            ep_file = str(ds._episode_files[item["ep_idx"]])
            m = re.search(r"episode(\d+)\.hdf5", ep_file)
            real_ep = int(m.group(1)) if m else item["ep_idx"]
            item["real_ep"] = real_ep
            a20_denorm = ds.denormalize_action(item["mod_a_80"]).astype(np.float32)
            print(
                f"  [Sim {tag} {i}/{len(lst)}] {item['task']} episode{real_ep} (idx={item['ep_idx']}) t={item['t_start']} "
                f"S(v^,a*)={item['s_vh_astar']:.3f} vs S(v*,a^)={item['s_vstar_ah']:.3f} (gap={item['diff']:+.3f})",
                flush=True,
            )
            exec_frames = execute_action_in_robotwin(item["task"], real_ep, item["t_start"], a20_denorm)
            item["exec_frames"] = exec_frames
            if exec_frames is not None:
                mae0 = float(
                    np.abs(
                        np.asarray(exec_frames[0], dtype=np.float32)
                        - np.asarray(item["exp_frames"][0], dtype=np.float32)
                    ).mean()
                )
                print(f"    -> frame-0 layout RGB MAE={mae0:.2f}/255", flush=True)

    def render_card(item: dict, idx: int, badge_text: str, badge_cls: str) -> str:
        mod_gif = frames_to_gif_b64(item["mod_frames"])
        mod_strip = frames_to_strip_b64(item["mod_frames"])
        exp_gif = frames_to_gif_b64(item["exp_frames"])
        exp_strip = frames_to_strip_b64(item["exp_frames"])
        act_png = plot_action_comparison_b64(item["exp_a"], item["mod_a"])

        if item.get("exec_frames") is not None:
            exec_gif = frames_to_gif_b64(item["exec_frames"])
            exec_strip = frames_to_strip_b64(item["exec_frames"])
            exec_html = f"""
              <div class="sub">模型动作 â 仿真器真实执行视频 (GIF)</div>
              <img class="gif" src="data:image/gif;base64,{exec_gif}" />
              <div class="sub">真实执行关键帧 (t=0, 4, 8)</div>
              <img class="strip" src="data:image/jpeg;base64,{exec_strip}" />
            """
        else:
            exec_html = '<div class="sub" style="color:#ff7b72">仿真回放失败</div>'

        return f"""
        <div class="card">
          <div class="card-head">
            <div>
              <span class="badge {badge_cls}">#{idx} {badge_text}</span>
              <b>{item['task']}</b> &nbsp;|&nbsp; ep={item['ep_idx']}, t={item['t_start']}, cand={item['cand_idx']}
            </div>
            <div class="metrics">
              <span class="gap">差值 |Δ|={abs(item['diff']):.3f}</span>
              <span class="hi-v">S(v̂,a*)={item['s_vh_astar']:.3f}</span>
              <span class="hi-a">S(v*,â)={item['s_vstar_ah']:.3f}</span>
              <span>S(v̂,â)={item['s_vh_ah']:.3f}</span>
              <span>S(v*,a*)={item['s_star']:.3f}</span>
              <span>Act L2={item['a_l2']:.3f}</span>
              <span>VidLat L2={item['v_l2']:.3f}</span>
            </div>
          </div>
          <div class="vid-row">
            <div class="vid-col">
              <div class="sub">模型生成视频 v̂ (GIF)</div>
              <img class="gif" src="data:image/gif;base64,{mod_gif}" />
              <div class="sub">生成视频关键帧 (t=0, 4, 8)</div>
              <img class="strip" src="data:image/jpeg;base64,{mod_strip}" />
            </div>
            <div class="vid-col">
              {exec_html}
            </div>
          </div>
          <details style="margin-top:8px;">
            <summary style="cursor:pointer;color:#8b949e;font-size:12.5px;">展开参考：专家视频 v* + 动作曲线对比</summary>
            <div style="display:grid;grid-template-columns:280px 1fr;gap:12px;margin-top:8px;align-items:center;">
              <div class="vid-col">
                <div class="sub">专家视频 v* (GIF)</div>
                <img class="gif" src="data:image/gif;base64,{exp_gif}" />
              </div>
              <div class="vid-col">
                <img class="strip" style="max-width:480px" src="data:image/jpeg;base64,{exp_strip}" />
                <img class="act-plot" style="margin-top:6px;" src="data:image/png;base64,{act_png}" />
              </div>
            </div>
          </details>
        </div>
        """

    cards_v = "\n".join(render_card(x, i, "判为：视频差 / 动作好", "b-vbad") for i, x in enumerate(top_v_worse, 1))
    cards_a = "\n".join(render_card(x, i, "判为：动作差 / 视频好", "b-abad") for i, x in enumerate(top_a_worse, 1))

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>生成视频 vs 动作真实执行视频（按 2×2 分差从大到小排序）</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0e1117; color: #e6edf3; margin: 0; padding: 18px 26px; }}
  h1 {{ color: #f0f6fc; font-size: 22px; margin-bottom: 6px; }}
  .tabs {{ display: flex; gap: 10px; margin: 14px 0; position: sticky; top: 0; background: #0e1117; padding: 10px 0; z-index: 10; border-bottom: 1px solid #30363d; }}
  .tab-btn {{ background: #21262d; color: #c9d1d9; border: 1px solid #30363d; padding: 8px 18px; border-radius: 6px; cursor: pointer; font-size: 14px; font-weight: 600; }}
  .tab-btn.active {{ background: #1f6feb; color: #fff; border-color: #1f6feb; }}
  .section {{ display: none; }}
  .section.active {{ display: block; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px; margin-bottom: 18px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; border-bottom: 1px solid #21262d; padding-bottom: 8px; }}
  .metrics {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 12.5px; font-family: ui-monospace, SFMono-Regular, monospace; color: #c9d1d9; }}
  .gap {{ color: #ffd166; font-weight: 700; }}
  .hi-v {{ color: #7ee787; font-weight: 700; }}
  .hi-a {{ color: #ff7b72; font-weight: 700; }}
  .badge {{ padding: 3px 8px; border-radius: 4px; font-size: 12px; font-weight: 700; margin-right: 8px; }}
  .b-vbad {{ background: #3b1d2e; color: #ff7b72; border: 1px solid #f85149; }}
  .b-abad {{ background: #173624; color: #7ee787; border: 1px solid #3fb950; }}
  .vid-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; align-items: start; }}
  .vid-col {{ background: #0d1117; padding: 10px; border-radius: 6px; text-align: center; }}
  .sub {{ font-size: 12.5px; color: #c9d1d9; margin: 4px 0 6px; font-weight: 600; }}
  img.gif {{ width: 250px; height: auto; border-radius: 4px; border: 1px solid #30363d; }}
  img.strip {{ width: 100%; max-width: 500px; height: auto; border-radius: 4px; border: 1px solid #30363d; }}
  img.act-plot {{ width: 100%; max-width: 900px; height: auto; border-radius: 4px; border: 1px solid #30363d; }}
</style>
</head>
<body>
<h1>模型生成视频 v̂ vs 动作真实执行视频（从 600 条真实 Mix16 rollout 中按分差最大挑选）</h1>
<p style="color:#8b949e;font-size:13.5px;">
  左列 = 模型自己生成的视频 v̂；右列 = 把模型生成的 32 步动作 â 放进 RoboTwin 仿真器从同一专家状态真实执行出来的视频。
  按 |S(v̂, a*) − S(v*, â)| 从大到小排序，每类 Top 12 条。
</p>

<div class="tabs">
  <button class="tab-btn active" onclick="showTab('vbad', this)">判为：视频差 / 动作好 (Top {len(top_v_worse)})</button>
  <button class="tab-btn" onclick="showTab('abad', this)">判为：动作差 / 视频好 (Top {len(top_a_worse)})</button>
</div>

<div id="tab-vbad" class="section active">
  {cards_v}
</div>
<div id="tab-abad" class="section">
  {cards_a}
</div>

<script>
function showTab(id, btn) {{
  document.querySelectorAll('.section').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
}}
</script>
</body>
</html>
"""
    out_html = OUT_DIR / "viz_2x2_attribution.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"\nUpdated {out_html} ({out_html.stat().st_size/1024/1024:.2f} MB) in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
