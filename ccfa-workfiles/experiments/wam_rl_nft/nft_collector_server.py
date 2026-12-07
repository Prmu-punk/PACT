#!/usr/bin/env python3
"""On-policy N=5 candidate collector server for Iterative DiffusionNFT RL.

Runs prefix8 Robometer-4B Top-3 -> Action-Video Lift argmax, executes the
selected candidate in RoboTwin, and saves each on-policy decision group
(first_frame_latents, trimmed context, proprio, 5x video_latents, 5x action_latents,
5x p_end, 5x comb_lift, 5x comb_mw) as a compact .pt file (~1.1 MB) for training.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

PROJECT_ROOT = Path("/workspace/ly/OpenWAM")
PROG_ROOT = PROJECT_ROOT / "ccfa-workfiles/experiments/progress_bon_hard8"
NFT_ROOT = PROJECT_ROOT / "ccfa-workfiles/experiments/wam_rl_nft"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "third_party"))
sys.path.insert(0, str(PROG_ROOT))
sys.path.insert(0, str(NFT_ROOT))

from train_diffusion_nft import apply_action_delta
from omegaconf import OmegaConf
from openwam.deploy.denoise_schedule import make_schedule, normalize_denoise_config
from openwam.deploy.model_loader import load_from_checkpoint_dir
from openwam.deploy.server import (
    _apply_compile_enabled_override,
    _log_attention_backends,
    _normalize_compile_enabled_arg,
    merge_deploy_cfg,
)
from openwam.model.consistency.contrastive_loss import EEF20_FROM_UNIFIED80
from openwam.model.video_backbone.wan import conditioning as wan_conditioning
from progress_bon_server import (
    ProgressBoNInferenceEngine,
    SessionAwarePolicyServer,
    _repeat_batch,
)
from motion_weighted_scorer import score_candidates_motion_weighted

logger = logging.getLogger("nft_collector_server")


class NFTCollectorEngine(ProgressBoNInferenceEngine):
    """ProgressBoNInferenceEngine (prog_top_k_lift) that dumps compact .pt groups."""

    def __init__(self, *args, buffer_dir: Path, worker_tag: str = "gpu0", **kwargs):
        super().__init__(*args, **kwargs)
        self.buffer_dir = Path(buffer_dir)
        self.buffer_dir.mkdir(parents=True, exist_ok=True)
        self.worker_tag = worker_tag
        self._saved_count = 0

    @torch.inference_mode()
    def generate(self, conditions: dict) -> dict:
        t0 = time.monotonic()
        arch = self.architecture
        arch.eval()
        vb = arch.video_backbone
        device = arch.device
        dtype = arch.dtype
        inf_cfg = self.cfg.inference

        denoise_mode = conditions.get("denoise_mode", getattr(inf_cfg, "denoise_mode", "sync"))
        denoise_steps = int(conditions.get("denoise_steps", inf_cfg.denoise_steps))
        lead_modality = conditions.get("lead_modality", getattr(inf_cfg, "lead_modality", "video"))
        variance_shift_alpha = conditions.get("variance_shift_alpha", getattr(inf_cfg, "variance_shift_alpha", 1.0))
        linear_offset = conditions.get("linear_offset", getattr(inf_cfg, "linear_offset", 0.0))

        _ab = getattr(arch, "action_backbone", None)
        shift = conditions.get("shift", getattr(_ab, "shift_action", None) if _ab is not None else None)
        if shift is None:
            shift = 5.0
        shift_video = conditions.get("shift_video", getattr(vb, "shift_video", None))

        schedule = make_schedule(
            denoise_mode,
            video_scheduler=arch.video_scheduler,
            action_scheduler=arch.action_scheduler,
            num_steps=denoise_steps,
            shift=shift,
            shift_video=shift_video,
            lead=lead_modality,
            alpha=variance_shift_alpha,
            offset=linear_offset,
        )

        proprio = conditions.get("proprio")
        if proprio is None:
            observation = conditions.get("observation") or {}
            proprio = observation.get("state") if isinstance(observation, dict) else None
        if proprio is not None:
            proprio = arch.normalize_deploy_proprio(proprio)

        action_num_frames = int(conditions.get("num_frames", getattr(inf_cfg, "num_frames", 33)))
        video_num_frames = int(conditions.get("video_num_frames", getattr(inf_cfg, "video_num_frames", 9)))
        height = int(conditions.get("height", getattr(inf_cfg, "height", 384)))
        width = int(conditions.get("width", getattr(inf_cfg, "width", 320)))
        base_seed = int(conditions.get("seed", 42))
        tiled = bool(conditions.get("tiled", True))
        prompt = conditions.get("prompt", "")
        first_frame_image = conditions.get("first_frame_image", None)

        n = self.num_candidates
        # Use chunk-varying seed offset during collection so repeated states get fresh exploration
        seed_base = base_seed + (self._chunk_counter * 17)
        candidate_seeds = [seed_base + k * self.seed_stride for k in range(n)]

        inputs_shared = vb.preprocess_input_for_inference(
            prompt=prompt,
            vace_video=conditions.get("vace_video", None),
            first_frame_image=first_frame_image,
            num_frames=video_num_frames,
            height=height,
            width=width,
            seed=candidate_seeds[0],
            num_inference_steps=denoise_steps,
            shift=shift,
            tiled=tiled,
            vace_cache=self._vace_cache,
            prompt_embed_cache=self._prompt_embed_cache,
            cfg_scale=1.0,
            cfg_merge=False,
        )

        # Keep single-copy conditioning tensors for compact buffer storage
        ff_lat_1 = inputs_shared["first_frame_latents"][:1].detach().to(dtype=torch.bfloat16).cpu()
        seq_len_1 = int(inputs_shared["seq_lens"][0].item())
        ctx_1 = inputs_shared["context"][:1, :seq_len_1].detach().to(dtype=torch.bfloat16).cpu()
        if proprio is not None:
            p_flat = proprio.detach().to(dtype=torch.float32).cpu()
            proprio_1 = p_flat.unsqueeze(0) if p_flat.ndim == 1 else p_flat[:1]
        else:
            proprio_1 = None

        if n > 1:
            video_noises = [inputs_shared["latents"]]
            for s in candidate_seeds[1:]:
                video_noises.append(
                    wan_conditioning.build_deploy_noise(
                        height=inputs_shared["height"],
                        width=inputs_shared["width"],
                        num_frames=inputs_shared["num_frames"],
                        seed=s,
                        rand_device="cpu",
                        latent_spec=vb._latent_spec,
                        vae=vb.vae,
                        dtype=dtype,
                        device=device,
                    )
                )
            latents = torch.cat(video_noises, dim=0)
            inputs_shared["noise"] = latents
            inputs_shared["latents"] = latents
            for key in ("context", "seq_lens", "first_frame_latents", "clip_feature", "y"):
                if key in inputs_shared and torch.is_tensor(inputs_shared[key]):
                    inputs_shared[key] = _repeat_batch(inputs_shared[key], n)

        ref_latents = inputs_shared.get("first_frame_latents")
        if ref_latents is not None:
            latents = inputs_shared["latents"].clone()
            latents[:, :, : ref_latents.shape[2]] = ref_latents
            inputs_shared["latents"] = latents

        if arch.uses_proprioception:
            if proprio is None:
                raise ValueError("use_proprioception=True requires proprio")
            inputs_shared["proprio"] = _repeat_batch(proprio.to(device=device, dtype=dtype), n)

        action_noises = [
            torch.randn(
                1,
                action_num_frames - 1,
                arch.action_dim,
                device=device,
                dtype=dtype,
                generator=torch.Generator(device=device).manual_seed(s),
            )
            for s in candidate_seeds
        ]
        action_latents = torch.cat(action_noises, dim=0)

        inactive_action_noise = None
        inactive_action_dims = arch._resolve_inactive_action_dims(None, device)
        num_train_ts_v = float(arch.video_scheduler.num_train_timesteps)
        num_train_ts_a = float(arch.action_scheduler.num_train_timesteps)

        for i in range(len(schedule) - 1):
            t_v, t_a = schedule[i]
            t_v_next, t_a_next = schedule[i + 1]
            sigma_v = t_v / num_train_ts_v
            sigma_a = t_a / num_train_ts_a
            sigma_v_next = t_v_next / num_train_ts_v
            sigma_a_next = t_a_next / num_train_ts_a
            video_stepping = sigma_v != sigma_v_next
            action_stepping = sigma_a != sigma_a_next
            if not video_stepping and not action_stepping:
                continue

            v_timestep = torch.full((n,), t_v, dtype=dtype, device=device)
            a_timestep = torch.full((n,), t_a, dtype=dtype, device=device)
            torch.compiler.cudagraph_mark_step_begin()
            noise_pred, action_noise_pred = arch.forward(
                action_latents,
                a_timestep,
                **inputs_shared,
                timestep=v_timestep,
            )
            if video_stepping:
                new_latents = inputs_shared["latents"] + noise_pred * (sigma_v_next - sigma_v)
                if ref_latents is not None:
                    new_latents = new_latents.clone()
                    new_latents[:, :, : ref_latents.shape[2]] = ref_latents
                inputs_shared["latents"] = new_latents
            if action_stepping and action_noise_pred is not None:
                if inactive_action_dims is not None and inactive_action_noise is None:
                    sigma_a_f = float(sigma_a)
                    inactive_action_noise = action_latents[..., inactive_action_dims].detach().clone() / sigma_a_f
                action_latents = arch.action_scheduler.flow_step(
                    action_noise_pred, sigma_a, sigma_a_next, action_latents
                )
                if inactive_action_dims is not None:
                    action_latents[..., inactive_action_dims] = inactive_action_noise * float(sigma_a_next)

        mw_out = score_candidates_motion_weighted(self.teacher, inputs_shared["latents"], action_latents)
        lift_out = self._score_lift(inputs_shared["latents"], action_latents)

        cand_head_rgb = self._decode_candidates_head_rgb(inputs_shared["latents"])
        rbm_frames, chunk_start_idx = self._assemble_robometer_input(cand_head_rgb)
        assert self.rbm_client is not None
        rbm_out = self.rbm_client.score_batch(prompt, rbm_frames)

        if first_frame_image is not None:
            try:
                ff_img = first_frame_image[0] if isinstance(first_frame_image, (list, tuple)) else first_frame_image
                ff_np = np.asarray(ff_img, dtype=np.uint8)
                if ff_np.ndim == 3 and ff_np.shape[0] >= 256 and ff_np.shape[1] >= 320:
                    self._active_history.append(ff_np[:256, :320, :3].copy())
            except Exception:
                pass

        prog_vals, final_scores = self._combine_scores(rbm_out, mw_out, chunk_start_idx, lift_out=lift_out)
        best_idx = int(np.argmax(final_scores))

        # Save compact on-policy group .pt to buffer_dir
        group_path = self.buffer_dir / f"{self.worker_tag}_g{self._saved_count:06d}.pt"
        tmp_path = group_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "first_frame_latents": ff_lat_1,
                "context": ctx_1,
                "seq_len": seq_len_1,
                "proprio": proprio_1,
                "video_latents": inputs_shared["latents"].detach().to(dtype=torch.bfloat16).cpu(),
                "action_latents": action_latents.detach().to(dtype=torch.bfloat16).cpu(),
                "p_end": torch.tensor(prog_vals, dtype=torch.float32),
                "comb_lift": lift_out["comb_lift"].detach().float().cpu(),
                "comb_mw": mw_out["comb_mw"].detach().float().cpu(),
                "best_idx": best_idx,
                "prompt": prompt,
            },
            tmp_path,
        )
        tmp_path.rename(group_path)
        self._saved_count += 1
        self._chunk_counter += 1

        selected_actions = action_latents[best_idx].float().cpu().numpy()
        normalizer = getattr(arch, "normalizer", None)
        if normalizer is not None:
            selected_actions = normalizer.unnormalize(selected_actions)

        return {"video": None, "actions": selected_actions}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--ckpt-dir", type=str, required=True)
    p.add_argument("--ckpt-name", type=str, default="checkpoint_best.safetensors")
    p.add_argument("--action-delta-ckpt", type=str, default=None)
    p.add_argument("--video-lora-ckpt", type=str, default=None)
    p.add_argument("--decoupled-cross-kv-ckpt", type=str, default=None)
    p.add_argument("--bridge-expert-ckpt", type=str, default=None)
    p.add_argument("--eval-only-n1", action="store_true")
    p.add_argument("--teacher-ckpt", type=str, required=True)
    p.add_argument("--robometer-host", type=str, default="127.0.0.1")
    p.add_argument("--robometer-port", type=int, default=8910)
    p.add_argument("--buffer-dir", type=str, default=None)
    p.add_argument("--worker-tag", type=str, default="gpu0")
    p.add_argument("--num-candidates", type=int, default=5)
    p.add_argument("--prog-top-k", type=int, default=3)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--denoise-steps", type=int, default=10)
    p.add_argument("--inference-mode", choices=("sync", "async"), default="sync")
    p.add_argument("--inference-horizon", type=int, default=32)
    p.add_argument("--compile-enabled", type=_normalize_compile_enabled_arg, default="false")
    args = p.parse_args()

    _log_attention_backends(logger)
    deploy_cfg = OmegaConf.load(args.config)
    OmegaConf.update(deploy_cfg, "inference.denoise_steps", args.denoise_steps, merge=False)
    OmegaConf.update(deploy_cfg, "inference.inference_mode", args.inference_mode, merge=False)
    OmegaConf.update(deploy_cfg, "inference.inference_horizon", args.inference_horizon, merge=False)
    _apply_compile_enabled_override(deploy_cfg, args.compile_enabled)

    training_cfg, architecture = load_from_checkpoint_dir(
        args.ckpt_dir, device=args.device, ckpt_name=args.ckpt_name
    )
    apply_action_delta(architecture, args.action_delta_ckpt)
    if args.video_lora_ckpt:
        from train_joint_video_action_nft import apply_video_lora_merge

        apply_video_lora_merge(architecture, args.video_lora_ckpt)
    if args.decoupled_cross_kv_ckpt:
        sys.path.insert(0, str(PROJECT_ROOT / "ccfa-workfiles/experiments/ar_mot_gate"))
        from decoupled_cross_kv import load_and_attach_decoupled_cross_kv

        load_and_attach_decoupled_cross_kv(architecture, args.decoupled_cross_kv_ckpt)
    if args.bridge_expert_ckpt:
        sys.path.insert(0, str(PROJECT_ROOT / "ccfa-workfiles/experiments/ar_mot_gate"))
        from bridge_expert_mot import load_and_attach_bridge_expert

        load_and_attach_bridge_expert(architecture, args.bridge_expert_ckpt)
    merged = merge_deploy_cfg(training_cfg, deploy_cfg)
    normalize_denoise_config(getattr(merged, "inference", None))

    if args.eval_only_n1:
        from openwam.deploy.engine import JointInferenceEngine
        from openwam.deploy.server import PolicyServer

        engine = JointInferenceEngine(cfg=merged, architecture=architecture)
        server = PolicyServer(engine=engine, cfg=merged)
        server.run(host=args.host, port=args.port)
        return

    engine = NFTCollectorEngine(
        cfg=merged,
        architecture=architecture,
        teacher_checkpoint=args.teacher_ckpt,
        robometer_host=args.robometer_host,
        robometer_port=args.robometer_port,
        num_candidates=args.num_candidates,
        score_mode="prog_top_k_lift",
        progress_context="prefix8",
        progress_metric="p_end",
        prog_top_k=args.prog_top_k,
        buffer_dir=Path(args.buffer_dir),
        worker_tag=args.worker_tag,
    )
    server = SessionAwarePolicyServer(engine=engine, cfg=merged)
    server.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
